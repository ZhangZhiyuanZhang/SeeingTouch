# SeeingTouch release: extracted from src/lerobot/seeing_touch/dino_fm/model.py (research code); edits: tactile-baseline imports routed to _tactile_baselines (not released); aliases FlowMatchingPolicy/FlowMatchingConfig
"""SeeingTouchDinoFMPolicy: frozen-feature tokens + joint self-attention Transformer + conditional Flow Matching.

Conditioning tokens (concatenation only, no extra fusion module):
    [front_tokens (Kv), wrist_tokens (Kv), tactile_tokens (Kt, tactile methods only), state_token (1)]
Action tokens (H) are appended; one Transformer processes [cond | action] with self-attention. Conditioning tokens
cannot attend to action tokens (mask), so conditioning features do not depend on the noisy actions or flow time.

Flow Matching (rectified flow, pi0 convention): t=1 is noise, t=0 is data.
    x_t = t * eps + (1 - t) * a,   target velocity u = eps - a,   t ~ 0.001 + 0.999 * Beta(1.5, 1)
Sampling: x_1 ~ N(0, I); Euler x_{t-dt} = x_t - dt * v(x_t, t) for `num_steps` steps from t=1 to t=0.
Actions/state are per-joint z-scored with train-split statistics; the policy predicts normalised actions.

Tactile paths:
  * frozen (v1 methods vision_t3 / vision_anytouch / vision_sparsh): cached frozen-encoder features in batch["tactile"].
  * online (v2 methods): the policy OWNS the tactile encoder and encodes raw DM-Tac depth frames batch["depth"]
    [B, len(offsets), 240, 320] inside `condition`, so gradients reach the tactile LoRA adapters / the raw-depth CNN.
    Cached (detached) tactile features are rejected for these methods.
DINOv3-S stays frozen for every method (its features are cached / computed under no_grad by the runtime).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

METHODS = {
    # method: (dataset mode, tactile encoder)
    "vision_only": ("vision_depth", "none"),
    "vision_led": ("vision_led", "none"),
    "vision_t3": ("vision_depth", "t3"),
    "vision_anytouch": ("vision_depth", "anytouch"),
    "vision_sparsh": ("vision_depth", "sparsh"),
    # v2 benchmark (2026-11-18): online tactile encoders trained jointly with the policy
    "vision_rawdepth": ("vision_depth", "rawdepth"),
    "vision_t3_lora": ("vision_depth", "t3"),
    "vision_sparsh_lora": ("vision_depth", "sparsh"),
    "vision_anytouch2_lora": ("vision_depth", "anytouch2"),
}
# how the tactile encoder is trained (default: frozen cached features)
TACTILE_FT = {"vision_rawdepth": "scratch", "vision_t3_lora": "lora", "vision_sparsh_lora": "lora", "vision_anytouch2_lora": "lora"}
BENCHMARK_V2 = ["vision_only", "vision_led", "vision_rawdepth", "vision_t3_lora", "vision_sparsh_lora", "vision_anytouch2_lora"]
LEGACY_V1 = ["vision_t3", "vision_anytouch", "vision_sparsh"]  # frozen baselines kept for reproducibility (AnyTouch 1)


@dataclass
class DinoFMConfig:
    method: str = "vision_only"
    dim: int = 256
    layers: int = 4
    heads: int = 8
    ff_mult: int = 4
    dropout: float = 0.1
    cameras: tuple = ("front", "wrist")
    vision_dim: int = 384
    vision_grid: int = 14
    vision_tokens: int = 8
    tactile_encoder: str = "none"
    tactile_dim: int = 0
    tactile_grid: tuple = (0, 0)   # (0, 0): encoder gives one global vector -> exactly one tactile token
    tactile_tokens: int = 0
    tactile_ft: str = "frozen"         # frozen (cached features) | lora | scratch
    tactile_offsets: tuple = (0,)      # depth frame offsets fed to an online encoder (oldest first, last = 0)
    lora_rank: int = 0
    lora_alpha: float = 0.0
    state_dim: int = 7
    action_dim: int = 7
    horizon: int = 16
    n_action_steps: int = 8
    num_steps: int = 10
    time_beta: tuple = (1.5, 1.0)
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method}")
        enc = METHODS[self.method][1]
        if self.tactile_encoder != enc:
            raise ValueError(f"method {self.method} requires tactile_encoder={enc}, got {self.tactile_encoder}")
        if enc == "none" and (self.tactile_dim or self.tactile_tokens):
            raise ValueError("vision-only/vision-LED methods must not carry tactile tokens")
        if enc != "none":
            if self.tactile_dim <= 0 or self.tactile_tokens <= 0:
                raise ValueError("tactile methods need tactile_dim and tactile_tokens")
            if tuple(self.tactile_grid) == (0, 0) and self.tactile_tokens != 1:
                raise ValueError("a global tactile vector maps to exactly one token (no duplication)")
        ft = TACTILE_FT.get(self.method, "frozen")
        if self.tactile_ft != ft:
            raise ValueError(f"method {self.method} requires tactile_ft={ft}, got {self.tactile_ft}")
        if (ft == "lora") != (self.lora_rank > 0):
            raise ValueError("lora_rank > 0 exactly for LoRA methods")
        if ft != "frozen" and (not self.tactile_offsets or self.tactile_offsets[-1] != 0 or list(self.tactile_offsets) != sorted(self.tactile_offsets, reverse=True)):
            raise ValueError("tactile_offsets must be descending and end with 0 (current frame)")
        if not 0 < self.n_action_steps <= self.horizon:
            raise ValueError("n_action_steps must be in (0, horizon]")

    @property
    def mode(self):
        return METHODS[self.method][0]

    @property
    def uses_tactile(self):
        return self.tactile_encoder != "none"

    @property
    def online_tactile(self):
        return self.tactile_ft != "frozen"

    def to_dict(self):
        d = asdict(self)
        d["cameras"], d["time_beta"], d["tactile_grid"] = list(self.cameras), list(self.time_beta), list(self.tactile_grid)
        d["tactile_offsets"] = list(self.tactile_offsets)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["cameras"], d["time_beta"], d["tactile_grid"] = tuple(d["cameras"]), tuple(d["time_beta"]), tuple(d["tactile_grid"])
        d["tactile_offsets"] = tuple(d.get("tactile_offsets", (0,)))  # v1 configs: absent -> frozen default
        return cls(**d)


def sincos_2d(gh: int, gw: int, dim: int) -> torch.Tensor:
    """Fixed 2-D sine/cosine position table [gh*gw, dim]."""
    if dim % 4:
        raise ValueError("dim must be divisible by 4")
    y, x = torch.meshgrid(torch.arange(gh, dtype=torch.float32), torch.arange(gw, dtype=torch.float32), indexing="ij")
    omega = 1.0 / 10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    out = [f(c.flatten()[:, None] * omega[None]) for c in (y, x) for f in (torch.sin, torch.cos)]
    return torch.cat(out, dim=1)


def sinusoidal_time(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = t.float()[:, None] * 1000.0 * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class AttentionPool(nn.Module):
    """Compress a feature grid [B,gh,gw,D] (or a global vector [B,D] when grid=(0,0)) to K tokens of size `dim`.

    Spatial structure is kept by adding a fixed 2-D sin/cos position table to every key before learned-query
    cross-attention; a global vector is linearly projected to exactly one token.
    """

    def __init__(self, in_dim: int, dim: int, tokens: int, grid, heads: int = 8):
        super().__init__()
        grid = (grid, grid) if isinstance(grid, int) else tuple(grid)
        self.grid, self.tokens = (grid if grid[0] else None), tokens
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, dim)
        if self.grid:
            self.register_buffer("pos", sincos_2d(*grid, dim), persistent=False)
            self.queries = nn.Parameter(torch.randn(tokens, dim) * 0.02)
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.grid:
            if x.ndim != 2:
                raise ValueError(f"expected global feature [B,D], got {tuple(x.shape)}")
            return self.proj(self.norm(x.float()))[:, None]
        if x.ndim != 4 or tuple(x.shape[1:3]) != self.grid:
            raise ValueError(f"expected [B,{self.grid[0]},{self.grid[1]},D], got {tuple(x.shape)}")
        kv = self.proj(self.norm(x.float().flatten(1, 2))) + self.pos
        q = self.queries[None].expand(len(x), -1, -1)
        return self.out_norm(self.attn(q, kv, kv, need_weights=False)[0] + q)


class SeeingTouchDinoFMPolicy(nn.Module):
    def __init__(self, config: DinoFMConfig):
        super().__init__()
        c = self.config = config
        self.vision_pool = AttentionPool(c.vision_dim, c.dim, c.vision_tokens, c.vision_grid, c.heads)  # shared for both cameras
        self.camera_embed = nn.Parameter(torch.randn(len(c.cameras), 1, c.dim) * 0.02)
        self.modality = nn.ParameterDict({k: nn.Parameter(torch.randn(1, 1, c.dim) * 0.02) for k in ("vision", "tactile", "state", "action")})
        if c.uses_tactile:
            self.tactile_pool = AttentionPool(c.tactile_dim, c.dim, c.tactile_tokens, c.tactile_grid, c.heads)
        self.tactile_encoder = None
        if c.online_tactile:
            from .._tactile_baselines import apply_lora, build_encoder

            enc = build_encoder(c.tactile_encoder)  # pretrained weights (strict) or random init (rawdepth)
            if tuple(enc.offsets) != tuple(c.tactile_offsets) or tuple(enc.grid) != tuple(c.tactile_grid) or enc.dim != c.tactile_dim:
                raise ValueError("tactile encoder (offsets/grid/dim) does not match the config")
            if c.tactile_ft == "lora":
                apply_lora(enc, c.lora_rank, c.lora_alpha)
            self.tactile_encoder = enc
            self._frozen_fp = None
        self.state_proj = nn.Sequential(nn.Linear(c.state_dim, c.dim), nn.GELU(), nn.Linear(c.dim, c.dim))
        self.action_in = nn.Linear(c.action_dim, c.dim)
        self.time_mlp = nn.Sequential(nn.Linear(c.dim, c.dim), nn.GELU(), nn.Linear(c.dim, c.dim))
        self.action_pos = nn.Parameter(torch.randn(1, c.horizon, c.dim) * 0.02)
        layer = nn.TransformerEncoderLayer(c.dim, c.heads, c.dim * c.ff_mult, c.dropout, activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, c.layers, norm=nn.LayerNorm(c.dim), enable_nested_tensor=False)
        self.velocity_head = nn.Linear(c.dim, c.action_dim)
        nn.init.zeros_(self.velocity_head.weight)
        nn.init.zeros_(self.velocity_head.bias)

    # ---- conditioning ------------------------------------------------------------------------------------------
    def encode_tactile(self, depth_frames: torch.Tensor) -> torch.Tensor:
        """Online tactile features (gradient-enabled; LoRA / raw-depth CNN parameters receive gradients)."""
        if self.tactile_encoder is None:
            raise ValueError(f"{self.config.method} has no online tactile encoder")
        return self.tactile_encoder.encode_frames(depth_frames)

    def condition(self, batch: dict) -> torch.Tensor:
        c = self.config
        if not c.uses_tactile and ("tactile" in batch or "depth" in batch):
            raise ValueError(f"tactile leakage: {c.method} must not receive tactile input")
        if c.online_tactile:
            if "tactile" in batch:
                raise ValueError(f"{c.method} trains its tactile encoder: detached cached tactile features are not allowed")
            if "depth" not in batch:
                raise ValueError(f"{c.method} requires raw DM-Tac depth frames batch['depth']")
            tactile = self.encode_tactile(batch["depth"])
        elif c.uses_tactile:
            if "tactile" not in batch:
                raise ValueError(f"{c.method} requires tactile features")
            tactile = batch["tactile"]
        vis = batch["vision"]  # [B, n_cam, g, g, D]
        if vis.ndim != 5 or vis.shape[1] != len(c.cameras):
            raise ValueError(f"vision features must be [B,{len(c.cameras)},g,g,D], got {tuple(vis.shape)}")
        tokens = [self.vision_pool(vis[:, i]) + self.camera_embed[i] + self.modality["vision"] for i in range(len(c.cameras))]
        if c.uses_tactile:
            tokens.append(self.tactile_pool(tactile) + self.modality["tactile"])
        tokens.append(self.state_proj(batch["state"].float())[:, None] + self.modality["state"])
        return torch.cat(tokens, dim=1)

    # ---- checkpoint state: pretrained frozen tactile weights are NOT stored (rebuilt from disk + fingerprint check)
    def frozen_keys(self) -> list[str]:
        if self.tactile_encoder is None:
            return []
        return ["tactile_encoder." + n for n, p in self.tactile_encoder.named_parameters() if not p.requires_grad]

    def frozen_fingerprint(self) -> str | None:
        if self.tactile_encoder is None or not self.frozen_keys():
            return None
        if self._frozen_fp is None:
            from .._tactile_baselines import frozen_fingerprint

            self._frozen_fp = frozen_fingerprint(self.tactile_encoder)
        return self._frozen_fp

    def trainable_state_dict(self) -> dict:
        drop = set(self.frozen_keys())
        return {k: v for k, v in self.state_dict().items() if k not in drop}

    def load_trainable_state_dict(self, sd: dict):
        missing, unexpected = self.load_state_dict(sd, strict=False)
        if unexpected or set(missing) != set(self.frozen_keys()):
            raise RuntimeError(f"checkpoint/model mismatch: unexpected={unexpected[:5]} missing={sorted(set(missing) - set(self.frozen_keys()))[:5]}")

    def velocity(self, cond: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        c = self.config
        n_cond = cond.shape[1]
        a = self.action_in(x_t) + self.time_mlp(sinusoidal_time(t, c.dim))[:, None] + self.action_pos + self.modality["action"]
        seq = torch.cat([cond, a], dim=1)
        n = seq.shape[1]
        mask = torch.zeros(n, n, dtype=torch.bool, device=seq.device)
        mask[:n_cond, n_cond:] = True  # conditioning tokens never attend to (noisy) action tokens
        h = self.transformer(seq, mask=mask)
        return self.velocity_head(h[:, n_cond:])

    # ---- training ----------------------------------------------------------------------------------------------
    def sample_time(self, n, device):
        a, b = self.config.time_beta
        return 0.001 + 0.999 * torch.distributions.Beta(a, b).sample((n,)).to(device)

    def loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        actions = batch["action"].float()  # [B,H,A] normalised
        if actions.shape[1:] != (self.config.horizon, self.config.action_dim):
            raise ValueError(f"action chunk must be [B,{self.config.horizon},{self.config.action_dim}]")
        pad = batch.get("action_is_pad")
        cond = self.condition(batch)
        eps = torch.randn_like(actions)
        t = self.sample_time(len(actions), actions.device)
        x_t = t[:, None, None] * eps + (1 - t[:, None, None]) * actions
        target = eps - actions
        err = (self.velocity(cond, x_t, t) - target).pow(2).mean(-1)  # [B,H]
        keep = torch.ones_like(err) if pad is None else (~pad).float()
        loss = (err * keep).sum() / keep.sum().clamp_min(1.0)
        return loss, {"fm_loss": float(loss.detach())}

    # ---- inference ---------------------------------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, batch: dict, num_steps: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        c = self.config
        steps = num_steps or c.num_steps
        cond = self.condition(batch)
        b = cond.shape[0]
        x = torch.randn((b, c.horizon, c.action_dim), device=cond.device, generator=generator)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((b,), 1.0 - i * dt, device=cond.device)
            x = x - dt * self.velocity(cond, x, t)
        return x


FlowMatchingPolicy = SeeingTouchDinoFMPolicy  # release alias: the flow-matching core (vision features are ResNet18 in the paper)
FlowMatchingConfig = DinoFMConfig
