# SeeingTouch release: extracted from src/lerobot/seeing_touch/resnet_fm/model.py (research code); edits: WAM classes moved to seeingtouch.wam.latent_wam (re-imported here); tactile-baseline imports routed to _tactile_baselines
"""Seeing Touch V3 policy: pretrained, finetuned ResNet18 + Flow Matching (+ training-only LED-aware WAM).

Deployment graph (all seven methods):
    front RGB, wrist RGB (224x224) --ResNet18 (shared weights, ImageNet init, FrozenBatchNorm like LeRobot ACT)-->
    [B,2,7,7,512] --> Flow-Matching core --> 50 normalised actions; the runtime executes the first 30.
The Flow-Matching core is `dino_fm.model.SeeingTouchDinoFMPolicy` (pi0 rectified-flow convention, the same as
lerobot/policies/pi0: x_t = t*eps + (1-t)*a, u = eps - a, t ~ 0.001 + 0.999*Beta(1.5,1), Euler sampling t:1->0),
reused unchanged with vision_dim=512 / vision_grid=7: per-camera attention pooling, tactile tokens (online LoRA /
raw-depth CNN for the tactile methods, same code and pretrained encoders as DINO-FM v2), state token, 4-layer joint
Transformer. Sampling starts from x_1 = 0 ("zero" noise: the mean of the prior, analogous to ACT's z = 0 at inference)
unless `noise="random"` is requested; see the action-continuity diagnostics.

vision_led_wam (training only, never built for deployment):
    WAM(z_front_t, z_wrist_t, q_t, A_demo[t:t+K]) -> predicted future spatial latents (front, wrist) at t+K
    L_future   = cosine distance to stop-grad EMA-target ResNet18 features of the recorded RGB at t+K (both cameras)
    L_contrast = masked symmetric InfoNCE between ProjectVisual(pooled predicted wrist latent) and
                 ProjectTactile(frozen DM-Tac VAE posterior means of the recorded depth at t+K); negatives from the same
                 episode within `neg_window` frames or with a near-identical tactile teacher vector are masked out
    L_tactile  = smooth-L1 regression of the standardised teacher vector from the predicted wrist latent
    L_total    = L_FM + lambda_future*L_future + lambda_contrast*L_contrast + lambda_tactile*L_tactile
WAM gradients reach the shared ResNet18 only (the FM transformer receives no WAM gradient).
"""
from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ..wam.latent_wam import FrozenTeacher, LatentWAM, WAMConfig, masked_info_nce  # noqa: F401
from .flow_matching import DinoFMConfig, SeeingTouchDinoFMPolicy, sincos_2d  # noqa: F401

RESNET18_WEIGHTS = Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth"  # torchvision IMAGENET1K_V1
RESNET18_SHA256_PREFIX = "f37072fd"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# method -> (dataset mode, tactile encoder, WAM)
METHODS = {
    "vision_only": ("vision_depth", "none", False),
    "vision_led": ("vision_led", "none", False),
    "vision_rawdepth": ("vision_depth", "rawdepth", False),
    "vision_t3_lora": ("vision_depth", "t3", False),
    "vision_sparsh_lora": ("vision_depth", "sparsh", False),
    "vision_anytouch2_lora": ("vision_depth", "anytouch2", False),
    "vision_led_wam": ("vision_led", "none", True),
    # WAM ablation (2026-11-30): training-only WAM on LED-off RGB; deployment = vision_only network (no LED, no tactile)
    "vision_only_wam": ("vision_depth", "none", True),
}
SEEING_MODE = {m: ("vision_only" if m in ("vision_only", "vision_only_wam") else "vision_led" if v[0] == "vision_led" else "vision_depth") for m, v in METHODS.items()}
FM_CORE_METHOD = {m: {"vision_led_wam": "vision_led", "vision_only_wam": "vision_only"}.get(m, m) for m in METHODS}  # DinoFMConfig method key
QUEUE_ORDER = ["vision_only", "vision_led", "vision_led_wam", "vision_rawdepth", "vision_t3_lora", "vision_sparsh_lora", "vision_anytouch2_lora"]


@dataclass
class ResNetFMConfig:
    method: str = "vision_only"
    horizon: int = 50
    n_action_steps: int = 30
    num_steps: int = 10
    dim: int = 256
    layers: int = 4
    heads: int = 8
    dropout: float = 0.1
    vision_tokens: int = 16
    tactile_tokens: int = 4
    lora_rank: int = 8
    lora_alpha: float = 16.0
    noise: str = "zero"          # sampling start for deployment/evaluation: zero | random
    image_size: int = 224
    wam: dict = field(default_factory=dict)
    vae_teacher: str = ""

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method}")
        if not 0 < self.n_action_steps <= self.horizon:
            raise ValueError("n_action_steps must be in (0, horizon]")
        if self.noise not in ("zero", "random"):
            raise ValueError("noise must be zero|random")
        if self.uses_wam:
            self.wam = asdict(WAMConfig(**self.wam))
            if not self.wam["horizon"] < self.horizon:
                raise ValueError("WAM horizon must be shorter than the action chunk (A_demo is taken from it)")
        elif self.wam:
            raise ValueError("only vision_led_wam carries a WAM config")

    mode = property(lambda s: METHODS[s.method][0])
    tactile_encoder = property(lambda s: METHODS[s.method][1])
    uses_tactile = property(lambda s: METHODS[s.method][1] != "none")
    online_tactile = property(lambda s: METHODS[s.method][1] != "none")
    uses_wam = property(lambda s: METHODS[s.method][2])
    tactile_offsets = property(lambda s: tuple(s.fm_config().tactile_offsets))

    def fm_config(self) -> DinoFMConfig:
        from .flow_matching import TACTILE_FT

        core = FM_CORE_METHOD[self.method]
        enc = self.tactile_encoder
        kw = dict(method=core, tactile_encoder=enc, dim=self.dim, layers=self.layers, heads=self.heads, dropout=self.dropout,
                  vision_dim=512, vision_grid=7, vision_tokens=self.vision_tokens, horizon=self.horizon,
                  n_action_steps=self.n_action_steps, num_steps=self.num_steps)
        if enc != "none":
            from .._tactile_baselines import encoder_class

            ec = encoder_class(enc)
            ft = TACTILE_FT[core]
            kw.update(tactile_dim=ec.dim, tactile_grid=tuple(ec.grid), tactile_tokens=self.tactile_tokens, tactile_ft=ft,
                      tactile_offsets=tuple(ec.offsets))
            if ft == "lora":
                kw.update(lora_rank=self.lora_rank, lora_alpha=self.lora_alpha)
        return DinoFMConfig(**kw)

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


# ------------------------------------------------------------------------------------------------ visual encoder
class ResNet18Encoder(nn.Module):
    """torchvision ResNet18 trunk (conv1..layer4), FrozenBatchNorm2d, ImageNet-normalised uint8 input.

    images uint8 [B, n_cam, H, W, 3] -> features [B, n_cam, H/32, W/32, 512] (7x7 at 224)."""

    def __init__(self, pretrained: bool = True, weights: Path = RESNET18_WEIGHTS):
        super().__init__()
        import torchvision
        from torchvision.ops.misc import FrozenBatchNorm2d

        net = torchvision.models.resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
        self.provenance = dict(arch="torchvision.resnet18", norm="FrozenBatchNorm2d", pretrained=False)
        if pretrained:
            weights = Path(weights)
            if not weights.exists() or not weights.name.endswith(RESNET18_SHA256_PREFIX + ".pth"):
                raise FileNotFoundError(f"ImageNet ResNet18 weights not found: {weights}")
            sd = torch.load(weights, map_location="cpu", weights_only=True)
            sd = {k: v for k, v in sd.items() if not k.endswith("num_batches_tracked")}
            missing, unexpected = net.load_state_dict(sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"ResNet18 weight mismatch: missing={missing} unexpected={unexpected}")
            sha = hashlib.sha256(weights.read_bytes()).hexdigest()
            if not sha.startswith(RESNET18_SHA256_PREFIX):
                raise RuntimeError(f"ResNet18 weights sha256 {sha[:8]} does not match torchvision IMAGENET1K_V1 ({RESNET18_SHA256_PREFIX})")
            self.provenance.update(pretrained=True, weights=str(weights), sha256=sha, loaded_tensors=len(sd),
                                   coverage="all conv/bn tensors; fc unused")
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3, net.layer4)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 5 or images.shape[-1] != 3:
            raise ValueError(f"expected images [B,n_cam,H,W,3], got {tuple(images.shape)}")
        b, n = images.shape[:2]
        x = images.flatten(0, 1).permute(0, 3, 1, 2).float() / 255.0
        f = self.body((x - self.mean) / self.std)  # [B*n,512,h,w]
        return f.permute(0, 2, 3, 1).reshape(b, n, *f.shape[2:], f.shape[1])


# ------------------------------------------------------------------------------------------------ policy
class ResNetFMPolicy(nn.Module):
    def __init__(self, config: ResNetFMConfig, pretrained_visual: bool = True, with_wam: bool = True):
        super().__init__()
        self.config = c = config
        self.visual = ResNet18Encoder(pretrained=pretrained_visual)
        self.fm = SeeingTouchDinoFMPolicy(c.fm_config())
        self.wam = self.target_visual = self.teacher = None
        if c.uses_wam and with_wam:
            if not c.vae_teacher:
                raise ValueError("vision_led_wam requires a gated VAE teacher (config.vae_teacher)")
            self.teacher = FrozenTeacher(c.vae_teacher)
            self.wam = LatentWAM(c.wam, self.teacher.dim)
            self.target_visual = copy.deepcopy(self.visual)
            for p in self.target_visual.parameters():
                p.requires_grad_(False)

    # ---- deployment path ---------------------------------------------------------------------------------------
    def fm_inputs(self, batch: dict, feats: torch.Tensor) -> dict:
        out = {"vision": feats, "state": batch["state"]}
        if self.config.online_tactile:
            out["depth"] = batch["depth"]
        return out

    @torch.no_grad()
    def sample(self, batch: dict, noise: str | None = None, num_steps: int | None = None, generator=None) -> torch.Tensor:
        c = self.config
        fm = self.fm
        cond = fm.condition(self.fm_inputs(batch, self.visual(batch["images"])))
        b = cond.shape[0]
        mode = noise or c.noise
        shape = (b, c.horizon, 7)
        x = torch.zeros(shape, device=cond.device) if mode == "zero" else torch.randn(shape, device=cond.device, generator=generator)
        steps = num_steps or c.num_steps
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((b,), 1.0 - i * dt, device=cond.device)
            x = x - dt * fm.velocity(cond, x, t)
        return x

    # ---- training ----------------------------------------------------------------------------------------------
    def loss(self, batch: dict):
        feats = self.visual(batch["images"])
        fm_batch = dict(self.fm_inputs(batch, feats), action=batch["action"], action_is_pad=batch["action_is_pad"])
        l_fm, info = self.fm.loss(fm_batch)
        if self.wam is None:
            return l_fm, info
        w = self.config.wam
        k = w["horizon"]
        valid = batch["future_valid"].bool()
        pred = self.wam(feats.float(), batch["state"].float(), batch["action"][:, :k].float())  # [B,2,49,512]
        with torch.no_grad():
            tgt = self.target_visual(batch["future_images"]).flatten(2, 3).float()  # stop-gradient EMA target
            # frozen VAE teacher, standardised posterior means (not needed when both tactile terms are disabled)
            tvec = self.teacher(batch["future_depth"]) if (w["lambda_contrast"] != 0 or w["lambda_tactile"] != 0) else None
        cos = 1 - F.cosine_similarity(pred.float(), tgt, dim=-1)  # [B,2,49]
        vf = valid.float()
        nv = vf.sum().clamp_min(1)
        l_front = (cos[:, 0].mean(1) * vf).sum() / nv
        l_wrist = (cos[:, 1].mean(1) * vf).sum() / nv
        l_future = l_front + l_wrist
        wrist = pred[:, 1].mean(1).float()  # pooled predicted future wrist latent [B,512]
        zero = l_fm.new_zeros(())
        l_con, l_tac, cinfo = zero, zero, {}
        use_con, use_tac = w["lambda_contrast"] != 0, w["lambda_tactile"] != 0
        if valid.sum() >= 2 and use_con:
            ev = F.normalize(self.wam.proj_visual(wrist[valid]), dim=1)
            et = F.normalize(self.wam.proj_tactile(tvec[valid]), dim=1)
            per, cinfo = masked_info_nce(ev, et, batch["ep"][valid], batch["future_row"][valid], tvec[valid], w["neg_window"],
                                         w["neg_teacher_cos"], w["temperature"])
            l_con = per.mean()
        if valid.sum() >= 2 and use_tac:
            l_tac = F.smooth_l1_loss(self.wam.tactile_pred(wrist[valid]), tvec[valid])
        total = l_fm + w["lambda_future"] * l_future + w["lambda_contrast"] * l_con + w["lambda_tactile"] * l_tac
        info.update(future_front=float(l_front), future_wrist=float(l_wrist), contrast=float(l_con), tactile=float(l_tac),
                    future_valid=float(vf.mean()), **{f"nce_{k2}": v for k2, v in cinfo.items()}, total=float(total))
        return total, info

    @torch.no_grad()
    def update_target(self):
        if self.target_visual is None:
            return
        m = self.config.wam["ema"]
        for pt, p in zip(self.target_visual.parameters(), self.visual.parameters()):
            pt.mul_(m).add_(p.detach(), alpha=1 - m)

    # ---- checkpoint state --------------------------------------------------------------------------------------
    def state_for_checkpoint(self, deploy_only=False) -> dict:
        sd = dict(visual=self.visual.state_dict(), fm=self.fm.trainable_state_dict(), fm_fingerprint=self.fm.frozen_fingerprint())
        if self.wam is not None and not deploy_only:
            sd.update(wam=self.wam.state_dict(), target_visual=self.target_visual.state_dict(),
                      teacher=dict(path=self.teacher.path, sha256=self.teacher.sha256))
        return sd

    def load_from_checkpoint(self, sd: dict, strict_wam: bool = True):
        self.visual.load_state_dict(sd["visual"], strict=True)
        if sd.get("fm_fingerprint") != self.fm.frozen_fingerprint():
            raise ValueError("pretrained tactile base weights on disk differ from the ones this checkpoint was trained with")
        if self.fm.frozen_keys():
            self.fm.load_trainable_state_dict(sd["fm"])
        else:
            self.fm.load_state_dict(sd["fm"], strict=True)
        if self.wam is not None:
            if "wam" not in sd:
                if strict_wam:
                    raise ValueError("checkpoint has no WAM state")
                return
            if sd["teacher"]["sha256"] != self.teacher.sha256:
                raise ValueError("VAE teacher on disk differs from the one used in training")
            self.wam.load_state_dict(sd["wam"], strict=True)
            self.target_visual.load_state_dict(sd["target_visual"], strict=True)
