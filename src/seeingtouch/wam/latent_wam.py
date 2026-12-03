# SeeingTouch release: extracted from src/lerobot/seeing_touch/resnet_fm/model.py (research code); edits: WAMConfig + WAM section of resnet_fm/model.py moved verbatim; VAE import path
"""SeeingTouch-WAM (training only): latent world model, masked InfoNCE alignment and the frozen DM-Tac VAE teacher.

L_total = L_FM + lambda_future*L_pred + lambda_contrast*L_align + lambda_tactile*L_tac (paper Eq. 5; defaults 0.1/0.05/0.05).
None of these modules is constructed for deployment (see seeingtouch.inference.runtime)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from ..policy.flow_matching import sincos_2d


@dataclass
class WAMConfig:
    horizon: int = 15            # K frames (0.5 s at 30 Hz); A_demo = action[t .. t+K-1]
    dim: int = 256
    layers: int = 3
    heads: int = 8
    embed_dim: int = 128
    temperature: float = 0.07
    lambda_future: float = 0.1
    lambda_contrast: float = 0.05
    lambda_tactile: float = 0.05
    ema: float = 0.995
    neg_window: int = 30         # frames: same-episode negatives closer than this are masked
    neg_teacher_cos: float = 0.95  # negatives whose standardised teacher vectors are this similar are masked



# ------------------------------------------------------------------------------------------------ WAM
class LatentWAM(nn.Module):
    def __init__(self, c: dict, teacher_dim: int, feat_dim=512, grid=7, n_cam=2, state_dim=7, action_dim=7):
        super().__init__()
        d, self.n_cam, self.n_tok = c["dim"], n_cam, grid * grid
        self.inp = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.register_buffer("pos", sincos_2d(grid, grid, d), persistent=False)
        self.cam = nn.Parameter(torch.randn(n_cam, 1, d) * 0.02)
        self.kind = nn.Parameter(torch.randn(4, 1, d) * 0.02)  # current visual / state / action / future query
        self.state = nn.Linear(state_dim, d)
        self.act = nn.Linear(action_dim, d)
        self.act_pos = nn.Parameter(torch.randn(1, c["horizon"], d) * 0.02)
        self.queries = nn.Parameter(torch.randn(1, n_cam * self.n_tok, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, c["heads"], 4 * d, 0.0, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, c["layers"], norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.out = nn.Linear(d, feat_dim)
        e = c["embed_dim"]
        self.proj_visual = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 256), nn.GELU(), nn.Linear(256, e))
        self.proj_tactile = nn.Sequential(nn.LayerNorm(teacher_dim), nn.Linear(teacher_dim, 256), nn.GELU(), nn.Linear(256, e))
        self.tactile_pred = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, 512), nn.GELU(), nn.Linear(512, teacher_dim))

    def forward(self, feats, state, actions):
        """feats [B,2,7,7,512] (current), state [B,7], actions [B,K,7] (normalised) -> future latents [B,2,49,512]."""
        b = len(feats)
        cur = self.inp(feats.flatten(2, 3)) + self.pos[None, None] + self.cam[None]  # [B,2,49,d]
        cur = cur.flatten(1, 2) + self.kind[0]
        q = (self.queries.view(1, self.n_cam, self.n_tok, -1) + self.pos[None, None] + self.cam[None]).flatten(1, 2).expand(b, -1, -1) + self.kind[3]
        seq = torch.cat([cur, self.state(state)[:, None] + self.kind[1], self.act(actions) + self.act_pos + self.kind[2], q], 1)
        h = self.tf(seq)[:, -q.shape[1]:]
        return self.out(h).view(b, self.n_cam, self.n_tok, -1)


def masked_info_nce(ev, et, ep, row, tvec, window, cos_thr, temperature):
    """Symmetric InfoNCE with false-negative masking. ev/et [B,E] normalised; ep/row [B]; tvec [B,T] standardised."""
    logits = ev @ et.t() / temperature
    same = (ep[:, None] == ep[None, :]) & ((row[:, None] - row[None, :]).abs() < window)
    tn = F.normalize(tvec, dim=1)
    similar = (tn @ tn.t()) > cos_thr
    eye = torch.eye(len(ev), dtype=torch.bool, device=ev.device)
    mask = (same | similar) & ~eye
    logits = logits.masked_fill(mask, float("-inf"))
    tgt = torch.arange(len(ev), device=ev.device)
    loss = 0.5 * (F.cross_entropy(logits, tgt, reduction="none") + F.cross_entropy(logits.t(), tgt, reduction="none"))
    n_neg = (~mask & ~eye).sum(1).float()
    acc = (logits.argmax(1) == tgt).float()
    return loss, dict(neg_per_row=float(n_neg.mean()), masked_frac=float(mask.float().sum() / max(len(ev) * (len(ev) - 1), 1)),
                      top1=float(acc.mean()))


class FrozenTeacher(nn.Module):
    """Frozen DM-Tac VAE encoder (posterior means, standardised with train-split statistics)."""

    def __init__(self, path):
        super().__init__()
        from .tactile_vae import load_vae

        vae, ck = load_vae(path, "cpu")
        if "teacher" not in ck:
            raise ValueError(f"{path} is not a gated teacher artefact (run `vae-diagnose` first)")
        self.vae = vae
        self.register_buffer("mean", ck["teacher"]["mean"].float(), persistent=False)
        self.register_buffer("std", ck["teacher"]["std"].float(), persistent=False)
        self.dim = int(ck["teacher"]["dim"])
        self.sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.path = str(path)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, depth):
        return (self.vae.teacher_vector(depth.float()) - self.mean) / self.std


