# SeeingTouch release: extracted from src/lerobot/seeing_touch/resnet_fm/vae.py (research code); edits: import paths; --output made required (no repository default)
"""DM-Tac Spatial Hierarchical VAE (tactile teacher for the LED-aware WAM).

Input: raw SDK DM-Tac depth [B,1,240,320] (0 at rest; contact deformation up to ~1.5), scaled by 1/DEPTH_SCALE and
zero-padded to 256x320 (8 rows top/bottom) so five stride-2 stages map exactly to an 8x10 grid.

    encoder : conv stem + 5 x (stride-2 conv, GroupNorm, SiLU, residual block)          -> h [B,128,8,10]
    spatial posterior q(z_s|x): 1x1 conv -> (mu, logvar) [B,16,8,10]                    (local contact structure)
    global  posterior q(z_g|x): 1x1 conv(128->32) -> flatten -> linear -> (mu, logvar) [B,64] (contact state)
    decoder : z_g -> linear -> [16,8,10] ; concat z_s -> 5 x (x2 upsample, conv, GN, SiLU, residual) -> 256x320 -> crop

Loss = L_rec + beta_g*KL_g + beta_s*KL_s + lambda_change*L_change
    L_rec    contact-weighted squared error (weight 1 + w_contact on pixels with x > contact_thr) + depth-gradient L1
             (local contact geometry)
    KL       per-dimension KL with free bits (nats/dim), linear warm-up of beta
    L_change only for pairs (t, t-k) that both exist in the SAME episode (no fabricated reference frames):
             squared error between reconstructed and real temporal depth change, weighted on changed pixels
Training samples posterior latents; the frozen teacher uses posterior MEANS (`teacher_vector`).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from ..checkpoint_io import load_checkpoint_file

DEPTH_SCALE = 0.5
FORMAT = "seeing_touch_dmtac_vae_v1"


@dataclass
class VAEConfig:
    global_dim: int = 64
    spatial_ch: int = 16
    widths: tuple = (16, 32, 64, 128, 128)
    beta_global: float = 1e-5
    beta_spatial: float = 1e-5
    free_bits: float = 0.05
    warmup: int = 2000
    contact_thr: float = 0.1      # normalised units (= 0.05 SDK depth)
    w_contact: float = 9.0
    lambda_grad: float = 1.0
    lambda_change: float = 1.0
    change_k: int = 3              # frames (0.1 s at 30 Hz)
    change_thr: float = 0.05       # normalised |change| marking changed pixels

    def to_dict(self):
        d = asdict(self)
        d["widths"] = list(self.widths)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["widths"] = tuple(d["widths"])
        return cls(**d)


def _gn(c):
    return nn.GroupNorm(min(8, c), c)


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1), _gn(c), nn.SiLU(), nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.net(x)


class TactileVAE(nn.Module):
    def __init__(self, cfg: VAEConfig = VAEConfig()):
        super().__init__()
        self.cfg = cfg
        w = cfg.widths
        self.stem = nn.Conv2d(1, w[0], 3, padding=1)
        downs, c = [], w[0]
        for co in w:
            downs.append(nn.Sequential(nn.Conv2d(c, co, 3, stride=2, padding=1), _gn(co), nn.SiLU(), ResBlock(co)))
            c = co
        self.down = nn.Sequential(*downs)
        self.spatial_head = nn.Conv2d(c, 2 * cfg.spatial_ch, 1)
        self.global_reduce = nn.Sequential(nn.Conv2d(c, 32, 1), nn.SiLU())
        self.global_head = nn.Linear(32 * 8 * 10, 2 * cfg.global_dim)
        self.global_up = nn.Linear(cfg.global_dim, cfg.spatial_ch * 8 * 10)
        ups, c = [], w[-1]
        self.dec_in = nn.Conv2d(2 * cfg.spatial_ch, c, 3, padding=1)
        for co in reversed(w):
            ups.append(nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(c, co, 3, padding=1), _gn(co), nn.SiLU(), ResBlock(co)))
            c = co
        self.up = nn.Sequential(*ups)
        self.out = nn.Conv2d(c, 1, 3, padding=1)

    @staticmethod
    def prep(depth: torch.Tensor) -> torch.Tensor:
        """raw SDK depth [B,1,240,320] -> normalised, padded [B,1,256,320]."""
        if depth.ndim != 4 or tuple(depth.shape[1:]) != (1, 240, 320):
            raise ValueError(f"expected depth [B,1,240,320], got {tuple(depth.shape)}")
        return F.pad(depth.float() / DEPTH_SCALE, (0, 0, 8, 8))

    def encode(self, depth: torch.Tensor):
        h = self.down(self.stem(self.prep(depth)))
        if tuple(h.shape[-2:]) != (8, 10):
            raise RuntimeError(f"encoder grid {tuple(h.shape[-2:])} != (8, 10)")
        mu_s, lv_s = self.spatial_head(h).chunk(2, dim=1)
        mu_g, lv_g = self.global_head(self.global_reduce(h).flatten(1)).chunk(2, dim=1)
        return dict(mu_g=mu_g, lv_g=lv_g.clamp(-12, 8), mu_s=mu_s, lv_s=lv_s.clamp(-12, 8))

    def decode(self, z_g, z_s):
        g = self.global_up(z_g).view(len(z_g), self.cfg.spatial_ch, 8, 10)
        x = self.out(self.up(self.dec_in(torch.cat([z_s, g], 1))))
        return x[:, :, 8:248]  # normalised depth [B,1,240,320]

    def forward(self, depth, sample=True):
        q = self.encode(depth)
        if sample:
            z_g = q["mu_g"] + torch.randn_like(q["mu_g"]) * (0.5 * q["lv_g"]).exp()
            z_s = q["mu_s"] + torch.randn_like(q["mu_s"]) * (0.5 * q["lv_s"]).exp()
        else:
            z_g, z_s = q["mu_g"], q["mu_s"]
        return self.decode(z_g, z_s), q

    @torch.no_grad()
    def teacher_vector(self, depth):
        """Deterministic posterior means: [B, global_dim + spatial_ch*8*10] (global first, then spatial C,H,W)."""
        q = self.encode(depth)
        return torch.cat([q["mu_g"], q["mu_s"].flatten(1)], 1)


def kl_terms(q):
    kl_g = 0.5 * (q["mu_g"].pow(2) + q["lv_g"].exp() - 1 - q["lv_g"])  # [B,G]
    kl_s = 0.5 * (q["mu_s"].pow(2) + q["lv_s"].exp() - 1 - q["lv_s"])  # [B,C,H,W]
    return kl_g, kl_s


def vae_loss(model: TactileVAE, batch: dict, step: int):
    c = model.cfg
    x, xp, has = batch["depth"], batch["depth_prev"], batch["has_prev"].bool()
    both = torch.cat([x, xp], 0)
    rec, q = model(both, sample=True)
    tgt = both.float() / DEPTH_SCALE
    w = 1 + c.w_contact * (tgt > c.contact_thr).float()
    se = (w * (rec - tgt).pow(2)).mean((1, 2, 3))
    gx = lambda a: a[..., :, 1:] - a[..., :, :-1]
    gy = lambda a: a[..., 1:, :] - a[..., :-1, :]
    ge = (gx(rec) - gx(tgt)).abs().mean((1, 2, 3)) + (gy(rec) - gy(tgt)).abs().mean((1, 2, 3))
    n = len(x)
    keep = torch.cat([torch.ones(n, device=x.device), has.float()])  # prev frames only count when they exist
    rec_loss = ((se + c.lambda_grad * ge) * keep).sum() / keep.sum()
    kl_g, kl_s = kl_terms(q)
    kl_g, kl_s = kl_g[:n], kl_s[:n]  # KL on the current frames
    kg = kl_g.mean(0).clamp_min(c.free_bits).sum()
    ks = kl_s.mean(0).clamp_min(c.free_bits).sum()
    warm = min(1.0, (step + 1) / max(c.warmup, 1))
    if has.any():
        d_true = (tgt[:n] - tgt[n:])[has]
        d_pred = (rec[:n] - rec[n:])[has]
        wc = 1 + c.w_contact * (d_true.abs() > c.change_thr).float()
        change = (wc * (d_pred - d_true).pow(2)).mean()
    else:
        change = rec_loss.new_zeros(())
    loss = rec_loss + warm * (c.beta_global * kg + c.beta_spatial * ks) + c.lambda_change * change
    return loss, dict(loss=float(loss), rec=float(rec_loss), kl_g=float(kl_g.sum(1).mean()), kl_s=float(kl_s.flatten(1).sum(1).mean()),
                      change=float(change), warm=warm)


# ------------------------------------------------------------------------------------------ training / checkpoints
def save_vae(path, model, cfg, step, meta, history, extra=None, optimizer=None):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(format=FORMAT, config=cfg.to_dict(), model=model.state_dict(), step=step, meta=meta, history=history,
                    optimizer=optimizer.state_dict() if optimizer else None, **(extra or {})), tmp)
    tmp.replace(path)


def load_vae(path, device="cpu"):
    ck = load_checkpoint_file(path)  # .pt or .safetensors
    if ck.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} checkpoint: {path}")
    model = TactileVAE(VAEConfig.from_dict(ck["config"]))
    model.load_state_dict(ck["model"], strict=True)
    return model.to(device).eval(), ck


def _datasets(task, cache_root, seed):
    from ..dataset.cache import DepthDataset, Paths, default_split
    from ..dataset.blocks import load_index

    caches = [Path(cache_root) / task / m for m in ("vision_depth", "vision_led")]
    splits = [default_split(load_index(Paths(c).root), seed) for c in caches]
    return caches, splits


@torch.no_grad()
def evaluate_vae(model, loader, device, step_for_beta=10 ** 9, max_batches=None):
    model.eval()
    tot, n = {}, 0
    for i, b in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        b = {k: v.to(device) for k, v in b.items()}
        _, info = vae_loss(model, b, step_for_beta)
        for k, v in info.items():
            tot[k] = tot.get(k, 0.0) + v * len(b["depth"])
        n += len(b["depth"])
    return {k: v / max(n, 1) for k, v in tot.items()}


def cmd_train(args):
    from ..dataset.cache import DepthDataset

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cfg = VAEConfig(change_k=args.change_k)
    caches, splits = _datasets(args.task, args.cache_root, args.split_seed)
    train_ds = DepthDataset(caches, [s["train"] for s in splits], cfg.change_k)
    val_ds = DepthDataset(caches, [s["val"] for s in splits], cfg.change_k)
    meta = dict(task=args.task, caches=[str(c) for c in caches], splits=splits, depth_scale=DEPTH_SCALE, train_args=vars(args) | {"fn": None},
                n_train=len(train_ds), n_val=len(val_ds))
    (out / "config.json").write_text(json.dumps(dict(config=cfg.to_dict(), meta=meta), indent=2, default=str))
    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True, generator=g,
                        persistent_workers=args.workers > 0, pin_memory=True)
    vrows = np.sort(np.random.default_rng(0).choice(len(val_ds), min(args.val_samples, len(val_ds)), replace=False))
    vloader = DataLoader(torch.utils.data.Subset(val_ds, vrows), args.batch_size, shuffle=False, num_workers=2)
    model = TactileVAE(cfg).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    step, history, best = 0, [], float("inf")
    last = out / "last.pt"
    if last.exists() and not args.no_resume:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        step, history = ck["step"], ck["history"]
        best = min([h["val"]["select"] for h in history] or [float("inf")])
        print(f"[RESUME] VAE at step {step}", flush=True)
    print(f"[VAE] {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params; train {len(train_ds)} frames, val {len(val_ds)}; steps {args.steps}", flush=True)
    t0, it = time.time(), iter(loader)
    model.train()
    while step < args.steps:
        try:
            b = next(it)
        except StopIteration:
            it = iter(loader); b = next(it)
        b = {k: v.to(args.device, non_blocking=True) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            loss, info = vae_loss(model, b, step)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(loss) or not torch.isfinite(gn):
            raise RuntimeError(f"non-finite VAE loss/grad at step {step}")
        opt.step(); sched.step(); step += 1
        if step % args.log_every == 0:
            print(f"[TRAIN] step {step} " + " ".join(f"{k} {v:.4g}" for k, v in info.items()) + f" {(time.time() - t0) / step:.3f}s/it", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            v = evaluate_vae(model, vloader, args.device)
            v["select"] = v["rec"] + v["change"]  # selection: reconstruction + contact-change error (beta-independent)
            model.train()
            history.append(dict(step=step, val=v, time=time.time() - t0))
            print(f"[VAL] step {step} " + " ".join(f"{k} {x:.4g}" for k, x in v.items()), flush=True)
            torch.save(dict(format=FORMAT, config=cfg.to_dict(), model=model.state_dict(), step=step, meta=meta, history=history,
                            optimizer=opt.state_dict(), scheduler=sched.state_dict()), last.with_suffix(".tmp"))
            last.with_suffix(".tmp").replace(last)
            if v["select"] < best:
                best = v["select"]
                save_vae(out / "best.pt", model, cfg, step, meta, history)
            (out / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[DONE] VAE {step} steps, best val select {best:.5f} -> {out}", flush=True)


# ------------------------------------------------------------------------------------------ diagnostics / gate
def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def _compact(q) -> torch.Tensor:
    """96-d probe features: 64 global posterior means + per-channel spatial mean/std (16 + 16)."""
    return torch.cat([q["mu_g"], q["mu_s"].flatten(2).mean(2), q["mu_s"].flatten(2).std(2)], 1).float()


@torch.no_grad()
def diagnose(checkpoint, task, cache_root, device="cuda", split_seed=0, max_frames=6000, seed=0) -> dict:
    """Grounded unsupervised diagnostics on VALIDATION episodes (no contact labels exist in the dataset).

    Contact proxy = SDK depth itself (pixels with depth > 0.05); this is the sensor's own deformation signal, not a
    force/contact label."""
    from ..dataset.cache import Paths, episode_bounds
    from ..dataset.blocks import episode_mask, load_index

    model, ck = load_vae(checkpoint, device)
    cfg = model.cfg
    caches, splits = _datasets(task, cache_root, split_seed)
    rng = np.random.default_rng(seed)
    vecs, mus_g, mus_s, xs, recs, pairs = [], [], [], [], [], {k: [] for k in (1, 3, 5, 15)}
    train_vecs, kls, epids, train_pf, train_area, train_peak = [], [], [], [], [], []
    for ci, (c, s) in enumerate(zip(caches, splits)):
        idx = load_index(Paths(c).root)
        depth = np.load(Paths(c).depth, mmap_mode="r")
        start, _ = episode_bounds(idx)
        for part, store in (("val", True), ("train", False)):
            rows = np.nonzero(episode_mask(idx, [tuple(k) for k in s[part]]) & idx["valid"].astype(bool))[0]
            take = np.sort(rng.choice(rows, min(len(rows), max_frames // 2), replace=False))
            for i in range(0, len(take), 128):
                r = take[i:i + 128]
                x = torch.from_numpy(np.asarray(depth[r]))[:, None].to(device)
                if not store:
                    train_vecs.append(model.teacher_vector(x).cpu())
                    _, qt = model(x, sample=False)  # train-episode probe features (gate v2 probe fit set)
                    train_pf.append(_compact(qt).cpu())
                    xt = x / DEPTH_SCALE
                    train_area.append((xt > cfg.contact_thr).flatten(1).float().mean(1).cpu()); train_peak.append(xt.flatten(1).max(1).values.cpu())
                    continue
                rec, q = model(x, sample=False)
                mus_g.append(q["mu_g"].cpu()); mus_s.append(q["mu_s"].cpu())
                epids.append(ci * 10 ** 8 + idx["block"][r].astype(np.int64) * 10 ** 5 + idx["episode"][r])
                kg_, ks_ = kl_terms(q)
                kls.append((kg_.sum(1).cpu(), ks_.flatten(1).sum(1).cpu()))
                xs.append((x / DEPTH_SCALE).cpu()); recs.append(rec.cpu())
                for k in pairs:
                    ok = r - k >= start[r]
                    if ok.any():
                        xp = torch.from_numpy(np.asarray(depth[r[ok] - k]))[:, None].to(device)
                        vp = model.teacher_vector(xp)
                        vc = torch.cat([q["mu_g"], q["mu_s"].flatten(1)], 1)[torch.from_numpy(ok).to(device)]
                        pairs[k].append(((x[torch.from_numpy(ok).to(device)] - xp).flatten(1).norm(dim=1).cpu(), (vc - vp).cpu()))
    mu_g, mu_s = torch.cat(mus_g), torch.cat(mus_s)
    x, rec = torch.cat(xs), torch.cat(recs)
    vec = torch.cat([mu_g, mu_s.flatten(1)], 1)
    tv = torch.cat(train_vecs)
    t_mean, t_std = tv.mean(0), tv.std(0).clamp_min(1e-3)
    contact = x > cfg.contact_thr
    frame_contact = contact.flatten(1).any(1)
    se = (rec - x).pow(2)
    inter = ((rec > cfg.contact_thr) & contact).flatten(1).sum(1).float()
    union = ((rec > cfg.contact_thr) | contact).flatten(1).sum(1).float()
    iou = (inter / union.clamp_min(1))[frame_contact]
    var_g = mu_g.var(0)
    var_s = mu_s.permute(1, 0, 2, 3).flatten(1).var(1)  # per spatial channel
    zs = (vec - t_mean) / t_std
    # background: does the embedding separate no-contact frames from contact frames, and is it stable on no-contact?
    nc, cc = zs[~frame_contact], zs[frame_contact]
    bg = dict(no_contact_frames=int(len(nc)), contact_frames=int(len(cc)))
    if len(nc) > 10 and len(cc) > 10:
        center = nc.mean(0)
        bg.update(no_contact_spread=float((nc - center).norm(dim=1).mean()), contact_distance_from_no_contact=float((cc - center).norm(dim=1).mean()))
        bg["separation_ratio"] = bg["contact_distance_from_no_contact"] / max(bg["no_contact_spread"], 1e-6)
    # sensitivity: embedding change vs real depth change on within-episode pairs
    sens = {}
    for k, lst in pairs.items():
        if not lst:
            continue
        dx = torch.cat([a for a, _ in lst]).numpy()
        dv = torch.cat([(b / t_std).norm(dim=1) for _, b in lst]).numpy()
        static = dx < 1e-3
        sens[f"k{k}"] = dict(pairs=int(len(dx)), spearman_depth_change_vs_embedding_change=_spearman(dx, dv) if len(dx) > 10 else None,
                             static_pairs=int(static.sum()),
                             embedding_change_static_mean=float(dv[static].mean()) if static.any() else None,
                             embedding_change_moving_mean=float(dv[~static].mean()) if (~static).any() else None)
    # linear probes (ridge, closed form): can posterior means predict contact area and peak deformation? (val split
    # into halves: fit on one half, test on the other; this only measures linear decodability)
    area = contact.flatten(1).float().mean(1).numpy()
    peak = x.flatten(1).max(1).values.numpy()
    # compact probe features (64 global means + per-channel spatial mean/std = 96 dims), standardised; a probe on all
    # 1344 dims would overfit ~1.5k validation frames
    pf_raw = _compact(dict(mu_g=mu_g, mu_s=mu_s))
    pf = (pf_raw - pf_raw.mean(0)) / pf_raw.std(0).clamp_min(1e-6)
    Z = np.c_[pf.numpy(), np.ones(len(pf))]
    eid = np.concatenate(epids)
    uniq = np.unique(eid)
    half = np.isin(eid, uniq[::2])  # fit on half of the validation EPISODES, test on the other half (no frame leakage)
    probes = {}
    for name, yv in (("contact_area", area), ("peak_depth", peak)):
        A = Z[half]
        wts = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ yv[half])
        pred = Z[~half] @ wts
        probes[name] = float(1 - ((pred - yv[~half]) ** 2).sum() / max(((yv[~half] - yv[~half].mean()) ** 2).sum(), 1e-12))
    # gate v2 probe (2026-11-20): fit on TRAIN-episode frames, test on all held-out VALIDATION episodes (episode-
    # disjoint). The v1 2-fold split over 10 validation episodes (above, still reported) is statistically unstable: on
    # Clip it gives -1.90 in one direction and +0.94 in the other because one always-in-contact episode dominates the
    # test half (outputs/seeing_touch_resnet_fm/audit/clip_wam_repair/TEACHER_GATE_INVESTIGATION.md).
    tf = torch.cat(train_pf)
    mu_t, sd_t = tf.mean(0), tf.std(0).clamp_min(1e-6)
    Zt = np.c_[((tf - mu_t) / sd_t).numpy(), np.ones(len(tf))]
    Zv = np.c_[((pf_raw - mu_t) / sd_t).numpy(), np.ones(len(pf_raw))]
    probes_tv = {}
    for name, yt, yv in (("contact_area", torch.cat(train_area).numpy(), area), ("peak_depth", torch.cat(train_peak).numpy(), peak)):
        wts = np.linalg.solve(Zt.T @ Zt + 10.0 * np.eye(Zt.shape[1]), Zt.T @ yt)
        pred = Zv @ wts
        probes_tv[name] = float(1 - ((pred - yv) ** 2).sum() / max(((yv - yv.mean()) ** 2).sum(), 1e-12))
    rep = dict(checkpoint=str(checkpoint), step=ck["step"], frames=int(len(x)),
               recon=dict(mse_all=float(se.mean()), mse_contact_pixels=float(se[contact].mean()) if contact.any() else None,
                          mse_no_contact_frames=float(se[~frame_contact].mean()) if (~frame_contact).any() else None,
                          contact_iou_mean=float(iou.mean()) if len(iou) else None, contact_frame_fraction=float(frame_contact.float().mean())),
               posterior=dict(kl_global_nats=float(torch.cat([a for a, _ in kls]).mean()), kl_spatial_nats=float(torch.cat([b for _, b in kls]).mean()), active_global=int((var_g > 0.01).sum()), global_dim=int(len(var_g)),
                              active_spatial_channels=int((var_s > 0.01).sum()), spatial_channels=int(len(var_s)),
                              global_mu_var=var_g.numpy().round(4).tolist(), spatial_mu_var=var_s.numpy().round(4).tolist()),
               background=bg, sensitivity=sens, linear_probe_r2=probes, linear_probe_r2_train_to_val=probes_tv,
               limitations="no contact labels: 'contact' = SDK depth > 0.05; probes measure linear decodability of the depth-"
                           "derived proxies, not physical contact force/state")
    iou_mean = rep["recon"]["contact_iou_mean"]
    gate = dict(finite=bool(torch.isfinite(vec).all() and torch.isfinite(rec).all()),
                not_collapsed=rep["posterior"]["active_global"] + rep["posterior"]["active_spatial_channels"] >= 8,
                contact_decodable=probes_tv["contact_area"] > 0.5,  # v2: train->val probe (v1: val-halves probe)
                contact_reconstructed=iou_mean is not None and iou_mean > 0.5,  # v2: added; an untrained VAE passes any area probe
                change_sensitive=(sens.get("k3") or {}).get("spearman_depth_change_vs_embedding_change", 0) or 0)
    gate["change_sensitive"] = gate["change_sensitive"] > 0.3
    gate["passed"] = all(gate.values())
    rep["gate"] = gate
    rep["gate_version"] = 2
    rep["gate_v1_reference"] = dict(contact_decodable_val_halves=probes["contact_area"] > 0.5,
                                    passed_v1=bool(gate["finite"] and gate["not_collapsed"] and gate["change_sensitive"] and probes["contact_area"] > 0.5))
    rep["teacher_stats"] = dict(mean=t_mean, std=t_std)
    return rep


def cmd_diagnose(args):
    if args.check_only and (not args.output or Path(args.output).resolve().parent == Path(args.checkpoint).resolve().parent):
        raise SystemExit("--check-only needs --output outside the checkpoint directory (the reference teacher dir is never written)")
    rep = diagnose(args.checkpoint, args.task, args.cache_root, args.device, args.split_seed, args.max_frames)
    stats = rep.pop("teacher_stats")
    out = Path(args.output or Path(args.checkpoint).with_name("diagnostics.json"))
    out.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("step", "recon", "background", "linear_probe_r2", "linear_probe_r2_train_to_val", "gate", "gate_v1_reference")}, indent=2))
    if args.check_only:  # transfer check of an existing frozen teacher on another task: report only, never write teacher.pt
        print(f"[TEACHER-CHECK] {args.task}: gate {'PASSED' if rep['gate']['passed'] else 'FAILED'} -> {out}")
        if not rep["gate"]["passed"]:
            raise SystemExit(3)
        return
    if rep["gate"]["passed"]:
        # frozen teacher artefact: VAE weights + teacher standardisation statistics (train split) + diagnostics
        model, ck = load_vae(args.checkpoint, "cpu")
        teacher = Path(args.checkpoint).with_name("teacher.pt")
        save_vae(teacher, model, model.cfg, ck["step"], ck["meta"], ck["history"],
                 extra=dict(teacher=dict(mean=stats["mean"], std=stats["std"], dim=int(len(stats["mean"])), source=str(args.checkpoint),
                                         diagnostics=rep["gate"])))
        print(f"[TEACHER] gate passed -> {teacher}")
    else:
        raise SystemExit(f"[TEACHER] gate FAILED: {rep['gate']} (see {out})")


def add_commands(sub, common):
    s = common(sub.add_parser("vae-train"))
    s.add_argument("--output", required=True, help="output directory, e.g. runs/tactile_vae/peg")
    s.add_argument("--steps", type=int, default=20000)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--lr", type=float, default=3e-4)
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split-seed", type=int, default=0)
    s.add_argument("--change-k", type=int, default=3)
    s.add_argument("--val-samples", type=int, default=2048)
    s.add_argument("--eval-every", type=int, default=1000)
    s.add_argument("--log-every", type=int, default=200)
    s.add_argument("--device", default="cuda")
    s.add_argument("--no-resume", action="store_true")
    s.set_defaults(fn=cmd_train)
    s = common(sub.add_parser("vae-diagnose"))
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--output")
    s.add_argument("--device", default="cuda")
    s.add_argument("--split-seed", type=int, default=0)
    s.add_argument("--max-frames", type=int, default=6000)
    s.add_argument("--check-only", action="store_true", help="gate an existing teacher on --task without writing teacher.pt (exit 3 on fail)")
    s.set_defaults(fn=cmd_diagnose)
