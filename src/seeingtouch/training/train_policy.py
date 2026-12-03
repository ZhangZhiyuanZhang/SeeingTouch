# SeeingTouch release: extracted from src/lerobot/seeing_touch/resnet_fm/train.py (research code); edits: import paths; --vae-teacher has no repository default
"""Training / evaluation for the seven ResNet18 + Flow Matching methods (Seeing Touch V3).

Fairness: identical ResNet18 initialisation (ImageNet), FM core, horizon 50 / execute 30, optimiser, LR schedule,
batch size, seed, step budget and validation protocol. LED-off methods share one deterministic episode split of the
LED-off dataset; vision_led and vision_led_wam share the split of the LED-on dataset (same rule, same seed).
Validation episodes never enter training or normalisation. The split and statistics are identical to the DINO-FM
seed0 runs (same index, same rule).
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..checkpoint_io import load_checkpoint_file
from ..dataset.cache import DEFAULT_CACHE, Paths, PolicyDataset, default_split, stats_for
from ..policy.resnet_fm import METHODS, ResNetFMConfig, ResNetFMPolicy

FORMAT = "seeing_touch_resnet_fm_v1"


class _Wrap(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        out = self.ds[i]
        if self.ds.wam_horizon:
            out["ep"] = torch.tensor(int(self.ds.ep_start[int(out["row"])]))
        return out


def dataset(cache, keys, stats, cfg, with_wam=True):
    wam_k = cfg.wam["horizon"] if (cfg.uses_wam and with_wam) else 0
    return _Wrap(PolicyDataset(cache, keys, stats, cfg.horizon, cfg.tactile_offsets if cfg.online_tactile else (), wam_k))


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "row"}


def param_groups(model: ResNetFMPolicy, lr, lr_backbone, wd):
    vis = [p for p in model.visual.parameters() if p.requires_grad]
    ids = {id(p) for p in vis}
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    return [dict(params=vis, lr=lr_backbone, weight_decay=wd), dict(params=rest, lr=lr, weight_decay=wd)]


def save_checkpoint(path, model, cfg, stats, split, meta, step, optimizer=None, scheduler=None, history=None, deploy_only=False):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(format=FORMAT, config=cfg.to_dict(), model=model.state_for_checkpoint(deploy_only=deploy_only),
                    stats={k: torch.as_tensor(v) for k, v in stats.items()}, split=split, meta=meta, step=step,
                    optimizer=optimizer.state_dict() if optimizer else None, scheduler=scheduler.state_dict() if scheduler else None,
                    history=history or [], visual_provenance=model.visual.provenance,
                    rng=dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())), tmp)
    tmp.replace(path)


def load_checkpoint(path, device="cpu", with_wam=False):
    """Deployment load (default): visual + FM only; WAM/teacher/EMA target are NOT constructed."""
    ck = load_checkpoint_file(path)  # .pt or .safetensors
    if ck.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} checkpoint: {path}")
    cfg = ResNetFMConfig.from_dict(ck["config"])
    model = ResNetFMPolicy(cfg, pretrained_visual=False, with_wam=with_wam)
    model.load_from_checkpoint(ck["model"], strict_wam=with_wam)
    model.to(device).eval()
    stats = {k: v.to(device=device, dtype=torch.float32) for k, v in ck["stats"].items()}
    for k in ("state_mean", "state_std", "action_mean", "action_std"):
        if tuple(stats[k].shape) != (7,):
            raise ValueError(f"bad normalisation field {k}")
    return model, stats, ck


@torch.no_grad()
def evaluate(model, loader, stats, device, noise="zero", max_batches=None, seed=0, amp=False):
    model.eval()
    g = torch.Generator(device=device).manual_seed(seed)
    std = stats["action_std"].to(device)
    ne = model.config.n_action_steps
    fm, n, e_all, e_exec, n_all, n_exec, jump, n_jump = 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    per_joint = torch.zeros(7, device=device)
    torch_state = torch.get_rng_state()
    torch.manual_seed(seed)
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        b = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, _ = model.fm.loss(dict(model.fm_inputs(b, model.visual(b["images"])), action=b["action"], action_is_pad=b["action_is_pad"]))
        fm += float(loss) * len(b["state"]); n += len(b["state"])
        pred = model.sample(b, noise=noise, generator=g)
        err = (pred - b["action"]).abs() * std
        keep = (~b["action_is_pad"]).float()[..., None]
        e_all += float((err * keep).sum()); n_all += float(keep.sum()) * 7
        e_exec += float((err[:, :ne] * keep[:, :ne]).sum()); n_exec += float(keep[:, :ne].sum()) * 7
        per_joint += (err * keep).sum((0, 1))
        # within-chunk smoothness of executed actions (de-normalised step size), vs the recorded demo
        d_pred = ((pred[:, 1:ne] - pred[:, :ne - 1]).abs() * std)
        jump += float(d_pred.mean()) * len(pred); n_jump += len(pred)
    torch.set_rng_state(torch_state)
    return dict(fm_loss=fm / max(n, 1), action_mae=e_all / max(n_all, 1), action_mae_exec=e_exec / max(n_exec, 1),
                action_mae_per_joint=(per_joint / max(n_all / 7, 1)).cpu().numpy().round(4).tolist(),
                exec_step_size=jump / max(n_jump, 1), samples=n, noise=noise)


def build_config(args) -> ResNetFMConfig:
    kw = dict(method=args.method, horizon=args.horizon, n_action_steps=args.n_action_steps, num_steps=args.num_steps,
              vision_tokens=args.vision_tokens, tactile_tokens=args.tactile_tokens, lora_rank=args.lora_rank,
              lora_alpha=args.lora_alpha, noise=args.noise)
    if METHODS[args.method][2]:
        kw.update(wam=dict(horizon=args.wam_horizon, lambda_future=args.lambda_future, lambda_contrast=args.lambda_contrast,
                           lambda_tactile=args.lambda_tactile), vae_teacher=str(Path(args.vae_teacher).resolve()))
    return ResNetFMConfig(**kw)


def cmd_train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    mode = METHODS[args.method][0]
    cache = Path(args.cache_root) / args.task / mode
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    from ..dataset.blocks import load_index

    idx = load_index(cache)
    last = out / "last.pt"
    resume = last if (last.exists() and not args.no_resume) else None
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        cfg, split = ResNetFMConfig.from_dict(ck["config"]), ck["split"]
        stats = {k: v.numpy() for k, v in ck["stats"].items()}
        if cfg.method != args.method:
            raise ValueError("resume checkpoint method differs")
        print(f"[RESUME] {resume} at step {ck['step']}", flush=True)
    else:
        cfg = build_config(args)
        split = default_split(idx, args.split_seed)
        stats = stats_for(idx, split["train"])
    tr, va = [tuple(k) for k in split["train"]], [tuple(k) for k in split["val"]]
    if set(tr) & set(va):
        raise RuntimeError("train/validation overlap")
    meta = dict(task=args.task, mode=mode, cache=str(cache), index_sha256=json.loads(Paths(cache).manifest.read_text())["index_sha256"],
                train_args=vars(args) | {"fn": None})
    (out / "split.json").write_text(json.dumps(split, indent=2))
    (out / "config.json").write_text(json.dumps(dict(config=cfg.to_dict(), meta=meta), indent=2, default=str))
    train_ds = dataset(cache, tr, stats, cfg)
    val_ds = dataset(cache, va, stats, cfg, with_wam=False)
    print(f"[DATA] {args.method}: train {len(tr)} eps / {len(train_ds)} samples; val {len(va)} eps / {len(val_ds)} samples", flush=True)
    g = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True,
                        persistent_workers=args.workers > 0, generator=g)
    vrows = np.sort(np.random.default_rng(0).choice(len(val_ds), size=min(args.val_samples, len(val_ds)), replace=False))
    vloader = DataLoader(torch.utils.data.Subset(val_ds, vrows), batch_size=args.batch_size, shuffle=False, num_workers=min(args.workers, 2))
    device = args.device
    model = ResNetFMPolicy(cfg).to(device)
    meta["visual"] = model.visual.provenance
    if model.fm.tactile_encoder is not None:
        meta["tactile"] = model.fm.tactile_encoder.describe()
    if model.teacher is not None:
        meta["teacher"] = dict(path=model.teacher.path, sha256=model.teacher.sha256, dim=model.teacher.dim)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.lr_backbone, args.weight_decay), betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    step, history, best = 0, [], float("inf")
    if resume:
        model.load_from_checkpoint(ck["model"])
        opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        step, history = ck["step"], ck.get("history", [])
        best = min([h["val"]["action_mae"] for h in history] or [float("inf")])
        if (ck.get("rng") or {}).get("torch") is not None:
            torch.set_rng_state(ck["rng"]["torch"])
    params = [p for p in model.parameters() if p.requires_grad]
    amp = args.amp and device.startswith("cuda")
    n_vis = sum(p.numel() for p in model.visual.parameters() if p.requires_grad)
    n_tac = sum(p.numel() for p in model.fm.tactile_encoder.parameters() if p.requires_grad) if model.fm.tactile_encoder is not None else 0
    n_wam = sum(p.numel() for p in model.wam.parameters()) if model.wam is not None else 0
    print(f"[MODEL] {sum(p.numel() for p in params) / 1e6:.2f}M trainable (ResNet18 {n_vis / 1e6:.2f}M, tactile {n_tac / 1e6:.2f}M, "
          f"WAM {n_wam / 1e6:.2f}M); amp={'bf16' if amp else 'off'}; steps={args.steps}; batch={args.batch_size}", flush=True)
    status = out / "status.json"
    t0, it = time.time(), iter(loader)
    model.train()
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader); batch = next(it)
        b = to_device(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss, info = model.loss(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        if not torch.isfinite(loss) or not torch.isfinite(gn):
            raise RuntimeError(f"non-finite loss/grad at step {step}")
        opt.step(); sched.step(); model.update_target(); step += 1
        if step % args.log_every == 0:
            gv = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in model.visual.parameters() if p.grad is not None))
            print(f"[TRAIN] step {step} " + " ".join(f"{k} {v:.4g}" for k, v in info.items()) + f" grad {float(gn):.3f} grad_resnet {gv:.3f} "
                  f"lr {sched.get_last_lr()[1]:.2e} {(time.time() - t0) / max(step - (ck['step'] if resume else 0), 1):.3f}s/it", flush=True)
            status.write_text(json.dumps(dict(method=args.method, step=step, steps=args.steps, time=time.time())))
        if step % args.eval_every == 0 or step == args.steps:
            v = evaluate(model, vloader, {k: torch.as_tensor(x) for k, x in stats.items()}, device, noise=cfg.noise, seed=0)
            model.train()
            history.append(dict(step=step, train=info, val=v, time=time.time() - t0))
            print(f"[VAL] step {step} fm {v['fm_loss']:.4f} action_mae {v['action_mae']:.3f} exec_mae {v['action_mae_exec']:.3f}", flush=True)
            save_checkpoint(out / "last.pt", model, cfg, stats, split, meta, step, opt, sched, history)
            if v["action_mae"] < best:
                best = v["action_mae"]
                save_checkpoint(out / "best.pt", model, cfg, stats, split, meta, step, history=history, deploy_only=True)
            (out / "history.json").write_text(json.dumps(history, indent=2))
            status.write_text(json.dumps(dict(method=args.method, step=step, steps=args.steps, time=time.time(), best_action_mae=best)))
    (out / "DONE").write_text(json.dumps(dict(step=step, best_action_mae=best, seconds=time.time() - t0)))
    print(f"[DONE] {args.method} {step} steps; best val action MAE {best:.3f} -> {out}", flush=True)


def _eval_cache(ck, cache_root=None):
    """Cache folder for evaluating a checkpoint: <cache_root>/<task>/<mode> when a cache root is given (or $SEEINGTOUCH_CACHE
    is set), else the cache recorded in the checkpoint (self-trained runs). Released checkpoints record the research cache
    name, so they are evaluated against the user's own `seeingtouch prepare` output."""
    meta = ck["meta"]
    root = cache_root or os.environ.get("SEEINGTOUCH_CACHE")
    cache = Path(root) / meta["task"] / meta["mode"] if root else Path(meta["cache"])
    if not Paths(cache).index.exists():
        raise SystemExit(f"no prepared cache at {cache}: run `seeingtouch prepare --task {meta['task']} --mode {meta['mode']}` "
                         f"(and pass --cache-root if it is not ./cache)")
    want, got = meta.get("index_sha256"), json.loads(Paths(cache).manifest.read_text()).get("index_sha256")
    if want and got != want:
        raise SystemExit(f"cache index {got} does not match the checkpoint's training index {want}: {cache}")
    return cache


def cmd_evaluate(args):
    model, stats, ck = load_checkpoint(args.checkpoint, args.device)
    cfg = model.config
    ds = dataset(_eval_cache(ck, args.cache_root), [tuple(k) for k in ck["split"]["val"]], {k: v.cpu().numpy() for k, v in stats.items()}, cfg, with_wam=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    res = {}
    for noise in ("zero", "random"):
        res[noise] = evaluate(model, loader, stats, args.device, noise=noise, seed=args.seed)
    res.update(checkpoint=str(args.checkpoint), method=cfg.method, step=ck["step"], val_episodes=len(ck["split"]["val"]), deploy_noise=cfg.noise)
    print(json.dumps(res, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(res, indent=2))


def add_commands(sub, common):
    s = common(sub.add_parser("train"))
    s.add_argument("--method", required=True, choices=list(METHODS))
    s.add_argument("--output", required=True)
    s.add_argument("--no-resume", action="store_true")
    s.add_argument("--device", default="cuda")
    s.add_argument("--steps", type=int, default=20000)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--lr", type=float, default=1e-4)
    s.add_argument("--lr-backbone", type=float, default=1e-5, help="ResNet18 LR (LeRobot ACT convention)")
    s.add_argument("--weight-decay", type=float, default=1e-4)
    s.add_argument("--warmup", type=int, default=1000)
    s.add_argument("--grad-clip", type=float, default=1.0)
    s.add_argument("--amp", action=__import__("argparse").BooleanOptionalAction, default=True)
    s.add_argument("--workers", type=int, default=6)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split-seed", type=int, default=0)
    s.add_argument("--val-samples", type=int, default=1024)
    s.add_argument("--eval-every", type=int, default=2000)
    s.add_argument("--log-every", type=int, default=100)
    s.add_argument("--horizon", type=int, default=50)
    s.add_argument("--n-action-steps", type=int, default=30)
    s.add_argument("--num-steps", type=int, default=10)
    s.add_argument("--vision-tokens", type=int, default=16)
    s.add_argument("--tactile-tokens", type=int, default=4)
    s.add_argument("--lora-rank", type=int, default=8)
    s.add_argument("--lora-alpha", type=float, default=16.0)
    s.add_argument("--noise", default="zero", choices=["zero", "random"])
    s.add_argument("--wam-horizon", type=int, default=15)
    # WAM loss weights (defaults = the published SeeingTouch-WAM objective); 0 disables a term (ablation)
    s.add_argument("--lambda-future", type=float, default=0.1)
    s.add_argument("--lambda-contrast", type=float, default=0.05)
    s.add_argument("--lambda-tactile", type=float, default=0.05)
    s.add_argument("--vae-teacher", default="", help="gated DM-Tac VAE teacher.pt (required for vision_led_wam / vision_only_wam)")
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("evaluate")
    s.add_argument("--checkpoint", required=True)
    s.add_argument("--device", default="cuda")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--output")
    s.add_argument("--cache-root", default=None, help="prepared cache root (default: $SEEINGTOUCH_CACHE, else the checkpoint's cache)")
    s.set_defaults(fn=cmd_evaluate)
