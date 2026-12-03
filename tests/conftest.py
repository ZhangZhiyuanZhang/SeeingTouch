"""Shared fixtures. Hardware is never used: robots, serial ports and sensors are mocks."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _make_cache(root: Path, n_blocks=2, n_eps=3, ep_len=70, seed=0):
    """Tiny synthetic cache with the exact on-disk contract of seeingtouch.dataset.cache (index/images/depth + .done)."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    rows = [(b, e, f) for b in range(n_blocks) for e in range(n_eps) for f in range(ep_len)]
    n = len(rows)
    blk, ep, fr = (np.array(c) for c in zip(*rows))
    np.savez(root / "index.npz", block=blk.astype(np.int16), episode=ep.astype(np.int32), frame=fr.astype(np.int32),
             timestamp=(fr / 30.0).astype(np.float64), state=rng.normal(0, 20, (n, 7)).astype(np.float32),
             action=rng.normal(0, 20, (n, 7)).astype(np.float32), valid=np.ones(n, bool),
             block_names=np.array([f"block_{2 * b:03d}" for b in range(n_blocks)]))
    imgs = np.lib.format.open_memmap(root / "images.npy", "w+", np.uint8, (n, 2, 224, 224, 3))
    imgs[:] = rng.integers(0, 256, imgs.shape, dtype=np.uint8)
    del imgs
    dep = np.lib.format.open_memmap(root / "depth.npy", "w+", np.float32, (n, 240, 320))
    dep[:] = np.abs(rng.normal(0, 0.05, dep.shape)).astype(np.float32)
    del dep
    for k in ("images", "depth"):
        (root / f"{k}.done").write_text(json.dumps({"frames": n}))
    return root


@pytest.fixture
def tiny_cache(tmp_path):
    return _make_cache(tmp_path / "cache")


@pytest.fixture
def tiny_teacher(tmp_path):
    """A gated-teacher artefact with the release format (random VAE weights; only shapes/plumbing are tested)."""
    from seeingtouch.wam.tactile_vae import TactileVAE, VAEConfig, save_vae

    torch.manual_seed(0)
    cfg = VAEConfig()
    vae = TactileVAE(cfg).eval()
    with torch.no_grad():
        dim = vae.teacher_vector(torch.zeros(1, 1, 240, 320)).shape[1]
    path = tmp_path / "teacher.pt"
    save_vae(path, vae, cfg, 0, {}, [], extra={"teacher": {"mean": torch.zeros(dim), "std": torch.ones(dim), "dim": dim}})
    return path


def env_dir(name):
    v = os.environ.get(name)
    return Path(v) if v and Path(v).exists() else None
