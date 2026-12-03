# SeeingTouch release: extracted from src/lerobot/seeing_touch/resnet_fm/data.py (research code); edits: env-configurable data/cache roots (no absolute paths); index always rebuilt by the validated builder instead of copying a DINO-FM cache
"""Seeing Touch V3 data: index (shared with DINO-FM), 224x224 RGB cache, DM-Tac depth cache, policy/VAE datasets.

Source data is read-only. Per mode (vision_depth = LED off, vision_led = LED on) the cache directory
outputs/seeing_touch_resnet_fm/cache/<task>/<mode>/ holds:
  index.npz      copy of the DINO-FM index (same accepted episodes / frame order; sha256 recorded in manifest)
  images.npy     uint8 [N, 2(front, wrist), 224, 224, 3]; PIL bilinear resize of the recorded 480x640 RGB
                 (identical function `resize_rgb` is used by the rollout runtime -> train/deploy parity)
  depth.npy      float32 [N, 240, 320] raw SDK depth (LED off: observation.dmtac_depth, LED on: analysis.dmtac_depth)

Temporal contract (row r = frame t of an episode, rows of one episode are contiguous and ordered):
  * observation at t: images[r], state[r] (follower joint state, recorded at the same tick as action[r])
  * action chunk: action[t .. t+H-1], padded with the last action past the episode end (`action_is_pad`)
  * tactile frames (online tactile methods): depth at t-k for the encoder offsets, clamped to the episode start
  * WAM targets (vision_led_wam): images/depth at t+K (K = wam_horizon) and A_demo = action[t .. t+K-1]
    (the commands issued between the current observation and the future target); `future_valid` is False when
    t+K is beyond the episode end (no padding is ever used as a target)
"""
from __future__ import annotations

import hashlib
import os
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import blocks as D

IMAGE_SIZE = 224
CAMERAS = D.CAMERAS
JOINTS = D.JOINTS
DEFAULT_CACHE = Path(os.environ.get("SEEINGTOUCH_CACHE", "cache"))
DEFAULT_DATA = os.environ.get("SEEINGTOUCH_DATA", "data") + "/seeing_touch_{task}_abab_100"


def resize_rgb(img: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """480x640x3 uint8 RGB -> size x size x 3 uint8 (PIL bilinear; same as the ACT Seeing Touch pipeline)."""
    from PIL import Image

    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"expected uint8 HxWx3 RGB, got {img.shape} {img.dtype}")
    return np.asarray(Image.fromarray(img).resize((size, size), Image.Resampling.BILINEAR))


class Paths:
    def __init__(self, root):
        self.root = Path(root)

    index = property(lambda s: s.root / "index.npz")
    manifest = property(lambda s: s.root / "manifest.json")
    images = property(lambda s: s.root / "images.npy")
    depth = property(lambda s: s.root / "depth.npy")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prepare_cache(task: str, mode: str, data_root: str | None = None, cache_root=DEFAULT_CACHE) -> dict:
    """Build (resumably, `.done` markers) the index copy, image cache and depth cache for one (task, mode)."""
    root = data_root or DEFAULT_DATA.format(task=task)
    out = Paths(Path(cache_root) / task / mode)
    out.root.mkdir(parents=True, exist_ok=True)
    man = json.loads(out.manifest.read_text()) if out.manifest.exists() else {}
    if not out.index.exists():
        if True:  # release: always the validated index builder (reproduces every paper index; see tests/test_reproduce_index.py)
            report = D.validate(root, task, mode, expected_blocks=5, expected_episodes_per_block=10)
            (out.root / "validation.json").write_text(json.dumps(report, indent=2))
            if not report["ok"]:
                raise RuntimeError(f"{task}/{mode} validation failed: {report['summary']} {report['errors']} (see {out.root / 'validation.json'})")
            D.build_index(root, task, mode, out.root, report)
            man.update(index_source="seeingtouch.dataset.blocks.build_index (validated: validation.json)",
                       source=D._source_identity(D._blocks(Path(root), task, mode)))
    idx = D.load_index(out.root)
    n = len(idx["frame"])
    man.update(task=task, mode=mode, data_root=str(root), index_sha256=sha256_file(out.index), frames=n, episodes=len(D.episode_keys(idx)))
    # ---- images
    done = out.images.with_suffix(".done")
    if not done.exists():
        t0 = time.perf_counter()
        arr = np.lib.format.open_memmap(out.images, "w+", np.uint8, (n, 2, IMAGE_SIZE, IMAGE_SIZE, 3))
        for ci, cam in enumerate(CAMERAS):
            filled = np.zeros(n, bool)
            for r, im in D.iter_block_frames(Path(root), task, mode, cam, idx):
                if im.shape != (480, 640, 3):
                    raise RuntimeError(f"unexpected {cam} frame shape {im.shape}")
                arr[r, ci] = resize_rgb(im)
                filled[r] = True
            if not filled.all():
                raise RuntimeError(f"{cam}: {int((~filled).sum())} frames missing")
            print(f"[CACHE] {mode} {cam}: {n} frames ({time.perf_counter() - t0:.0f}s)", flush=True)
        arr.flush()
        del arr
        done.write_text(json.dumps(dict(frames=n, shape=[n, 2, IMAGE_SIZE, IMAGE_SIZE, 3], resize="PIL bilinear", seconds=time.perf_counter() - t0)))
    man["images"] = json.loads(done.read_text())
    # ---- depth (lossless float32 copy of the recorded SDK depth)
    done = out.depth.with_suffix(".done")
    if not done.exists():
        t0 = time.perf_counter()
        arr = np.lib.format.open_memmap(out.depth, "w+", np.float32, (n, 240, 320))
        filled = np.zeros(n, bool)
        for start, depth in D.iter_episode_depth(Path(root), task, mode, idx):
            arr[start:start + len(depth)] = depth
            filled[start:start + len(depth)] = True
        if not filled.all():
            raise RuntimeError(f"depth: {int((~filled).sum())} rows missing")
        arr.flush()
        del arr
        done.write_text(json.dumps(dict(frames=n, key=D.DEPTH_KEYS[mode], seconds=time.perf_counter() - t0)))
        print(f"[CACHE] {mode} depth: {n} frames", flush=True)
    man["depth"] = json.loads(done.read_text())
    out.manifest.write_text(json.dumps(man, indent=2))
    return man


def episode_bounds(idx: dict):
    ep = idx["block"].astype(np.int64) * 100000 + idx["episode"]
    change = np.r_[True, ep[1:] != ep[:-1]]
    starts = np.nonzero(change)[0]
    ends = np.r_[starts[1:], len(ep)]
    return np.repeat(starts, ends - starts), np.repeat(ends, ends - starts)


def default_split(idx: dict, seed: int = 0) -> dict:
    s = D.split_episodes(D.episode_keys(idx), 1, seed)
    return dict(train=[list(k) for k in s["train"]], val=[list(k) for k in s["val"]], rule=s["rule"])


def stats_for(idx: dict, train_keys) -> dict:
    return D.normalization(idx, [tuple(k) for k in train_keys])


class PolicyDataset(Dataset):
    """Samples for the ResNet18 + FM policies (see module docstring for the temporal contract)."""

    def __init__(self, cache, keys, stats: dict, horizon: int, depth_offsets: tuple = (), wam_horizon: int = 0):
        p = Paths(cache)
        self.idx = D.load_index(p.root)
        self.images = np.load(p.images, mmap_mode="r")
        n = len(self.idx["frame"])
        if self.images.shape != (n, 2, IMAGE_SIZE, IMAGE_SIZE, 3) or not p.images.with_suffix(".done").exists():
            raise FileNotFoundError(f"image cache incomplete: {p.images}")
        self.offsets, self.wam_horizon = tuple(depth_offsets), int(wam_horizon)
        self.depth = None
        if self.offsets or self.wam_horizon:
            if not p.depth.with_suffix(".done").exists():
                raise FileNotFoundError(f"depth cache incomplete: {p.depth}")
            self.depth = np.load(p.depth, mmap_mode="r")
        mask = D.episode_mask(self.idx, [tuple(k) for k in keys]) & self.idx["valid"].astype(bool)
        self.rows = np.nonzero(mask)[0]
        if not len(self.rows):
            raise ValueError("no samples")
        self.ep_start, self.ep_end = episode_bounds(self.idx)
        self.horizon = horizon
        self.state = ((self.idx["state"] - stats["state_mean"]) / stats["state_std"]).astype(np.float32)
        self.action = ((self.idx["action"] - stats["action_mean"]) / stats["action_std"]).astype(np.float32)

    def __len__(self):
        return len(self.rows)

    def frame_rows(self, r: int) -> list[int]:
        return [max(int(self.ep_start[r]), r - k) for k in self.offsets]

    def __getitem__(self, i):
        r = int(self.rows[i])
        end = int(self.ep_end[r])
        span = np.arange(r, r + self.horizon)
        out = {"images": torch.from_numpy(np.ascontiguousarray(self.images[r])),
               "state": torch.from_numpy(self.state[r]),
               "action": torch.from_numpy(self.action[np.minimum(span, end - 1)]),
               "action_is_pad": torch.from_numpy(span >= end),
               "row": torch.tensor(r)}
        if self.offsets:
            out["depth"] = torch.from_numpy(np.stack([np.asarray(self.depth[j]) for j in self.frame_rows(r)]))
        if self.wam_horizon:
            k = self.wam_horizon
            valid = r + k < end  # the future target must be a real recorded frame of the same episode
            fr = r + k if valid else r  # placeholder row when invalid (masked out of every WAM loss)
            out["future_images"] = torch.from_numpy(np.ascontiguousarray(self.images[fr]))
            out["future_depth"] = torch.from_numpy(np.asarray(self.depth[fr]))[None]
            out["future_valid"] = torch.tensor(bool(valid))
            out["future_row"] = torch.tensor(fr)
        return out


class DepthDataset(Dataset):
    """Single DM-Tac depth frames (+ the frame `change_k` earlier in the same episode, when it exists) for the VAE."""

    def __init__(self, caches: list, keys_per_cache: list, change_k: int = 3):
        self.depths, self.items = [], []
        for ci, (cache, keys) in enumerate(zip(caches, keys_per_cache)):
            p = Paths(cache)
            if not p.depth.with_suffix(".done").exists():
                raise FileNotFoundError(f"depth cache incomplete: {p.depth}")
            idx = D.load_index(p.root)
            self.depths.append(np.load(p.depth, mmap_mode="r"))
            start, _ = episode_bounds(idx)
            rows = np.nonzero(D.episode_mask(idx, [tuple(k) for k in keys]) & idx["valid"].astype(bool))[0]
            for r in rows:
                prev = r - change_k
                self.items.append((ci, int(r), int(prev) if prev >= start[r] else -1))
        self.change_k = change_k

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ci, r, prev = self.items[i]
        d = self.depths[ci]
        x = torch.from_numpy(np.asarray(d[r]))[None]
        xp = torch.from_numpy(np.asarray(d[prev]))[None] if prev >= 0 else torch.zeros_like(x)
        return {"depth": x, "depth_prev": xp, "has_prev": torch.tensor(prev >= 0), "src": torch.tensor(ci), "row": torch.tensor(r)}
