# SeeingTouch release: extracted from src/lerobot/seeing_touch/resnet_fm/runtime.py (research code); edits: import paths only
"""Online runtime for a trained ResNetFMPolicy, with the same ACT-compatible interface as dino_fm.runtime.DinoFMRuntime
(used unchanged by the existing ReBot rollout loop through dino_fm.rollout).

Deployment graph: raw front/wrist RGB (480x640) --resize_rgb (same function as the training cache)--> ResNet18 -->
FM core (+ online tactile encoder for the four tactile methods) --> 50 normalised actions; the first 30 are queued and
executed at 30 Hz, then a new chunk is predicted. vision_led_wam is loaded WITHOUT its WAM / EMA target / VAE teacher
(`load_checkpoint(with_wam=False)`), so no future prediction, tactile teacher or reranking exists at deployment.
"""
from __future__ import annotations

import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from ..dataset.cache import resize_rgb
from ..training.train_policy import load_checkpoint


class ResNetFMRuntime(nn.Module):
    def __init__(self, checkpoint, device="cuda", noise: str | None = None):
        super().__init__()
        self.device = torch.device(device)
        self.model, self.stats, self.ck = load_checkpoint(checkpoint, device, with_wam=False)
        cfg = self.model.config
        if self.model.wam is not None or self.model.teacher is not None or self.model.target_visual is not None:
            raise RuntimeError("deployment graph must not contain WAM / VAE teacher / EMA target")
        self.noise = noise or cfg.noise
        from ..policy.resnet_fm import SEEING_MODE

        self.seeing_mode = SEEING_MODE[cfg.method]  # producer LED mode / recorder schema (vision_led_wam -> LED on)
        self.config = SimpleNamespace(chunk_size=cfg.horizon, n_action_steps=cfg.n_action_steps, temporal_ensemble_coeff=None,
                                      method=cfg.method, mode=cfg.mode, uses_tactile=cfg.uses_tactile, online_tactile=cfg.online_tactile)
        self.offsets = tuple(cfg.tactile_offsets) if cfg.online_tactile else ()
        self._action_queue = deque()
        self._depth = deque(maxlen=(max(self.offsets) if self.offsets else 0) + 1)
        self._gen = torch.Generator(device=self.device).manual_seed(0)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    def reset(self):
        self._action_queue.clear()
        self._depth.clear()

    def observe_depth(self, depth: np.ndarray):
        d = np.asarray(depth, np.float32)
        if d.shape != (240, 320) or not np.isfinite(d).all():
            raise ValueError("DM-Tac depth must be finite float32 240x320")
        self._depth.append(d)

    def depth_frames(self) -> list:
        n = len(self._depth)
        return [self._depth[max(0, n - 1 - k)] for k in self.offsets]

    def make_batch(self, front: np.ndarray, wrist: np.ndarray, state: np.ndarray) -> dict:
        for name, im in (("front", front), ("wrist", wrist)):
            if im.shape != (480, 640, 3) or im.dtype != np.uint8:
                raise ValueError(f"invalid {name} RGB {im.shape} {im.dtype}")
        s = torch.as_tensor(np.asarray(state, np.float32), device=self.device)
        if s.shape != (7,) or not torch.isfinite(s).all():
            raise ValueError("state must be finite [7]")
        images = np.stack([resize_rgb(front), resize_rgb(wrist)])[None]  # [1,2,224,224,3] uint8
        batch = {"images": torch.from_numpy(images).to(self.device), "state": ((s - self.stats["state_mean"]) / self.stats["state_std"])[None]}
        if self.config.uses_tactile:
            if not self._depth:
                raise RuntimeError("tactile policy requires live DM-Tac depth (observe_depth) before inference")
            batch["depth"] = torch.from_numpy(np.stack(self.depth_frames())).to(self.device)[None]
        return batch

    def encode(self, batch: dict) -> dict:
        """Leakage guard used by the hardware-free check: non-tactile policies must never receive depth."""
        if not self.config.uses_tactile and ("depth" in batch or "depth_prev" in batch):
            raise ValueError(f"tactile leakage: {self.config.method} must not receive DM-Tac depth")
        return batch

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict) -> torch.Tensor:
        chunk = self.model.sample(self.encode(batch), noise=self.noise, generator=self._gen)
        if not torch.isfinite(chunk).all():
            raise RuntimeError("non-finite action chunk")
        return chunk

    @torch.no_grad()
    def select_action(self, batch: dict) -> torch.Tensor:
        if not self._action_queue:
            self._action_queue.extend(self.predict_action_chunk(batch)[0, : self.config.n_action_steps])
        return self._action_queue.popleft()[None]

    def denormalize(self, action_norm: torch.Tensor) -> np.ndarray:
        return (action_norm * self.stats["action_std"] + self.stats["action_mean"]).detach().cpu().numpy()

    def benchmark(self, iterations=50, warmup=5) -> dict:
        rng = np.random.default_rng(0)
        front = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        wrist = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
        state = self.stats["state_mean"].cpu().numpy()
        self.reset()
        if self.config.uses_tactile:
            for _ in range(self._depth.maxlen):
                self.observe_depth(np.abs(rng.normal(0, 0.05, (240, 320))).astype(np.float32))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        times = {"pack_ms": [], "chunk_ms": [], "total_ms": []}
        for i in range(warmup + iterations):
            t0 = time.perf_counter()
            b = self.make_batch(front, wrist, state)
            t1 = time.perf_counter()
            c = self.predict_action_chunk(b)
            torch.cuda.synchronize() if cuda else None
            t2 = time.perf_counter()
            assert c.shape == (1, self.config.chunk_size, 7)
            if i >= warmup:
                for k, v in zip(times, (t1 - t0, t2 - t1, t2 - t0)):
                    times[k].append(v * 1e3)
        pct = {k: dict(p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), max=float(np.max(v))) for k, v in times.items()}
        pct["chunk_total_ms"] = pct["total_ms"]
        return dict(method=self.config.method, device=str(self.device), iterations=iterations, noise=self.noise, **pct,
                    per_tick_budget_ms=1000 / 30, chunk_every_ticks=self.config.n_action_steps,
                    peak_gpu_mem_gb=torch.cuda.max_memory_allocated(self.device) / 1e9 if cuda else None,
                    params=dict(total=sum(p.numel() for p in self.model.parameters()),
                                visual=sum(p.numel() for p in self.model.visual.parameters()),
                                wam=0, vae=0))
