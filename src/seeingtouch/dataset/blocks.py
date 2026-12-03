# SeeingTouch release: extracted from src/lerobot/seeing_touch/dino_fm/data.py (research code); edits: removed build_vision_cache (DINOv3 features) and build_tactile_cache (tactile-encoder baselines); rest verbatim
"""Seeing Touch dataset validation, episode splits, normalisation and frozen-feature caches (no hardware).

Layout read (written by the formal collection pipeline):
    <data_root>/<task>/<vision_led|vision_depth>/block_XXX/{meta/info.json, meta/episodes/*.parquet, data/*.parquet,
                                                           videos/observation.images.{front,wrist}/*/*.mp4, seeing_touch.json}
Depth keys are verified, never assumed: LED-on blocks store `analysis.dmtac_depth`, LED-off `observation.dmtac_depth`.
"""
from __future__ import annotations

import glob
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CAMERAS = ("front", "wrist")
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper")
DEPTH_KEYS = {"vision_led": "analysis.dmtac_depth", "vision_depth": "observation.dmtac_depth"}
FPS = 30
MIN_EPISODE_FRAMES = 60          # 2 s; the 1-frame pedal-bounce saves seen in Peg block 008/009 attempts are rejected
MIN_VALID_FRACTION = 0.98        # per-episode fraction of frames passing sensor/camera/LED validity
VALIDITY_COLUMNS = ("observation.dmtac_valid", "observation.front_valid", "observation.wrist_valid", "observation.led_verified")


def _blocks(root: Path, task: str, mode: str) -> list[Path]:
    return sorted(Path(p) for p in glob.glob(str(root / task / mode / "block_[0-9][0-9][0-9]")))


def _episodes_meta(block: Path) -> list[dict]:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(block / "meta/episodes/*/*.parquet")))
    return [r for f in files for r in pq.read_table(f).to_pylist()]


def _plain(chunked):
    """Combine chunks and unwrap Arrow extension types (HF `datasets` registers Array2D etc. when imported)."""
    a = chunked.combine_chunks()
    while hasattr(a, "storage"):
        a = a.storage
    return a


def _col(table, name) -> np.ndarray:
    """Scalar column stored either as a plain array or a length-1 list -> 1-D numpy."""
    a = _plain(table[name])
    if hasattr(a, "flatten"):
        a = a.flatten()
    return np.asarray(a.to_numpy(zero_copy_only=False))


def _vec(table, name, dim=7) -> np.ndarray:
    return np.asarray(_plain(table[name]).flatten().to_numpy(), np.float32).reshape(-1, dim)


def _count_video_packets(path: Path, segments: list[tuple[float, float]]) -> list[int]:
    """Demux-only (no decode) packet count per [from, to) timestamp segment."""
    import av

    counts = [0] * len(segments)
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        for pkt in c.demux(s):
            if pkt.pts is None:
                continue
            ts = float(pkt.pts * s.time_base)
            for i, (a, b) in enumerate(segments):
                if a - 1e-5 <= ts < b - 1e-5:
                    counts[i] += 1
                    break
    return counts


def validate(root: str | Path, task: str, mode: str, expected_blocks: int | None = None,
             expected_episodes_per_block: int | None = None, check_videos: bool = True) -> dict:
    """Validate schema/completeness of one (task, mode). Returns a JSON-able report with per-episode verdicts."""
    import pyarrow.dataset as pads

    root = Path(root)
    if mode not in DEPTH_KEYS:
        raise ValueError(f"mode must be one of {list(DEPTH_KEYS)}")
    blocks = _blocks(root, task, mode)
    report = dict(root=str(root), task=task, mode=mode, depth_key=DEPTH_KEYS[mode], blocks=[], errors=[], episodes=[])
    if not blocks:
        report["errors"].append(f"no blocks under {root / task / mode}")
    if expected_blocks is not None and len(blocks) != expected_blocks:
        report["errors"].append(f"expected {expected_blocks} blocks, found {len(blocks)}")
    for block in blocks:
        b = dict(block=block.name, errors=[])
        report["blocks"].append(b)
        try:
            info = json.loads((block / "meta/info.json").read_text())
            st = json.loads((block / "seeing_touch.json").read_text())
            eps = _episodes_meta(block)
        except Exception as exc:  # missing/corrupt metadata -> whole block rejected
            b["errors"].append(f"metadata unreadable: {exc}")
            continue
        feats = info["features"]
        if st.get("collection_mode") != mode:
            b["errors"].append(f"seeing_touch.json collection_mode={st.get('collection_mode')} != {mode}")
        exp = st.get("experiment", {})
        if exp.get("task") not in (None, task):
            b["errors"].append(f"experiment task {exp.get('task')} != {task}")
        if DEPTH_KEYS[mode] not in feats:
            b["errors"].append(f"depth key {DEPTH_KEYS[mode]} missing (have {[k for k in feats if 'dmtac_depth' in k]})")
        other = DEPTH_KEYS["vision_led" if mode == "vision_depth" else "vision_depth"]
        if other in feats:
            b["errors"].append(f"unexpected depth key {other} for {mode}")
        for key, shape in (("action", [7]), ("observation.state", [7]), (DEPTH_KEYS[mode], [240, 320])):
            if key in feats and list(feats[key]["shape"]) != shape:
                b["errors"].append(f"{key} shape {feats[key]['shape']} != {shape}")
        for key in ("action", "observation.state"):
            names = feats.get(key, {}).get("names")
            if names is not None and list(names) != [j + ".pos" for j in JOINTS]:
                b["errors"].append(f"{key} joint order {names}")
        for cam in CAMERAS:
            f = feats.get(f"observation.images.{cam}")
            if f is None or list(f["shape"]) != [480, 640, 3]:
                b["errors"].append(f"camera {cam} missing or not 480x640x3")
        if info.get("fps") != FPS:
            b["errors"].append(f"fps {info.get('fps')} != {FPS}")
        budget = expected_episodes_per_block or exp.get("episodes")
        b.update(info_episodes=info.get("total_episodes"), meta_episodes=len(eps), budget=budget)
        if info.get("total_episodes") != len(eps):
            b["errors"].append(f"info.total_episodes {info.get('total_episodes')} != meta rows {len(eps)}")
        if budget is not None and len(eps) != budget:
            b["errors"].append(f"{len(eps)} episodes != planned {budget}")
        dset = pads.dataset(str(block / "data"), format="parquet")
        cols = ["episode_index", "frame_index", "timestamp", "action", "observation.state", *VALIDITY_COLUMNS, "observation.led_mode"]
        missing_cols = [c for c in cols if c not in dset.schema.names]
        if missing_cols:
            b["errors"].append(f"missing columns {missing_cols}")
            continue
        table = dset.to_table(columns=cols)
        epi = _col(table, "episode_index")
        rows_total = len(epi)
        if rows_total != info.get("total_frames"):
            b["errors"].append(f"data rows {rows_total} != info.total_frames {info.get('total_frames')}")
        video_counts = {}
        if check_videos and not b["errors"]:
            for cam in CAMERAS:
                key = f"observation.images.{cam}"
                segs = [(e[f"videos/{key}/from_timestamp"], e[f"videos/{key}/to_timestamp"]) for e in eps]
                files = sorted(glob.glob(str(block / "videos" / key / "*" / "*.mp4")))
                if len(files) != 1:
                    b["errors"].append(f"{cam}: expected one video file, found {len(files)}")
                    continue
                try:
                    video_counts[cam] = _count_video_packets(Path(files[0]), segs)
                except Exception as exc:
                    b["errors"].append(f"{cam} video unreadable: {exc}")
        led_expected = 1 if mode == "vision_led" else 0
        for k, e in enumerate(eps):
            ep = e["episode_index"]
            m = epi == ep
            n = int(m.sum())
            reasons = []
            if n != e["length"]:
                reasons.append(f"rows {n} != meta length {e['length']}")
            if n < MIN_EPISODE_FRAMES:
                reasons.append(f"too short ({n} < {MIN_EPISODE_FRAMES} frames)")
            if n:
                fi = _col(table, "frame_index")[m]
                ts = _col(table, "timestamp")[m]
                if not np.array_equal(np.sort(fi), np.arange(n)):
                    reasons.append("frame_index not contiguous")
                if np.any(np.diff(ts[np.argsort(fi)]) <= 0):
                    reasons.append("timestamps not increasing")
                act = _vec(table, "action")[m]
                state = _vec(table, "observation.state")[m]
                if not (np.isfinite(act).all() and np.isfinite(state).all()):
                    reasons.append("non-finite action/state")
                ok = np.ones(n, bool)
                for c in VALIDITY_COLUMNS:
                    ok &= _col(table, c)[m].astype(int) == 1
                ok &= _col(table, "observation.led_mode")[m].astype(int) == led_expected
                frac = float(ok.mean())
                if frac < MIN_VALID_FRACTION:
                    reasons.append(f"valid fraction {frac:.3f} < {MIN_VALID_FRACTION}")
            else:
                frac = 0.0
            for cam, counts in video_counts.items():
                if counts[k] != n:
                    reasons.append(f"{cam} video frames {counts[k]} != rows {n}")
            report["episodes"].append(dict(block=block.name, episode=int(ep), length=n, valid_fraction=round(frac, 4),
                                           accepted=not reasons and not b["errors"], reasons=reasons + (["block error"] if b["errors"] else [])))
    acc = [e for e in report["episodes"] if e["accepted"]]
    report["summary"] = dict(blocks=len(blocks), episodes=len(report["episodes"]), accepted=len(acc),
                             rejected=len(report["episodes"]) - len(acc), accepted_frames=int(sum(e["length"] for e in acc)),
                             block_errors=sum(len(b["errors"]) for b in report["blocks"]) + len(report["errors"]))
    report["ok"] = report["summary"]["block_errors"] == 0 and report["summary"]["rejected"] == 0
    return report


def split_episodes(episode_keys: list[tuple[str, int]], val_per_block: int = 1, seed: int = 0) -> dict:
    """Deterministic episode-level split: `val_per_block` episodes from every block go to validation."""
    rng = np.random.default_rng(seed)
    by_block: dict[str, list[int]] = {}
    for b, e in sorted(episode_keys):
        by_block.setdefault(b, []).append(e)
    train, val = [], []
    for b, eps in sorted(by_block.items()):
        pick = set(rng.choice(eps, size=min(val_per_block, max(len(eps) - 1, 0)), replace=False).tolist()) if eps else set()
        for e in eps:
            (val if e in pick else train).append((b, e))
    return dict(train=train, val=val, seed=seed, rule=f"{val_per_block} validation episode(s) per block, numpy seed {seed}")


@dataclass
class CachePaths:
    root: Path

    @property
    def index(self):
        return self.root / "index.npz"

    @property
    def manifest(self):
        return self.root / "manifest.json"

    def vision(self, cam):
        return self.root / f"vision_{cam}.npy"

    def tactile(self, encoder):
        return self.root / f"tactile_{encoder}.npy"

    @property
    def depth(self):
        return self.root / "depth.npy"


def _source_identity(blocks: list[Path]) -> dict:
    h = hashlib.sha256()
    for b in blocks:
        for f in ("meta/info.json", "seeing_touch.json"):
            h.update((b / f).read_bytes())
        for f in sorted(glob.glob(str(b / "meta/episodes/*/*.parquet"))):
            h.update(Path(f).read_bytes())
    return dict(blocks=[str(b) for b in blocks], sha256=h.hexdigest())


def build_index(root: str | Path, task: str, mode: str, out: str | Path, report: dict) -> dict:
    """Write index.npz with every frame of every ACCEPTED episode (block order, episode order, frame order)."""
    import pyarrow.dataset as pads

    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    accepted = {(e["block"], e["episode"]) for e in report["episodes"] if e["accepted"]}
    blocks = _blocks(root, task, mode)
    cols = {k: [] for k in ("block", "episode", "frame", "timestamp", "state", "action", "valid")}
    for bi, block in enumerate(blocks):
        t = pads.dataset(str(block / "data"), format="parquet").to_table(
            columns=["episode_index", "frame_index", "timestamp", "action", "observation.state", *VALIDITY_COLUMNS, "observation.led_mode"])
        epi = _col(t, "episode_index")
        fi = _col(t, "frame_index")
        act = _vec(t, "action")
        st = _vec(t, "observation.state")
        ok = np.ones(len(epi), bool)
        for c in VALIDITY_COLUMNS:
            ok &= _col(t, c).astype(int) == 1
        ok &= _col(t, "observation.led_mode").astype(int) == (1 if mode == "vision_led" else 0)
        for e in _episodes_meta(block):
            ep = e["episode_index"]
            if (block.name, ep) not in accepted:
                continue
            m = np.nonzero(epi == ep)[0]
            m = m[np.argsort(fi[m])]
            n = len(m)
            cols["block"].append(np.full(n, bi, np.int16)); cols["episode"].append(np.full(n, ep, np.int32))
            cols["frame"].append(fi[m].astype(np.int32)); cols["timestamp"].append(_col(t, "timestamp")[m].astype(np.float64))
            cols["state"].append(st[m]); cols["action"].append(act[m]); cols["valid"].append(ok[m])
    idx = {k: np.concatenate(v) for k, v in cols.items()}
    idx["block_names"] = np.array([b.name for b in blocks])
    np.savez(CachePaths(out).index, **idx)
    return idx


def load_index(cache: str | Path) -> dict:
    with np.load(CachePaths(Path(cache)).index) as z:
        return {k: z[k] for k in z.files}


def episode_keys(idx: dict) -> list[tuple[str, int]]:
    names = idx["block_names"]
    pairs = np.unique(np.stack([idx["block"].astype(np.int64), idx["episode"].astype(np.int64)], 1), axis=0)
    return [(str(names[b]), int(e)) for b, e in pairs]


def episode_mask(idx: dict, keys: list[tuple[str, int]]) -> np.ndarray:
    names = list(idx["block_names"])
    want = {(names.index(b), e) for b, e in keys}
    return np.array([(int(b), int(e)) in want for b, e in zip(idx["block"], idx["episode"])])


def normalization(idx: dict, train_keys: list[tuple[str, int]]) -> dict:
    """Per-joint z-score statistics from TRAIN episodes only (validation never enters)."""
    m = episode_mask(idx, train_keys)
    out = {}
    for k in ("state", "action"):
        x = idx[k][m].astype(np.float64)
        out[f"{k}_mean"] = x.mean(0).astype(np.float32)
        out[f"{k}_std"] = np.maximum(x.std(0), 1e-2).astype(np.float32)
    out["action_min"], out["action_max"] = idx["action"][m].min(0).astype(np.float32), idx["action"][m].max(0).astype(np.float32)
    return out


def iter_block_frames(root: Path, task: str, mode: str, cam: str, idx: dict):
    """Decode every video frame of accepted episodes in index order; yields (row, uint8 HxWx3)."""
    import av

    blocks = _blocks(Path(root), task, mode)
    row = 0
    for bi, block in enumerate(blocks):
        sel = idx["block"] == bi
        if not sel.any():
            continue
        eps_here = list(dict.fromkeys(idx["episode"][sel].tolist()))
        meta = {e["episode_index"]: e for e in _episodes_meta(block)}
        key = f"observation.images.{cam}"
        segs = {ep: (meta[ep][f"videos/{key}/from_timestamp"], meta[ep][f"videos/{key}/to_timestamp"], meta[ep]["length"]) for ep in eps_here}
        start = {}
        r = row
        for ep in eps_here:
            start[ep] = r
            r += segs[ep][2]
        got = {ep: 0 for ep in eps_here}
        path = sorted(glob.glob(str(block / "videos" / key / "*" / "*.mp4")))[0]
        with av.open(path) as c:
            s = c.streams.video[0]
            s.thread_type = "AUTO"
            for f in c.decode(s):
                ts = float(f.pts * s.time_base)
                for ep, (a, b, n) in segs.items():
                    if a - 1e-5 <= ts < b - 1e-5 and got[ep] < n:
                        yield start[ep] + got[ep], f.to_ndarray(format="rgb24")
                        got[ep] += 1
                        break
        if any(got[ep] != segs[ep][2] for ep in eps_here):
            raise RuntimeError(f"{block.name}/{cam}: decoded {got} != lengths")
        row = r


def write_manifest(cache, root, task, mode, report, extra=None):
    cache = Path(cache)
    m = json.loads(CachePaths(cache).manifest.read_text()) if CachePaths(cache).manifest.exists() else {}
    m.update(task=task, mode=mode, data_root=str(root), source=_source_identity(_blocks(Path(root), task, mode)),
             validation_summary=report["summary"], rejected=[e for e in report["episodes"] if not e["accepted"]], **(extra or {}))
    CachePaths(cache).manifest.write_text(json.dumps(m, indent=2))
    return m


def iter_episode_depth(root: Path, task: str, mode: str, idx: dict):
    """Yield (row_start, depth float32 [n,240,320]) per accepted episode, in index order (lossless float32 read)."""
    import pyarrow.dataset as pads

    key = DEPTH_KEYS[mode]
    blocks = _blocks(Path(root), task, mode)
    row = 0
    for bi, block in enumerate(blocks):
        sel = idx["block"] == bi
        if not sel.any():
            continue
        dset = pads.dataset(str(block / "data"), format="parquet")
        for ep in dict.fromkeys(idx["episode"][sel].tolist()):
            t = dset.to_table(columns=["frame_index", key], filter=pads.field("episode_index") == ep)
            order = np.argsort(_col(t, "frame_index"))
            a = _plain(t[key])
            depth = np.asarray(a.flatten().flatten().to_numpy(zero_copy_only=False), np.float32).reshape(len(a), 240, 320)[order]
            n = int(((idx["block"] == bi) & (idx["episode"] == ep)).sum())
            if len(depth) != n:
                raise RuntimeError(f"{block.name} ep{ep}: depth rows {len(depth)} != index rows {n}")
            if not np.isfinite(depth).all():
                raise RuntimeError(f"{block.name} ep{ep}: non-finite depth")
            yield row, depth
            row += n


def build_depth_cache(root, task, mode, cache) -> dict:
    """Raw DM-Tac depth for every indexed LED-off frame -> float32 memmap [N, 240, 320] (lossless, index-aligned).

    Used by the online tactile methods (LoRA / raw-depth CNN), which must encode depth inside the training graph."""
    if mode != "vision_depth":
        raise ValueError("raw depth is only used for LED-off (vision_depth) data")
    cache = Path(cache)
    idx = load_index(cache)
    n = len(idx["frame"])
    path = CachePaths(cache).depth
    done = path.with_suffix(".done")
    if done.exists():
        return json.loads(done.read_text())
    out = np.lib.format.open_memmap(path, "w+", np.float32, (n, 240, 320))
    filled = np.zeros(n, bool)
    t0 = time.perf_counter()
    for start, depth in iter_episode_depth(root, task, mode, idx):
        out[start:start + len(depth)] = depth
        filled[start:start + len(depth)] = True
    out.flush()
    if not filled.all():
        raise RuntimeError(f"depth cache: {int((~filled).sum())} rows missing")
    stats = dict(frames=n, dtype="float32", shape=[n, 240, 320], seconds=time.perf_counter() - t0, source=str(root),
                 depth_key=DEPTH_KEYS[mode])
    done.write_text(json.dumps(stats))
    print(f"[CACHE] depth: {n} frames in {stats['seconds']:.0f}s -> {path}", flush=True)
    return stats


def load_episode(root, task, mode, idx: dict, key: tuple[str, int], with_depth: bool) -> dict:
    """Raw recorded inputs of one accepted episode (decoded RGB, state, action, optional depth) for replay checks."""
    m = episode_mask(idx, [key])
    sub = {k: (v[m] if k != "block_names" else v) for k, v in idx.items()}
    out = {k: sub[k] for k in ("state", "action", "frame")}
    for cam in CAMERAS:
        frames = dict(iter_block_frames(Path(root), task, mode, cam, sub))
        out[cam] = np.stack([frames[i] for i in range(len(frames))])
    if with_depth:
        out["depth"] = np.concatenate([d for _, d in iter_episode_depth(Path(root), task, mode, sub)])
    return out
