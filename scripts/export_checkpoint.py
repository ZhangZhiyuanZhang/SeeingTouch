"""Export a research checkpoint as a sanitized, releasable artefact (same `format`, loads with seeingtouch.*).

Policy (`seeing_touch_resnet_fm_v1`): keeps config, deployable weights (visual + flow-matching core), normalisation
statistics, the exact train/val episode split, step and training history; drops RNG/optimizer/scheduler state and replaces
every absolute path (cache, output, teacher, torchvision weights cache) by a portable identifier.
Teacher (`seeing_touch_dmtac_vae_v1`): keeps config, weights, step, the gated-teacher statistics; drops optimizer, paths.

    python scripts/export_checkpoint.py policy SRC.pt DST.pt --teacher-id dmtac_vae_peg
    python scripts/export_checkpoint.py teacher SRC.pt DST.pt
The input file is only read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

PATH = re.compile(r"(/home/|/Users/|[A-Za-z]:\\\\)")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def scrub(obj):
    """Recursively replace absolute paths by their last two components (portable, non-identifying)."""
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(scrub(v) for v in obj)
    if isinstance(obj, str) and PATH.search(obj):
        return "/".join(Path(obj).parts[-2:])
    return obj


def assert_clean(obj, where="checkpoint"):
    bad = []

    def walk(o, p):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, f"{p}.{k}")
        elif isinstance(o, (list, tuple)):
            for i, v in enumerate(o):
                walk(v, f"{p}[{i}]")
        elif isinstance(o, str) and PATH.search(o):
            bad.append(p)
    walk(obj, where)
    if bad:
        raise RuntimeError(f"absolute paths remain: {bad[:5]}")


def export_policy(src, dst, teacher_id=""):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if ck.get("format") != "seeing_touch_resnet_fm_v1":
        raise ValueError("not a seeing_touch_resnet_fm_v1 checkpoint")
    model = {k: v for k, v in ck["model"].items() if k in ("visual", "fm", "fm_fingerprint")}  # deployable graph only
    cfg = dict(ck["config"])
    if cfg.get("vae_teacher"):
        cfg["vae_teacher"] = teacher_id or Path(cfg["vae_teacher"]).parent.name
    meta = scrub(ck.get("meta", {}))
    out = dict(format=ck["format"], config=cfg, model=model, stats=ck["stats"], split=ck["split"], meta=meta, step=ck["step"],
               optimizer=None, scheduler=None, history=scrub(ck.get("history", [])), visual_provenance=scrub(ck.get("visual_provenance", {})),
               release=dict(source_sha256=sha256(src), exporter="scripts/export_checkpoint.py", deploy_only=True))
    assert_clean({k: v for k, v in out.items() if k not in ("model", "stats")})
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return dict(src_sha256=out["release"]["source_sha256"], dst_sha256=sha256(dst), bytes=Path(dst).stat().st_size)


def export_teacher(src, dst):
    ck = torch.load(src, map_location="cpu", weights_only=False)
    if ck.get("format") != "seeing_touch_dmtac_vae_v1" or "teacher" not in ck:
        raise ValueError("not a gated seeing_touch_dmtac_vae_v1 teacher")
    out = dict(format=ck["format"], config=ck["config"], model=ck["model"], step=ck["step"], meta=scrub(ck.get("meta", {})),
               history=scrub(ck.get("history", [])), optimizer=None, teacher=scrub(ck["teacher"]),
               release=dict(source_sha256=sha256(src), exporter="scripts/export_checkpoint.py"))
    assert_clean({k: v for k, v in out.items() if k not in ("model",)})
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return dict(src_sha256=out["release"]["source_sha256"], dst_sha256=sha256(dst), bytes=Path(dst).stat().st_size)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["policy", "teacher"])
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--teacher-id", default="")
    a = p.parse_args()
    r = export_policy(a.src, a.dst, a.teacher_id) if a.kind == "policy" else export_teacher(a.src, a.dst)
    print(json.dumps(r))


if __name__ == "__main__":
    main()
