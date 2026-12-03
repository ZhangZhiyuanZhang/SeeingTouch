"""Stage the SeeingTouch demonstrations for a Hugging Face dataset upload WITHOUT converting them (lossless).

Every block is already a LeRobotDataset v3.0 (verified with the pinned upstream LeRobot); blocks are staged as-is:
  <out>/seeing_touch_<task>_abab_100/<task>/<mode>/block_NNN/   data/, meta/, videos/   (unchanged files)
                                                               seeing_touch.json       (sanitized copy, see below)
  <out>/seeing_touch_<task>_abab_100/protocol/                 collection protocol (block order, per-block plans)
  <out>/release/episodes.csv, dataset_index.json, splits/      episode table (task, mode, LED on/off, block, episode,
                                                               frames, split), paper index hashes, 45/5 splits
mode `vision_led` = LED display ON; mode `vision_depth` = LED display OFF (DM-Tac still recorded).

Sanitization: the only absolute workstation paths are `seeing_touch.json -> experiment.plan` and the per-block protocol
files' `plan`; both are replaced by the dataset-relative protocol path. Every staged text file is scanned and the script fails if any absolute path remains.
Large files are hard-linked by default (no extra disk space, nothing converted); sidecars are always written as NEW
files, so originals are never modified. Use --copy for an independent copy.

    python scripts/prepare_dataset_release.py --data-root /path/to/data --protocol-root /path/to/outputs --out staging/ [--tasks peg] [--copy]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path

TASKS = ("peg", "adapter", "clip", "gear", "plug", "usb")
ABS = re.compile(r"(/home/|/Users/|[A-Za-z]:\\\\)")
REPO = Path(__file__).resolve().parents[1]


def place(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    (shutil.copy2 if copy else os.link)(src, dst)


def stage_block(block: Path, dst: Path, task: str, copy: bool):
    for f in sorted(block.rglob("*")):
        if f.is_file() and f.name != "seeing_touch.json":
            place(f, dst / f.relative_to(block), copy)
    side = json.loads((block / "seeing_touch.json").read_text())
    plan = side.get("experiment", {}).get("plan")
    if plan:
        side["experiment"]["plan"] = f"seeing_touch_{task}_abab_100/protocol/{Path(plan).name}"
    (dst / "seeing_touch.json").write_text(json.dumps(side, indent=2) + "\n")  # new file, never a link


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True, help="folder holding seeing_touch_<task>_abab_100/")
    p.add_argument("--protocol-root", required=True, help="folder holding seeing_touch_<task>_abab_100/protocol/*.json")
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    p.add_argument("--copy", action="store_true", help="copy instead of hard-linking large files")
    a = p.parse_args()
    data, out = Path(a.data_root), Path(a.out)
    rows, index = [], json.loads((REPO / "configs/dataset_index.json").read_text())
    for task in a.tasks:
        top = f"seeing_touch_{task}_abab_100"
        for mode in ("vision_led", "vision_depth"):
            split = json.loads((REPO / f"configs/splits/{task}_{mode}.json").read_text())
            val = {tuple(k) for k in split["val"]}
            for block in sorted((data / top / task / mode).glob("block_[0-9][0-9][0-9]")):
                stage_block(block, out / top / task / mode / block.name, task, a.copy)
                info = json.loads((block / "meta/info.json").read_text())
                import pyarrow.parquet as pq

                for epf in sorted((block / "meta/episodes").rglob("*.parquet")):
                    t = pq.read_table(epf, columns=["episode_index", "length"]).to_pydict()
                    for e, n in zip(t["episode_index"], t["length"]):
                        rows.append(dict(task=task, mode=mode, led_display="on" if mode == "vision_led" else "off", block=block.name,
                                         episode=e, frames=n, fps=info["fps"], split="val" if (block.name, e) in val else "train"))
        for f in sorted((Path(a.protocol_root) / top / "protocol").glob("*.json")):
            dst = out / top / "protocol" / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            proto = json.loads(f.read_text())
            if isinstance(proto.get("plan"), str):  # per-block plans point at the top-level plan by absolute path
                proto["plan"] = f"{top}/protocol/{Path(proto['plan']).name}"
            dst.write_text(json.dumps(proto, indent=2) + "\n")
    rel = out / "release"
    rel.mkdir(parents=True, exist_ok=True)
    with open(rel / "episodes.csv", "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copyfile(REPO / "configs/dataset_index.json", rel / "dataset_index.json")
    shutil.copytree(REPO / "configs/splits", rel / "splits", dirs_exist_ok=True)
    bad = [str(f) for f in out.rglob("*") if f.is_file() and f.suffix in (".json", ".csv", ".md") and ABS.search(f.read_text())]
    if bad:
        raise SystemExit(f"absolute paths remain in staged files: {bad[:5]}")
    print(json.dumps(dict(episodes=len(rows), tasks=a.tasks, out=str(out), mode="copy" if a.copy else "hardlink",
                          frames=sum(r["frames"] for r in rows)), indent=1))


if __name__ == "__main__":
    main()
