"""Convert released SeeingTouch checkpoints (.pt) to safetensors and verify that they load to the identical dict.

    python scripts/convert_to_safetensors.py checkpoints/            # writes <name>.safetensors next to every <name>.pt

Every tensor goes into the safetensors body; the remaining structure (config, split, metadata, history) is stored as
JSON in the header (see seeingtouch.checkpoint_io). The conversion fails if the reloaded dict differs in any key, type,
dtype, shape or value.
"""
import math
import sys
from pathlib import Path

import torch

from seeingtouch.checkpoint_io import load_checkpoint_file, save_safetensors


def same(a, b):
    if torch.is_tensor(a):
        return torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return type(a) is type(b) and a == b


def main(root):
    files = sorted(Path(root).rglob("*.pt"))
    if not files:
        raise SystemExit(f"no .pt files under {root}")
    for pt in files:
        ck = torch.load(pt, map_location="cpu", weights_only=False)  # trusted: the released checkpoints
        out = pt.with_suffix(".safetensors")
        save_safetensors(ck, out)
        if not same(ck, load_checkpoint_file(out)):
            out.unlink()
            raise SystemExit(f"round trip differs: {pt}")
        print(f"{pt} -> {out.name} (identical)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "checkpoints")
