import math

import torch

from seeingtouch.checkpoint_io import load_checkpoint_file, save_safetensors


def test_safetensors_round_trip_preserves_structure(tmp_path):
    ck = dict(format="x", config=dict(a=1, b=0.5, c=None, d="s", e=[1, 2], f=(3, 4), g=dict(h=True)),
              model={"w": torch.randn(3, 4), "i": torch.arange(5)}, history=[dict(loss=float("nan"))], step=7)
    p = tmp_path / "ck.safetensors"
    save_safetensors(ck, p)
    out = load_checkpoint_file(p)
    assert out["config"] == ck["config"] and isinstance(out["config"]["f"], tuple)
    assert torch.equal(out["model"]["w"], ck["model"]["w"]) and out["model"]["i"].dtype == torch.int64
    assert math.isnan(out["history"][0]["loss"]) and out["step"] == 7
