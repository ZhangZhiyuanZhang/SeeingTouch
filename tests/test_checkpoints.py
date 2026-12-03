import re
from pathlib import Path

import numpy as np
import pytest
import torch

from .conftest import ROOT, env_dir

PAIRS = [(t, m) for t in ("peg", "adapter", "clip", "gear", "plug", "usb") for m in ("vision_led", "vision_led_wam")]
TEACHERS = ("peg", "clip", "plug", "usb")


@pytest.mark.checkpoint
@pytest.mark.parametrize("ext", [".pt", ".safetensors"])
@pytest.mark.parametrize("task,method", PAIRS)
def test_released_checkpoint_reproduces_golden_actions(task, method, ext):
    """Released policy + seeded inputs -> the action chunk recorded at release time (CPU, 1e-3 deg tolerance)."""
    ck_dir = env_dir("SEEINGTOUCH_CHECKPOINTS")
    if ck_dir is None or not (ck_dir / task / f"{method}{ext}").exists():
        pytest.skip("set SEEINGTOUCH_CHECKPOINTS to the released checkpoint folder")
    from seeingtouch.inference.runtime import ResNetFMRuntime

    rt = ResNetFMRuntime(ck_dir / task / f"{method}{ext}", "cpu")
    rng = np.random.default_rng(1234)
    f, w = (rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for _ in range(2))
    chunk = rt.denormalize(rt.predict_action_chunk(rt.make_batch(f, w, rt.stats["state_mean"].numpy())))[0]
    gold = np.load(ROOT / "tests/golden/policy_chunks.npz")[f"{task}__{method}"]
    assert np.abs(chunk - gold).max() < 1e-3
    meta = str({k: v for k, v in rt.ck.items() if k not in ("model", "stats")})
    assert not re.search(r"/home/|/Users/", meta), "absolute path in released checkpoint"
    assert rt.ck["release"]["deploy_only"] and rt.model.wam is None


@pytest.mark.checkpoint
@pytest.mark.parametrize("task", TEACHERS)
def test_teacher_safetensors_equals_pt(task):
    """The safetensors copy of each DM-Tac VAE teacher loads to the same weights and the same latent as the .pt file."""
    ck_dir = env_dir("SEEINGTOUCH_CHECKPOINTS")
    pt, st = (ck_dir / "teachers" / f"dmtac_vae_{task}{e}" if ck_dir else None for e in (".pt", ".safetensors"))
    if ck_dir is None or not (pt.exists() and st.exists()):
        pytest.skip("set SEEINGTOUCH_CHECKPOINTS to the released checkpoint folder")
    from seeingtouch.wam.tactile_vae import load_vae

    (a, cka), (b, ckb) = load_vae(pt), load_vae(st)
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k]), k
    x = torch.rand(2, 1, 240, 320, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert torch.equal(a.teacher_vector(x), b.teacher_vector(x))
    assert torch.equal(cka["teacher"]["mean"], ckb["teacher"]["mean"]) and cka["step"] == ckb["step"]
