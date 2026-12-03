import json
from pathlib import Path

import numpy as np
import pytest

from seeingtouch.dataset import blocks as D
from seeingtouch.dataset.cache import PolicyDataset, default_split, resize_rgb, sha256_file, stats_for

from .conftest import ROOT, env_dir


def test_policy_dataset_temporal_contract(tiny_cache):
    idx = D.load_index(tiny_cache)
    s = D.split_episodes(D.episode_keys(idx), 1, 0)
    assert len(s["val"]) == 2 and len(s["train"]) == 4  # one validation episode per block
    stats = stats_for(idx, s["train"])
    ds = PolicyDataset(tiny_cache, s["train"], stats, horizon=50, wam_horizon=15)
    it = ds[0]
    assert it["images"].shape == (2, 224, 224, 3) and it["action"].shape == (50, 7)
    last = ds[len(ds) - 1]  # final frame of an episode: actions padded with the last action, no WAM target
    assert bool(last["action_is_pad"][1:].all()) and not bool(last["future_valid"])
    assert bool(it["future_valid"]) and int(it["future_row"]) == int(it["row"]) + 15


def test_resize_matches_pil_bilinear():
    from PIL import Image

    img = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    ref = np.asarray(Image.fromarray(img).resize((224, 224), Image.Resampling.BILINEAR))
    assert np.array_equal(resize_rgb(img), ref)
    with pytest.raises(ValueError):
        resize_rgb(img.astype(np.float32))


def test_shipped_splits_follow_the_documented_rule():
    """configs/splits: 45 train / 5 validation episodes, one validation episode per block, both LED modes, six tasks."""
    files = sorted((ROOT / "configs/splits").glob("*.json"))
    assert len(files) == 12
    for f in files:
        s = json.loads(f.read_text())
        assert len(s["train"]) == 45 and len(s["val"]) == 5 and s["rule"].endswith("numpy seed 0")
        assert sorted({b for b, _ in s["val"]}) == sorted({b for b, _ in s["train"]})
        keys = [tuple(k) for k in s["train"] + s["val"]]
        assert D.split_episodes(keys, 1, 0)["val"] == [tuple(v) for v in s["val"]]  # re-derivable from the episode list


@pytest.mark.data
@pytest.mark.parametrize("task,mode", [(t, m) for t in ("peg", "adapter", "clip", "gear", "plug", "usb") for m in ("vision_led", "vision_depth")])
def test_reproduce_paper_index_and_split(task, mode, tmp_path):
    """With the released dataset: the validated index and seed-0 split equal the ones the paper's checkpoints used."""
    data = env_dir("SEEINGTOUCH_DATA")
    if data is None:
        pytest.skip("set SEEINGTOUCH_DATA to the dataset root")
    root = data / f"seeing_touch_{task}_abab_100"
    if not root.is_dir():
        pytest.skip(f"{root.name} not downloaded")
    rep = D.validate(root, task, mode, expected_blocks=5, expected_episodes_per_block=10)
    assert rep["ok"]
    D.build_index(root, task, mode, tmp_path, rep)
    ref = json.loads((ROOT / "configs/dataset_index.json").read_text())[f"{task}/{mode}"]
    idx = D.load_index(tmp_path)
    assert len(idx["frame"]) == ref["frames"]
    split = json.loads((ROOT / f"configs/splits/{task}_{mode}.json").read_text())
    s = default_split(idx, 0)
    assert s["train"] == split["train"] and s["val"] == split["val"]
