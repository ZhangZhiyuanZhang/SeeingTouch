import pytest
import torch

from seeingtouch.dataset.blocks import episode_keys, load_index, split_episodes
from seeingtouch.dataset.cache import stats_for
from seeingtouch.policy.resnet_fm import ResNetFMConfig, ResNetFMPolicy
from seeingtouch.training.train_policy import dataset, load_checkpoint, save_checkpoint


def _batch(cache, cfg, n=4):
    idx = load_index(cache)
    s = split_episodes(episode_keys(idx), 1, 0)
    stats = stats_for(idx, s["train"])
    ds = dataset(cache, s["train"], stats, cfg)
    items = [ds[i * 17 % len(ds)] for i in range(n)]
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}, stats, s


@pytest.mark.parametrize("method", ["vision_only", "vision_led"])
def test_forward_backward_and_sampling(method, tiny_cache):
    torch.manual_seed(0)
    cfg = ResNetFMConfig(method=method)
    model = ResNetFMPolicy(cfg, pretrained_visual=False)
    batch, _, _ = _batch(tiny_cache, cfg)
    loss, info = model.loss(batch)
    loss.backward()
    assert torch.isfinite(loss) and any(p.grad is not None for p in model.visual.parameters())
    chunk = model.sample({"images": batch["images"], "state": batch["state"]})
    assert chunk.shape == (4, 50, 7) and torch.isfinite(chunk).all()


def test_wam_losses_and_gradient_paths(tiny_cache, tiny_teacher):
    """L = L_FM + 0.1 L_pred + 0.05 L_align + 0.05 L_tac; WAM gradients reach the encoder, not the action transformer."""
    torch.manual_seed(0)
    cfg = ResNetFMConfig(method="vision_led_wam", vae_teacher=str(tiny_teacher))
    assert (cfg.wam["lambda_future"], cfg.wam["lambda_contrast"], cfg.wam["lambda_tactile"]) == (0.1, 0.05, 0.05)
    model = ResNetFMPolicy(cfg, pretrained_visual=False)
    batch, _, _ = _batch(tiny_cache, cfg, n=6)
    assert batch["future_valid"].any()
    total, info = model.loss(batch)
    assert {"future_front", "future_wrist", "contrast", "tactile", "total"} <= set(info)
    # auxiliary-only gradient: zero the FM loss contribution by differentiating the WAM terms alone
    w = cfg.wam
    aux = total - model.fm.loss(dict(model.fm_inputs(batch, model.visual(batch["images"])), action=batch["action"],
                                     action_is_pad=batch["action_is_pad"]))[0]
    aux.backward()
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in model.fm.transformer.parameters())
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.wam.parameters())
    assert all(not p.requires_grad for p in model.teacher.parameters()) and all(not p.requires_grad for p in model.target_visual.parameters())
    assert w["temperature"] == 0.07 and w["ema"] == 0.995 and w["horizon"] == 15


def test_deployment_graph_has_no_wam(tiny_cache, tiny_teacher, tmp_path):
    """A WAM-trained checkpoint deploys exactly the SeeingTouch network (no world model, teacher or EMA target)."""
    from seeingtouch.inference.runtime import ResNetFMRuntime

    torch.manual_seed(0)
    cfg = ResNetFMConfig(method="vision_led_wam", vae_teacher=str(tiny_teacher))
    model = ResNetFMPolicy(cfg, pretrained_visual=False)
    _, stats, split = _batch(tiny_cache, cfg)
    path = tmp_path / "best.pt"
    save_checkpoint(path, model, cfg, stats, split, {"task": "test"}, 0, deploy_only=True)
    m2, _, _ = load_checkpoint(path, "cpu", with_wam=False)
    assert m2.wam is None and m2.teacher is None and m2.target_visual is None
    rt = ResNetFMRuntime(path, "cpu")
    import numpy as np

    f = np.zeros((480, 640, 3), np.uint8)
    b = rt.make_batch(f, f, stats["state_mean"])
    assert "depth" not in b and rt.predict_action_chunk(b).shape == (1, 50, 7)
    with pytest.raises(ValueError, match="leakage"):
        rt.encode(dict(b, depth=torch.zeros(1)))


def test_evaluate_resolves_cache_from_root_task_and_mode(tmp_path, monkeypatch):
    """Released checkpoints record the research cache name; evaluation must use <cache_root>/<task>/<mode> and check the index."""
    import json as _json

    import pytest as _pytest

    from seeingtouch.dataset.cache import Paths
    from seeingtouch.training.train_policy import _eval_cache

    monkeypatch.delenv("SEEINGTOUCH_CACHE", raising=False)
    ck = {"meta": {"task": "gear", "mode": "vision_led", "cache": "outputs/research/cache/gear/vision_led", "index_sha256": "abc"}}
    p = Paths(tmp_path / "gear" / "vision_led")
    p.root.mkdir(parents=True)
    p.index.write_bytes(b"x")
    p.manifest.write_text(_json.dumps({"index_sha256": "abc"}))
    assert _eval_cache(ck, str(tmp_path)) == p.root
    monkeypatch.setenv("SEEINGTOUCH_CACHE", str(tmp_path))
    assert _eval_cache(ck) == p.root
    p.manifest.write_text(_json.dumps({"index_sha256": "other"}))
    with _pytest.raises(SystemExit):
        _eval_cache(ck)
