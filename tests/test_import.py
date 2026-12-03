import pytest


def test_package_imports_without_lerobot_or_hardware():
    """Importing every module (fresh interpreter) must not import lerobot, serial or any vendor sensor SDK."""
    import subprocess
    import sys

    mods = ["seeingtouch", "seeingtouch.cli", "seeingtouch.policy.resnet_fm", "seeingtouch.policy.flow_matching",
            "seeingtouch.wam.latent_wam", "seeingtouch.wam.tactile_vae", "seeingtouch.dataset.blocks", "seeingtouch.dataset.cache",
            "seeingtouch.training.train_policy", "seeingtouch.inference.runtime", "seeingtouch.inference.lerobot_adapter",
            "seeingtouch.led", "seeingtouch.led.serial_display", "seeingtouch.sensors.gelsight_mini", "seeingtouch.sensors.flexitac"]
    code = ("import importlib,sys\n" + "".join(f"importlib.import_module({m!r})\n" for m in mods) +
            "bad=[k for k in sys.modules if k.split('.')[0] in ('lerobot','serial','dmrobotics','gsrobotics','pyrealsense2','evdev')]\n"
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    import seeingtouch

    assert seeingtouch.__version__ and set(seeingtouch.SUPPORTED_METHODS) == {"vision_only", "vision_led", "vision_led_wam", "vision_only_wam"}


def test_no_research_fork_imports():
    """The release must not import the research fork (lerobot.seeing_touch / modified rollout modules)."""
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src/seeingtouch"
    for p in src.rglob("*.py"):
        text = p.read_text()
        assert "lerobot.seeing_touch" not in text and "lerobot.rollout" not in text and "lerobot.scripts" not in text, p


def test_tactile_baselines_are_excluded_with_clear_error():
    from seeingtouch.policy.resnet_fm import ResNetFMConfig

    with pytest.raises(ImportError, match="not included"):
        ResNetFMConfig(method="vision_t3_lora").fm_config()
