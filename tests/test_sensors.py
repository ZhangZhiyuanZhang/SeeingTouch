import numpy as np

from seeingtouch.led import render_led
from seeingtouch.sensors import flexitac as F
from seeingtouch.sensors import gelsight_mini as G


def test_frozen_adapters_load_with_paper_hashes():
    assert G.load_config()["frozen_hash"] == "381652de046c1977"
    assert F.load_config()["frozen_hash"] == "b1f258dac57eb62c"


def test_gelsight_adapter_contract():
    a = G.GSToDMTacAdapter(G.load_config())
    rng = np.random.default_rng(0)
    for _ in range(int(a.cfg["baseline"]["frames"])):
        done = a.add_baseline_frame(rng.normal(0, 1e-3, (240, 320)).astype(np.float32))
    assert done and a.baseline_ready
    none = a(a.baseline.copy())
    assert none.shape == (240, 320) and none.dtype == np.float32 and none.max() == 0  # no contact -> zero map
    press = a.baseline.copy()
    yy, xx = np.mgrid[:240, :320]
    press += 8.0 * np.exp(-((yy - 120) ** 2 + (xx - 160) ** 2) / (2 * 25 ** 2)) * a.cfg["polarity"]["sign"]
    d = a(press)
    assert np.isfinite(d).all() and d.min() >= 0 and d.max() <= 3.5 and d.max() > 0
    assert render_led(d).shape == (9, 13, 3)


def test_flexitac_adapter_contract():
    cfg = F.load_config()
    a = F.FlexiTacToDMTacAdapter(cfg, baseline=np.zeros((12, 32), np.float32))
    assert a(np.zeros((12, 32), np.uint8)).max() == 0  # raw 8-bit ADC counts
    raw = np.zeros((12, 32), np.uint8)
    raw[4:8, 10:16] = 200
    d = a(raw)
    assert d.shape == (240, 320) and np.isfinite(d).all() and d.min() >= 0 and d.max() <= 3.5
