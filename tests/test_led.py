import numpy as np
import pytest

from seeingtouch.led import PAPER_MAPPING, led_preview, packet, render_led
from seeingtouch.led.serial_display import LEDDisplay


def test_paper_mapping_matches_recorded_producer_configuration():
    # every dataset block's seeing_touch.json records exactly this mapping
    assert PAPER_MAPPING.to_dict() == dict(depth_min=0.0, depth_max=0.8, colormap="rainbow", black_threshold=0.0,
                                           black_zero=False, flip_x=False, flip_y=False, invert=False)


def test_no_contact_is_dark_and_saturated_contact_is_red():
    assert render_led(np.zeros((240, 320), np.float32)).max() == 0
    full = render_led(np.full((240, 320), 0.8, np.float32))
    assert full.shape == (9, 13, 3) and full.dtype == np.uint8
    assert (full == np.array([255, 0, 0], np.uint8)).all()  # hue 0, full brightness


def test_fixed_range_and_brightness_rule():
    # z = 0.1 -> hue (1-0.1)*120 = 108 (OpenCV half-degrees), brightness min(1, 5*0.1) = 0.5 -> V = 128
    import cv2

    rgb = render_led(np.full((240, 320), 0.08, np.float32))
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb[:1, :1]), cv2.COLOR_RGB2HSV)[0, 0]
    assert abs(int(hsv[0]) - 108) <= 1 and abs(int(hsv[2]) - 128) <= 1
    # area averaging to the 13x9 grid: a contact patch lights only the cells it covers
    d = np.zeros((240, 320), np.float32)
    d[:27, :25] = 0.8  # exactly one 24.6x26.7 cell region (top-left)
    out = render_led(d)
    assert out[0, 0].max() > 0 and out[4:, 4:].max() == 0


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        render_led(np.zeros((9, 13), np.float32))


def test_serial_frame_and_mock_display():
    rgb = render_led(np.full((240, 320), 0.4, np.float32))
    p = packet(rgb)
    assert p[:2] == b"ST" and len(p) == 2 + 351 + 1
    chk = 0
    for b in p[2:-1]:
        chk ^= b
    assert p[-1] == chk

    class FakeSerial:
        def __init__(self):
            self.frames = []

        def write(self, b):
            self.frames.append(b)
            return len(b)

        def read(self, n):
            return b"A"

    s = FakeSerial()
    disp = LEDDisplay(s)
    disp.show(rgb)
    disp.off()
    assert s.frames[0] == p and s.frames[1] == packet(np.zeros((9, 13, 3), np.uint8))
    assert led_preview(rgb, 4).shape == (36, 52, 3)
