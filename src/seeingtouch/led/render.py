"""Canonical contact map -> physical 13x9 RGB LED command (paper Eq. 1, L_t = R(D_t)) and the serial frame format.

`rainbow_black`, `convert` and `packet` are copied verbatim from the research producer's mapping module
(tac_sensors/dmtac/seeing_touch.py), which drove the LED during all demonstrations and evaluations. The paper's mapping
is LEDMapping() (depth range [0, 0.8], rainbow, black threshold 0, no flips), as recorded in every dataset block's
`seeing_touch.json` -> producer_configuration.LED_mapping.

Firmware protocol (QT Py RP2040): frame = b"ST" + 351 RGB bytes (13x9, row-major) + XOR checksum; the device answers b"A".
The firmware source is NOT part of this release (see LICENSE_AUDIT.md).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

W, H = 13, 9
MAPS = {'turbo': cv2.COLORMAP_TURBO, 'jet': cv2.COLORMAP_JET,
        'hot': cv2.COLORMAP_HOT, 'viridis': cv2.COLORMAP_VIRIDIS,
        'plasma': cv2.COLORMAP_PLASMA, 'inferno': cv2.COLORMAP_INFERNO}


@dataclass(frozen=True)
class LEDMapping:
    """The fixed, task- and sensor-independent mapping used throughout the paper (never normalised per frame)."""
    depth_min: float = 0.0
    depth_max: float = 0.8
    colormap: str = "rainbow"
    black_threshold: float = 0.0
    black_zero: bool = False
    flip_x: bool = False
    flip_y: bool = False
    invert: bool = False

    def to_dict(self):
        return asdict(self)


PAPER_MAPPING = LEDMapping()


# ---------------------------------------------------------------- verbatim from tac_sensors/dmtac/seeing_touch.py
def rainbow_black(z, threshold):
    active = np.clip((z - threshold) / max(1e-6, 1.0 - threshold), 0, 1)
    hue = np.uint8(np.round((1.0 - active) * 120))
    hsv = np.zeros((*z.shape, 3), dtype=np.uint8)
    hsv[..., 0] = hue
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(np.round(255 * np.minimum(1, active * 5)))
    hsv[active <= 0] = 0
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def convert(depth, args):
    arr = np.asarray(depth, np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f'Expected 2D depth, got {arr.shape}')
    arr = np.nan_to_num(arr, nan=args.depth_min, posinf=args.depth_max, neginf=args.depth_min)
    small = cv2.resize(arr, (W, H), interpolation=cv2.INTER_AREA)
    z = np.clip((small - args.depth_min) / (args.depth_max - args.depth_min), 0, 1)
    if args.invert:
        z = 1 - z
    if args.colormap == 'rainbow':
        bgr = rainbow_black(z, args.black_threshold)
    else:
        bgr = cv2.applyColorMap(np.uint8(np.round(z * 255)), MAPS[args.colormap])
    if args.black_zero:
        bgr[z <= args.black_threshold] = 0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if args.flip_x:
        rgb = rgb[:, ::-1]
    if args.flip_y:
        rgb = rgb[::-1]
    return np.ascontiguousarray(rgb), small


def packet(rgb):
    payload = rgb.tobytes()
    checksum = 0
    for b in payload:
        checksum ^= b
    return b'ST' + payload + bytes((checksum,))
# ---------------------------------------------------------------- end verbatim


def render_led(contact_map: np.ndarray, mapping: LEDMapping = PAPER_MAPPING) -> np.ndarray:
    """D_t (canonical 240x320 contact map, DM-Tac layout) -> L_t uint8 [9, 13, 3] RGB."""
    d = np.asarray(contact_map, np.float32)
    if d.shape != (240, 320):
        raise ValueError(f"canonical contact map must be 240x320, got {d.shape}")
    rgb, _ = convert(d, mapping)
    return rgb


def led_preview(rgb: np.ndarray, cell: int = 24) -> np.ndarray:
    """Nearest-neighbour enlargement of a 9x13 LED command for visualisation (not a model input)."""
    return np.repeat(np.repeat(np.asarray(rgb, np.uint8), cell, 0), cell, 1)
