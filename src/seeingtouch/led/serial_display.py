"""Optional: send LED commands to the QT Py RP2040 display controller (frame b"ST" + 351 RGB + XOR; ACK b"A").

Same write/ACK logic as the research producer (`send_led`). Requires `pyserial` and your own firmware implementing the
protocol; the firmware source is not part of this release. Pass any object with write()/read() (e.g. a mock) for tests.
"""
from __future__ import annotations

import time

import numpy as np

from .render import H, W, packet


class LEDDisplay:
    def __init__(self, port_or_serial, baud: int = 115200):
        if isinstance(port_or_serial, str):
            import serial  # pyserial

            self.serial = serial.Serial(port_or_serial, baud, timeout=0.5, write_timeout=0.5, exclusive=True)
            time.sleep(0.5)
        else:
            self.serial = port_or_serial

    def show(self, rgb: np.ndarray) -> int:
        rgb = np.ascontiguousarray(np.asarray(rgb, np.uint8))
        if rgb.shape != (H, W, 3):
            raise ValueError(f"LED frame must be {H}x{W}x3 uint8, got {rgb.shape}")
        frame = packet(rgb)
        if self.serial.write(frame) != len(frame) or self.serial.read(1) != b"A":
            raise RuntimeError("LED packet/ACK failure")
        return time.monotonic_ns()

    def off(self) -> int:
        return self.show(np.zeros((H, W, 3), np.uint8))
