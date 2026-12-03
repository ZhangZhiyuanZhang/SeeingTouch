# SeeingTouch release: extracted from tac_sensors/flexitac_led/flexitac_dmtac_adapter.py (research code); edits: verbatim (array-in/array-out; no vendor SDK import)
"""FlexiTac raw 12x32 matrix -> DM-Tac-compatible depth (deterministic, fixed parameters, no device imports).

Output contract = the GelSight adapter's / DM-Tac producer's (tac_sensors/gelsight_led/gs_dmtac_adapter.py):
  float32 [240, 320], C-contiguous, finite, one-sided (>= 0), exactly 0 outside contact (deadband >= 0.035, values
  above are NOT shifted), hard cap 3.5. This exact array drives the LED (`convert`, depth 0..0.8) and is what the four
  tactile checkpoints receive in `observe_depth`. One shared configuration for all six methods; no per-method profile.

Input: raw uint8 counts (12 rows x 32 columns, wire order). Counts are ADC-like readings of a resistive array; they
are NOT depth, force or pressure. The conversion is therefore an APPROXIMATE SENSOR-DOMAIN ADAPTER, never a physical
equivalence, and upsampling 12x32 -> 240x320 adds no spatial information (compatibility only).

Pipeline (`__call__`):
  1. baseline    d = raw - B                      B = per-taxel median of `baseline.frames` unloaded frames (full 12x32)
  2. polarity    d *= sign                        +1: contact increases counts (driver convention; verify on hardware)
  3. dead taxels d[mask] = 0                      optional list of [row, col] (stuck / broken taxels)
  4. noise       d[d < threshold_counts] = 0      deadband in counts (fit from unloaded noise); not shifted
  5. ROI crop    d = d[r0:r1, c0:c1]              spatial.active = the PHYSICAL region of FlexiTac that corresponds to the
                                                  DM-Tac sensing area (DM-Tac length ~ 2/5 of FlexiTac: ~13 of 32 columns).
                                                  Contacts outside the ROI contribute nothing. Changing it changes the hash
                                                  (a frozen config with another ROI is refused) and invalidates calibration.
  6. clip        d = min(d, clip_counts)          optional robust clip (counts)
  7. value       y = gain * d (+ offset where d>0)   or  y = gain * d**gamma  (monotonic, shared)
  8. orientation rot90 -> flip_x -> flip_y on the ROI  (native grid, exact, no resampling)
  9. placement   aspect-preserving fit of the ROI into 240x320 (x place_scale), centred at (center_x, center_y), zero
                 padded; resampled with `interpolation` = nearest | bilinear (cell-centre aligned, cv2.resize)
 10. target      clip [0, 3.5]; y[y < deadband] = 0 (deadband >= 0.035, the DM-Tac SDK threshold)
`native()` (steps 1-4, 6, 7 on the full grid) and `orient()` (5 + 8) remain for calibration/geometry helpers; steps 6-7
are element-wise, so the order of crop and value calibration does not change the result.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROWS, COLS = 12, 32
TARGET_SHAPE = (240, 320)
DMTAC_DEADBAND = 0.035
DMTAC_CAP = 3.5
FINAL_CONFIG = Path(__file__).parent / "configs" / "flexitac_final.json"  # release: the frozen adapter used in the paper
DEFAULT_CONFIG = FINAL_CONFIG
INTERP = {"nearest": cv2.INTER_NEAREST, "bilinear": cv2.INTER_LINEAR}

PARAM_FIELDS = {"baseline": ("frames",), "polarity": ("sign",), "noise": ("threshold_counts", "dead_taxels"),
                "value": ("clip_counts", "mapping", "gain", "offset", "gamma"),
                "spatial": ("active", "rot90", "flip_x", "flip_y", "place_scale", "center_x", "center_y", "interpolation"),
                "target": ("shape", "dtype", "deadband", "clip")}


def config_hash(cfg: dict) -> str:
    """sha256 (16 hex) over the numerical parameters only; documentation/provenance edits do not change it."""
    params = {k: {f: cfg[k].get(f) for f in fields} for k, fields in PARAM_FIELDS.items()}
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


def validate_config(cfg: dict) -> None:
    if cfg["polarity"]["sign"] not in (1, -1):
        raise ValueError("polarity.sign must be +1 or -1")
    if int(cfg["baseline"]["frames"]) < 5:
        raise ValueError("baseline.frames >= 5")
    n = cfg["noise"]
    if not (np.isfinite(n["threshold_counts"]) and 0 <= n["threshold_counts"] < 255):
        raise ValueError("noise.threshold_counts in [0, 255)")
    for rc in n.get("dead_taxels") or []:
        if not (0 <= rc[0] < ROWS and 0 <= rc[1] < COLS):
            raise ValueError(f"dead taxel {rc} outside 12x32")
    v = cfg["value"]
    if v["mapping"] not in ("linear", "power"):
        raise ValueError("value.mapping in linear/power")
    if not (np.isfinite(v["gain"]) and v["gain"] > 0):
        raise ValueError("value.gain must be a fixed positive constant")
    if v.get("clip_counts") is not None and not 0 < float(v["clip_counts"]) <= 255:
        raise ValueError("value.clip_counts in (0, 255] or null")
    if v["mapping"] == "power" and not 0.2 <= float(v.get("gamma", 1.0)) <= 5:
        raise ValueError("value.gamma in [0.2, 5]")
    if v["mapping"] == "linear" and not 0 <= float(v.get("offset", 0.0)) < DMTAC_CAP:
        raise ValueError("value.offset in [0, 3.5)")
    s = cfg["spatial"]
    r0, r1, c0, c1 = s["active"]
    if not (0 <= r0 < r1 <= ROWS and 0 <= c0 < c1 <= COLS):
        raise ValueError("spatial.active = [row0, row1, col0, col1] within 12x32")
    if s["rot90"] not in (0, 1, 2, 3) or not 0.1 <= float(s["place_scale"]) <= 1.0:
        raise ValueError("spatial.rot90 in {0,1,2,3}; place_scale in [0.1, 1] (aspect-preserving fit, never stretched)")
    if not (0 <= float(s["center_x"]) <= 1 and 0 <= float(s["center_y"]) <= 1):
        raise ValueError("spatial.center_x/center_y in [0, 1]")
    if s["interpolation"] not in INTERP:
        raise ValueError(f"spatial.interpolation in {sorted(INTERP)}")
    t = cfg["target"]
    if list(t["shape"]) != list(TARGET_SHAPE) or t["dtype"] != "float32":
        raise ValueError("target must be float32 240x320")
    if t["deadband"] < DMTAC_DEADBAND or t["clip"][0] != 0 or t["clip"][1] > DMTAC_CAP:
        raise ValueError("target must keep the DM-Tac conventions: deadband >= 0.035, clip [0, <= 3.5]")


def load_config(path=DEFAULT_CONFIG, overrides: dict | None = None) -> dict:
    """Load the adapter JSON. A frozen config refuses overrides and verifies its stored hash."""
    cfg = json.loads(Path(path).read_text())
    if cfg.get("frozen"):
        if overrides:
            raise ValueError("frozen FlexiTac adapter: parameter overrides are not allowed")
        if cfg.get("frozen_hash") != config_hash(cfg):
            raise ValueError(f"frozen adapter hash mismatch: file {cfg.get('frozen_hash')} != parameters {config_hash(cfg)} "
                             "(parameters were edited after freezing)")
    for dotted, value in (overrides or {}).items():
        sect, key = dotted.split(".")
        cfg[sect][key] = value
    validate_config(cfg)
    return cfg


class FlexiTacToDMTacAdapter:
    def __init__(self, cfg: dict, baseline: np.ndarray | None = None):
        validate_config(cfg)
        self.cfg = cfg
        self.baseline = None if baseline is None else self._check_baseline(baseline)
        self._precompute()

    @classmethod
    def from_file(cls, path=DEFAULT_CONFIG, overrides: dict | None = None):
        return cls(load_config(path, overrides))

    def _precompute(self):
        s = self.cfg["spatial"]
        r0, r1, c0, c1 = s["active"]
        h, w = r1 - r0, c1 - c0
        if s["rot90"] % 2:
            h, w = w, h
        H, W = TARGET_SHAPE
        fit = min(H / h, W / w) * float(s["place_scale"])      # same scale on both axes: native aspect ratio kept
        self.placed_hw = (max(1, int(round(h * fit))), max(1, int(round(w * fit))))
        ph, pw = self.placed_hw
        y0 = int(round(float(s["center_y"]) * H - ph / 2))
        x0 = int(round(float(s["center_x"]) * W - pw / 2))
        self.placed_origin = (y0, x0)
        self.pixels_per_taxel = fit
        dead = np.zeros((ROWS, COLS), bool)
        for r, c in self.cfg["noise"].get("dead_taxels") or []:
            dead[r, c] = True
        self.dead = dead

    @staticmethod
    def _check_baseline(b) -> np.ndarray:
        b = np.asarray(b, np.float32)
        if b.shape != (ROWS, COLS) or not np.isfinite(b).all():
            raise ValueError(f"baseline must be finite (12, 32), got {b.shape}")
        return b

    @staticmethod
    def check_raw(raw) -> np.ndarray:
        r = np.asarray(raw)
        if r.shape != (ROWS, COLS) or r.dtype != np.uint8:
            raise ValueError(f"FlexiTac raw frame must be uint8 (12, 32), got {r.dtype} {r.shape}")
        return r

    # ------------------------------------------------------------------ baseline (explicit; captured while unloaded)
    @staticmethod
    def baseline_from(frames) -> np.ndarray:
        x = np.stack([FlexiTacToDMTacAdapter.check_raw(f) for f in frames]).astype(np.float32)
        return np.median(x, axis=0).astype(np.float32)

    def set_baseline(self, frames):
        self.baseline = self.baseline_from(frames)

    # ------------------------------------------------------------------ transform
    def corrected(self, raw) -> np.ndarray:
        """Steps 1-4 on the full 12x32 grid: baseline-corrected contact in COUNTS (>= 0, below-threshold zeroed)."""
        if self.baseline is None:
            raise RuntimeError("FlexiTac baseline not captured (unloaded frames required first)")
        d = (self.check_raw(raw).astype(np.float32) - self.baseline) * np.float32(self.cfg["polarity"]["sign"])
        d[self.dead] = 0.0
        d[d < np.float32(self.cfg["noise"]["threshold_counts"])] = 0.0   # also removes all negative values
        return d

    def crop(self, grid: np.ndarray) -> np.ndarray:
        """Step 5: the ROI (spatial.active) of a full-grid array."""
        r0, r1, c0, c1 = self.cfg["spatial"]["active"]
        return grid[r0:r1, c0:c1]

    def value(self, d: np.ndarray) -> np.ndarray:
        """Steps 6-7: fixed, shared, monotonic value calibration (counts -> DM-Tac units)."""
        v = self.cfg["value"]
        if v.get("clip_counts") is not None:
            d = np.minimum(d, np.float32(v["clip_counts"]))
        if v["mapping"] == "linear":
            y = d * np.float32(v["gain"]) + np.where(d > 0, np.float32(v.get("offset", 0.0)), np.float32(0))
        else:
            y = np.float32(v["gain"]) * np.power(d, np.float32(v["gamma"]))
        return y.astype(np.float32)

    def native(self, raw) -> np.ndarray:
        """Steps 1-4, 6-7 on the full 12x32 grid (wire orientation, no ROI): DM-Tac-unit response, >= 0."""
        return self.value(self.corrected(raw))

    def orient(self, grid: np.ndarray) -> np.ndarray:
        """Steps 5 + 8: ROI crop of a full-grid array, then rot90 / flips."""
        return self.rotflip(self.crop(grid))

    def rotflip(self, g: np.ndarray) -> np.ndarray:
        s = self.cfg["spatial"]
        if s["rot90"]:
            g = np.rot90(g, int(s["rot90"]))
        if s["flip_x"]:
            g = g[:, ::-1]
        if s["flip_y"]:
            g = g[::-1]
        return np.ascontiguousarray(g)

    def place(self, g: np.ndarray, interpolation: str | None = None) -> np.ndarray:
        ph, pw = self.placed_hw
        interp = INTERP[interpolation or self.cfg["spatial"]["interpolation"]]
        up = cv2.resize(g.astype(np.float32), (pw, ph), interpolation=interp)
        canvas = np.zeros(TARGET_SHAPE, np.float32)          # zero = DM-Tac "no contact"
        y0, x0 = self.placed_origin
        H, W = TARGET_SHAPE
        sy, sx, dy, dx = max(0, -y0), max(0, -x0), max(0, y0), max(0, x0)
        hh, ww = min(ph - sy, H - dy), min(pw - sx, W - dx)
        if hh > 0 and ww > 0:
            canvas[dy:dy + hh, dx:dx + ww] = up[sy:sy + hh, sx:sx + ww]
        return canvas

    def finish(self, y: np.ndarray) -> np.ndarray:
        t = self.cfg["target"]
        y = np.clip(y, t["clip"][0], t["clip"][1])
        y[y < np.float32(t["deadband"])] = 0.0
        return np.ascontiguousarray(y, dtype=np.float32)

    def __call__(self, raw, interpolation: str | None = None) -> np.ndarray:
        """FlexiTac raw uint8 (12, 32) -> baseline/threshold -> ROI crop -> value -> orient -> place -> float32 (240, 320)."""
        return self.finish(self.place(self.rotflip(self.value(self.crop(self.corrected(raw)))), interpolation))

    # ------------------------------------------------------------------ geometry helpers (calibration / tests)
    def taxel_to_canvas(self, row: float, col: float) -> tuple[float, float]:
        """Canvas (y, x) pixel centre of native taxel (row, col) (wire orientation), after orientation + placement."""
        s = self.cfg["spatial"]
        r0, r1, c0, c1 = s["active"]
        h, w = r1 - r0, c1 - c0
        r, c = row - r0, col - c0
        for _ in range(int(s["rot90"])):          # np.rot90 (counter-clockwise): (r, c) in h x w -> (w-1-c, r) in w x h
            r, c, h, w = w - 1 - c, r, w, h
        if s["flip_x"]:
            c = w - 1 - c
        if s["flip_y"]:
            r = h - 1 - r
        ph, pw = self.placed_hw
        y0, x0 = self.placed_origin
        return y0 + (r + 0.5) * ph / h - 0.5, x0 + (c + 0.5) * pw / w - 0.5

    def describe(self) -> dict:
        v, p, s = self.cfg["value"], self.cfg["polarity"], self.cfg["spatial"]
        return dict(classification="APPROXIMATE sensor-domain adapter (raw counts -> DM-Tac-like depth; not physical depth)",
                    verified=dict(polarity=bool(p.get("verified")), spatial=bool(s.get("verified")), value=bool(v.get("verified"))),
                    frozen=bool(self.cfg.get("frozen")), config_hash=config_hash(self.cfg), gain=v["gain"], mapping=v["mapping"],
                    threshold_counts=self.cfg["noise"]["threshold_counts"], interpolation=s["interpolation"],
                    roi=list(s["active"]), placed_hw=list(self.placed_hw), placed_origin=list(self.placed_origin),
                    pixels_per_taxel=round(self.pixels_per_taxel, 3), baseline_captured=self.baseline is not None)


# ---------------------------------------------------------------------- statistics (validation / live display)
def roi_mask(cfg: dict) -> np.ndarray:
    """bool (12, 32): True inside the ROI spatial.active."""
    r0, r1, c0, c1 = cfg["spatial"]["active"]
    m = np.zeros((ROWS, COLS), bool)
    m[r0:r1, c0:c1] = True
    return m


def with_spatial(cfg: dict, **sel) -> dict:
    """Copy of `cfg` with a new spatial selection: active (ROI [r0, r1, c0, c1]), rot90, flip_x, flip_y.

    Orientation is applied by the adapter AFTER the ROI crop and before placement (`rotflip`), so it never moves the
    selected physical ROI. Any change INVALIDATES calibration: the copy is unfrozen and spatial.verified = False; an ROI
    change also sets value.verified = False (value statistics were fitted on other taxels). Value parameters are kept."""
    norm = dict(active=lambda v: [int(x) for x in v], rot90=lambda v: int(v) % 4, flip_x=bool, flip_y=bool)
    changed = {k: norm[k](v) for k, v in sel.items() if norm[k](v) != norm[k](cfg["spatial"][k])}
    new = copy.deepcopy(cfg)
    if changed:
        if cfg.get("frozen"):
            new.setdefault("provenance", {})["invalidated_frozen"] = dict(
                frozen_hash=cfg.get("frozen_hash"), old={k: cfg["spatial"][k] for k in changed}, new=changed)
        for k in ("frozen", "frozen_hash", "frozen_date", "frozen_note"):
            new.pop(k, None)
        new["spatial"].update(changed)
        new["spatial"]["verified"] = False
        if "active" in changed:
            new["value"]["verified"] = False
    validate_config(new)
    return new


def with_roi(cfg: dict, roi) -> dict:
    """with_spatial(cfg, active=roi) (kept for existing callers)."""
    return with_spatial(cfg, active=roi)


def depth_stats(d: np.ndarray, contact=0.05) -> dict:
    d = np.asarray(d, np.float32)
    m = d > contact
    out = dict(min=float(d.min()), max=float(d.max()), mean=float(d.mean()), area=float(m.mean()),
               saturated=float((d >= DMTAC_CAP - 1e-6).mean()), zero_fraction=float((d == 0).mean()),
               finite=bool(np.isfinite(d).all()))
    if m.any():
        rr, cc = np.nonzero(m)
        w = d[m]
        out.update(cy=float((rr * w).sum() / w.sum() / d.shape[0]), cx=float((cc * w).sum() / w.sum() / d.shape[1]))
    return out


def native_centroid(delta: np.ndarray, threshold: float) -> tuple[float, float] | None:
    """Weighted (row, col) centroid of the positive above-threshold response on the native grid."""
    w = np.where(delta >= threshold, delta, 0).astype(np.float64)
    if w.sum() <= 0:
        return None
    rr, cc = np.indices(w.shape)
    return float((rr * w).sum() / w.sum()), float((cc * w).sum() / w.sum())


def freeze(cfg: dict, out_path: Path, note: str = "") -> dict:
    """Write a frozen copy (hash stored). Refuses to overwrite an existing file."""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists; a frozen calibration is never overwritten (write a new file name)")
    cfg = copy.deepcopy(cfg)
    validate_config(cfg)
    import time

    cfg.update(frozen=True, frozen_date=time.strftime("%Y-%m-%d %H:%M:%S"), frozen_note=note)
    cfg["frozen_hash"] = config_hash(cfg)
    out_path.write_text(json.dumps(cfg, indent=1))
    return cfg
