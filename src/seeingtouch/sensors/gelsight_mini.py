# SeeingTouch release: extracted from tac_sensors/gelsight_led/gs_dmtac_adapter.py (research code); edits: verbatim (array-in/array-out; no vendor SDK import)
"""GelSight Mini -> DM-Tac depth adapter (deterministic, fixed parameters, no device imports).

Output contract (measured on the recorded DM-Tac caches, see dmtac_reference_stats.json / REPORT.md):
  float32 [240, 320], C-contiguous, finite, ONE-SIDED (no negative values), exactly 0 outside contact
  (SDK deadband: values < 0.035 are set to 0, values above are NOT shifted), hard cap 3.5 (SDK units).
This is the exact array the DM-Tac producer publishes, the LED mapping consumes, and the four tactile policies
(`vision_rawdepth`, `vision_t3_lora`, `vision_sparsh_lora`, `vision_anytouch2_lora`) receive in `observe_depth`.

Input: GelSight depth from the existing gsrobotics `Reconstruction3D.get_depthmap` (nnmini.pt surface normals ->
Poisson DCT integration): float [240, 320] in units of the 320x240 crop's pixel pitch, mean-centred every frame by the
Poisson solver, minus a 50-frame no-contact zero map. Its polarity is not defined by the code and must be measured.

Pipeline (every step fixed; no per-frame scale normalisation, so contact magnitude differences are preserved):
  1. baseline   d -= B                 adapter no-contact baseline (captured explicitly; optional)
  2. polarity   d *= sign              +1 / -1 so that indentation is positive (calibrated, see fit_polarity)
  3. reference  d -= offset(d)         removes the per-frame constant the Poisson mean-centring adds during contact
                                       (an additive offset only; 'quantile' / 'median' / 'none')
  4. smoothing  optional Gaussian (sigma in source pixels; 0 = off)
  5. spatial    crop -> rot90 -> flip -> place (resize into the 240x320 canvas at `place_scale`, zero padded or
                centre-cropped) -> exactly [240, 320]
  6. magnitude  d *= scale             GelSight units -> DM-Tac SDK units (fixed constant from calibration)
  7. target     clip to [0, 3.5]; d[d < deadband] = 0   (deadband >= 0.035, the DM-Tac SDK threshold)

Unless `magnitude.method == "physical"` with both sensors' calibrations verified, the result is an
APPROXIMATE SENSOR-DOMAIN ADAPTER, not a physically equivalent measurement. `describe()` states which.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

TARGET_SHAPE = (240, 320)
DMTAC_DEADBAND = 0.035   # smallest non-zero DM-Tac SDK value in every cache (0.03500x), values below are exactly 0
DMTAC_CAP = 3.5          # hard SDK maximum in every cache that saturates
DEFAULT_CONFIG = Path(__file__).parent / "configs" / "gelsight_mini_final.json"  # release: the frozen adapter used in the paper
PROFILES = ("led", "rawdepth", "t3", "sparsh", "anytouch2")


def _deep_update(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        elif not k.startswith("_"):
            out[k] = v
    return out


def load_config(path=DEFAULT_CONFIG, profile: str | None = None) -> dict:
    """Load the adapter JSON; `profile` merges `profiles[profile]` overrides into the shared base transform."""
    cfg = json.loads(Path(path).read_text())
    if cfg.get("frozen"):
        if profile is not None:
            raise ValueError("frozen adapter config: method-specific profiles are not allowed")
        if cfg.get("profiles"):
            raise ValueError("frozen adapter config must not contain profiles")
        if cfg["rereference"]["method"] != "none":
            raise ValueError("frozen adapter config must be depth_mode=fixed_baseline (rereference none)")
        if cfg.get("frozen_hash") != config_hash(cfg):
            raise ValueError(f"frozen adapter config hash mismatch: file {cfg.get('frozen_hash')} != parameters {config_hash(cfg)} "
                             "(parameters were edited after freezing)")
    if profile is not None:
        if profile not in cfg.get("profiles", {}):
            raise ValueError(f"unknown adapter profile {profile!r}; known: {sorted(cfg.get('profiles', {}))}")
        cfg = _deep_update(cfg, cfg["profiles"][profile])
        cfg["active_profile"] = profile
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    if cfg["polarity"]["sign"] not in (1, -1):
        raise ValueError("polarity.sign must be +1 or -1")
    s = cfg["spatial"]
    if len(s["crop"]) != 4 or any(not 0 <= c < 0.5 for c in s["crop"]):
        raise ValueError("spatial.crop = [top, bottom, left, right] fractions in [0, 0.5)")
    if s["rot90"] not in (0, 1, 2, 3) or not 0.1 <= float(s["place_scale"]) <= 4:
        raise ValueError("spatial.rot90 in {0,1,2,3}; place_scale in [0.1, 4]")
    m = cfg["magnitude"]
    if not (np.isfinite(m["scale"]) and m["scale"] > 0):
        raise ValueError("magnitude.scale must be a fixed positive constant")
    t = cfg["target"]
    if t["deadband"] < DMTAC_DEADBAND or t["clip"][0] != 0 or t["clip"][1] > DMTAC_CAP:
        raise ValueError("target must keep the DM-Tac conventions: deadband >= 0.035, clip [0, <= 3.5]")
    r = cfg["rereference"]
    if r["method"] not in ("none", "median", "quantile") or not 0 < float(r.get("q", 0.25)) < 1:
        raise ValueError("rereference.method in none/median/quantile, 0 < q < 1")
    if cfg["smoothing"]["sigma_px"] < 0:
        raise ValueError("smoothing.sigma_px >= 0")


PARAM_FIELDS = {"polarity": ("sign",), "rereference": ("method",), "smoothing": ("sigma_px",),
                "spatial": ("crop", "rot90", "flip_x", "flip_y", "place_scale"), "magnitude": ("scale",),
                "target": ("shape", "dtype", "deadband", "clip"), "baseline": ("enabled", "frames")}


def config_hash(cfg: dict) -> str:
    """sha256 (16 hex) over the numerical parameters only (notes/provenance excluded), so documentation edits do not
    change the identity of the conversion but any parameter edit does."""
    params = {k: {f: cfg[k].get(f) for f in fields} for k, fields in PARAM_FIELDS.items()}
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class GSToDMTacAdapter:
    cfg: dict
    baseline: np.ndarray | None = None
    _baseline_acc: list = field(default_factory=list)

    @classmethod
    def from_file(cls, path=DEFAULT_CONFIG, profile: str | None = None):
        return cls(load_config(path, profile))

    # ------------------------------------------------------------------ baseline (explicit, never implicit)
    def reset_baseline(self):
        self.baseline, self._baseline_acc = None, []

    def add_baseline_frame(self, raw: np.ndarray) -> bool:
        """Accumulate a no-contact frame; returns True once `baseline.frames` frames have been averaged."""
        self._baseline_acc.append(self._check_raw(raw))
        if len(self._baseline_acc) >= int(self.cfg["baseline"]["frames"]):
            self.baseline = np.mean(self._baseline_acc, axis=0).astype(np.float32)
            self._baseline_acc = []
            return True
        return False

    @property
    def baseline_ready(self) -> bool:
        return self.baseline is not None or not self.cfg["baseline"]["enabled"]

    # ------------------------------------------------------------------ transform
    @staticmethod
    def _check_raw(raw) -> np.ndarray:
        d = np.asarray(raw, np.float32)
        if d.ndim != 2 or not np.isfinite(d).all():
            raise ValueError(f"GelSight depth must be a finite 2-D map, got {d.shape}")
        return d

    def source_frame(self, raw) -> np.ndarray:
        """Steps 1-3 in the GelSight pixel grid (signed, unscaled): polarity-corrected, re-referenced deformation."""
        d = self._check_raw(raw)
        if self.cfg["baseline"]["enabled"]:
            if self.baseline is None:
                raise RuntimeError("adapter baseline not captured (no-contact frames required first)")
            if self.baseline.shape != d.shape:
                raise ValueError("baseline shape mismatch")
            d = d - self.baseline
        d = d * np.float32(self.cfg["polarity"]["sign"])
        r = self.cfg["rereference"]
        if r["method"] == "median":
            d = d - np.float32(np.median(d))
        elif r["method"] == "quantile":
            d = d - np.float32(np.quantile(d, float(r["q"])))
        return d

    def spatial(self, d: np.ndarray, interpolation=None) -> np.ndarray:
        s = self.cfg["spatial"]
        sigma = float(self.cfg["smoothing"]["sigma_px"])
        if sigma > 0:
            d = cv2.GaussianBlur(d, (0, 0), sigma)
        h, w = d.shape
        t, b, l, r = s["crop"]
        d = d[int(round(t * h)): h - int(round(b * h)), int(round(l * w)): w - int(round(r * w))]
        if s["rot90"]:
            d = np.rot90(d, int(s["rot90"]))
        if s["flip_x"]:
            d = d[:, ::-1]
        if s["flip_y"]:
            d = d[::-1]
        H, W = TARGET_SHAPE
        ph, pw = max(1, int(round(H * float(s["place_scale"])))), max(1, int(round(W * float(s["place_scale"]))))
        shrink = ph * pw < d.shape[0] * d.shape[1]
        interp = interpolation if interpolation is not None else (cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
        d = cv2.resize(np.ascontiguousarray(d), (pw, ph), interpolation=interp)
        canvas = np.zeros(TARGET_SHAPE, np.float32)  # zero = DM-Tac "no contact"
        y0, x0 = (H - ph) // 2, (W - pw) // 2
        sy, sx = max(0, -y0), max(0, -x0)
        dy, dx = max(0, y0), max(0, x0)
        hh, ww = min(ph - sy, H - dy), min(pw - sx, W - dx)
        canvas[dy:dy + hh, dx:dx + ww] = d[sy:sy + hh, sx:sx + ww]
        return canvas

    def finish(self, d: np.ndarray) -> np.ndarray:
        t = self.cfg["target"]
        d = d * np.float32(self.cfg["magnitude"]["scale"])
        d = np.clip(d, t["clip"][0], t["clip"][1])
        d[d < np.float32(t["deadband"])] = 0.0
        return np.ascontiguousarray(d, dtype=np.float32)

    def __call__(self, raw) -> np.ndarray:
        """GelSight raw depth -> DM-Tac-convention depth float32 [240, 320]."""
        return self.finish(self.spatial(self.source_frame(raw)))

    # ------------------------------------------------------------------ reporting
    def describe(self) -> dict:
        m, p, s = self.cfg["magnitude"], self.cfg["polarity"], self.cfg["spatial"]
        physical = m["method"] == "physical" and m.get("verified") and p.get("verified") and s.get("verified")
        return dict(classification="physically calibrated" if physical else "APPROXIMATE sensor-domain adapter",
                    verified=dict(polarity=bool(p.get("verified")), spatial=bool(s.get("verified")), magnitude=bool(m.get("verified"))),
                    magnitude_method=m["method"], scale=m["scale"], profile=self.cfg.get("active_profile"),
                    config_hash=config_hash(self.cfg), baseline_captured=self.baseline is not None)


# ---------------------------------------------------------------------- statistics shared by validation / live display
def depth_stats(d: np.ndarray, contact=0.05) -> dict:
    d = np.asarray(d, np.float32)
    m = d > contact
    out = dict(min=float(d.min()), max=float(d.max()), mean=float(d.mean()), area=float(m.mean()),
               saturated=float((d >= DMTAC_CAP - 1e-6).mean()), zero_fraction=float((d == 0).mean()))
    if m.any():
        rr, cc = np.nonzero(m)
        w = d[m]
        out.update(cy=float((rr * w).sum() / w.sum() / d.shape[0]), cx=float((cc * w).sum() / w.sum() / d.shape[1]),
                   contact_median=float(np.median(w)))
    return out


def led_stats(z13x9: np.ndarray) -> dict:
    z = np.asarray(z13x9, np.float32)
    return dict(led_lit=float((z > 0).mean()), led_saturated=float((z >= 1).mean()), led_bright=float((z >= 0.2).mean()),
                led_zmax=float(z.max()))


# ---------------------------------------------------------------------- calibration helpers (offline, from recordings)
def fit_polarity(adapter: GSToDMTacAdapter, contact_raw: list) -> tuple[int, dict]:
    """Indentation is the dominant one-sided excursion of a press. Compare the upper and lower tails of the
    baseline-subtracted, median-referenced frame; returns (sign, evidence)."""
    up, lo = [], []
    for raw in contact_raw:
        d = adapter._check_raw(raw) - (adapter.baseline if adapter.baseline is not None else 0)
        d = d - np.median(d)
        up.append(float(np.percentile(d, 99.9)))
        lo.append(float(-np.percentile(d, 0.1)))
    up, lo = np.median(up), np.median(lo)
    sign = 1 if up >= lo else -1
    return sign, dict(upper_tail=float(up), lower_tail=float(lo), ratio=float(max(up, lo) / max(1e-9, min(up, lo))), frames=len(contact_raw))


def fit_deadband(adapter: GSToDMTacAdapter, no_contact_raw: list, quantile=99.9) -> tuple[float, dict]:
    """Smallest deadband >= 0.035 that zeroes `quantile`% of no-contact pixels after the full pipeline."""
    cfg = copy.deepcopy(adapter.cfg)
    probe = GSToDMTacAdapter(cfg, baseline=adapter.baseline)
    vals = np.concatenate([(probe.spatial(probe.source_frame(r)) * cfg["magnitude"]["scale"]).ravel() for r in no_contact_raw])
    level = float(np.percentile(vals, quantile))
    return max(DMTAC_DEADBAND, level), dict(no_contact_frames=len(no_contact_raw), noise_quantile=quantile, noise_level=level)


def fit_scale(adapter: GSToDMTacAdapter, contact_raw: list, target_value: float, statistic: str = "frame_max_p50") -> tuple[float, dict]:
    """Fixed scale so that the chosen statistic of the (unscaled) adapted contact frames equals `target_value`
    (from a DM-Tac recording of the same indenter, or - weaker - a task reference distribution)."""
    vals = []
    for raw in contact_raw:
        d = adapter.spatial(adapter.source_frame(raw))
        vals.append(float(d.max()) if statistic.startswith("frame_max") else float(np.median(d[d > 0])) if (d > 0).any() else 0.0)
    v = float(np.median(vals))
    if v <= 0:
        raise ValueError("contact frames have no positive deformation (wrong polarity or no contact)")
    return target_value / v, dict(statistic=statistic, gs_value_unscaled=v, target_value=target_value, frames=len(contact_raw))
