"""Calibrated twin acquisition with noise-aware, image-driven alignment.

Only V5's newly opened sandbox can receive controls. Defaults match the digital
twin training captures at detail scale. Survey scans use a shorter dwell.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np
from scipy.ndimage import gaussian_filter

from ..v5 import instrument as base

DEFAULTS = MappingProxyType(
    dict(
        hv=5500,
        contrast=28,
        brightness=-6,
        spot=3,
        survey_dwell_s=1.5e-6,
        detail_dwell_s=5e-6,
    )
)


def settings_for(settings=None):
    cfg = dict(DEFAULTS)
    if settings is not None:
        if set(settings) - cfg.keys():
            raise ValueError("Unknown optics setting")
        cfg.update(settings)
    bounds = dict(
        hv=(1000, 30000),
        contrast=(0, 100),
        brightness=(-50, 50),
        spot=(1, 10),
        survey_dwell_s=(0.3e-6, 5e-6),
        detail_dwell_s=(0.3e-6, 5e-6),
    )
    for k, (a, b) in bounds.items():
        if type(cfg[k]) not in (float, int) or not a <= cfg[k] <= b:
            raise ValueError(f"Unsafe or invalid optics setting {k}")
    return MappingProxyType(cfg)


def profile(settings, quality):
    return dict(
        hv=settings["hv"],
        contrast=settings["contrast"],
        brightness=settings["brightness"],
        spot=settings["spot"],
        detector="etd",
        res="1024x768" if quality else "512x384",
        dwell=settings["detail_dwell_s" if quality else "survey_dwell_s"],
    )


def _verify(reply, target):
    for key, expected in target.items():
        actual = reply.get(key)
        if isinstance(expected, str):
            valid = actual == expected
        else:
            valid = type(actual) in (float, int) and math.isclose(
                actual, expected, rel_tol=1e-6, abs_tol=1e-10
            )
        if not valid:
            raise base.SandboxError(f"Missing or mismatched readback for {key}")


class _Spot:
    """Add a single validated optical control to V5's bounded scan packet.

    V5 has no spot control. Leave its routes, session checks, retries, credential
    handling and transport untouched. Only a validated scan includes spot.
    """

    def __init__(self, conn, spot):
        self.conn, self.spot = conn, spot

    def request(self, method, path, payload, headers):
        if method == "POST" and path.endswith("/controls"):
            packet = json.loads(payload)
            if "mag" in packet["values"]:
                packet["values"]["spot"] = self.spot
                payload = json.dumps(packet, allow_nan=False).encode()
        return self.conn.request(method, path, payload, headers)

    def getresponse(self):
        return self.conn.getresponse()

    def close(self):
        return self.conn.close()


class Sandbox(base.Sandbox):
    """Use V5's safe camera, including its complete sweep and stale-row tests."""

    def __init__(self, key, specimen, seed, *, persistent=True, settings=None):
        self.settings = settings_for(settings)
        use_native = (
            persistent and Path(base.__file__).with_name("_persistent.so").is_file()
        )
        super().__init__(key, specimen, seed, persistent=use_native)
        self.stats["persistent"] = bool(use_native)
        self._expected = None

    def _send(self, action, values=None):
        if action != "set" or not values or "mag" not in values:
            return super()._send(action, values)
        # Update the actual target in V5.acquire so subsequent pose/dwell
        # verification compares the server against the calibrated settings.
        cfg = profile(self.settings, values.get("res") == "1024x768")
        spot = cfg.pop("spot")
        values.update(cfg)
        self._expected = dict(values, spot=spot)
        conn = self._conn
        try:
            self._conn = _Spot(conn, spot)
            reply = super()._send(action, values)
        finally:
            self._conn = conn
        applied = reply.get("applied", {})
        _verify(applied, {k: v for k, v in self._expected.items() if k in applied})
        return reply

    def _wait(self, seconds):
        # At a stationary field the full post-settle sweep below still runs.
        # Only the preliminary mechanical settling wait can be shortened.
        if self._first_wait and self._stationary:
            seconds = min(seconds, 0.16)
        self._first_wait = False
        response = self._send("wait", seconds)
        self.stats["requested_wait_s"] += seconds
        if not self._matches(response, self._specimen, self._seed):
            raise base.SandboxError("Specimen changed during acquisition")
        ro = response["readouts"]
        self._guard(ro)
        _verify(
            response["controls"],
            {
                k: v
                for k, v in self._expected.items()
                if k not in ("stageX", "stageY", "tilt")
            },
        )
        _verify(
            ro,
            {
                k: self._expected[k]
                for k in ("hv", "spot", "detector", "dwell", "mag", "focus")
            },
        )
        if not math.isclose(ro["stage"]["wd"], self._wd, abs_tol=1e-8):
            raise base.SandboxError("Unexpected working distance")
        return ro

    def acquire(self, x_um=None, y_um=None, hfw_um=None, quality=False, tilt_deg=0):
        if not self._sid:
            raise PermissionError("No verified sandbox")
        if (
            not 0.00305 <= self._focus <= 0.04
            or not 0.00305 <= self._wd <= 0.04
            or set(self._stig) != {"stigX", "stigY"}
            or any(not -1 <= s <= 1 for s in self._stig.values())
        ):
            raise ValueError("Unsafe optical setting")
        self._first_wait = True
        self._stationary = (
            self._prev is not None
            and not tilt_deg
            and not getattr(self, "_last_tilt", 0)
            and (x_um is None or abs(x_um - self._x) < 1e-6)
            and (y_um is None or abs(y_um - self._y) < 1e-6)
        )
        frame = super().acquire(x_um, y_um, hfw_um, quality, tilt_deg)
        self._last_tilt = tilt_deg
        used = profile(self.settings, quality)
        frame.update(used)
        frame["readouts"].update(used, **self._stig)
        return frame

    def align(self, stig=True):
        if not self._sid:
            raise PermissionError("No verified sandbox")
        return align(self, self._x, self._y, min(self._width, 110.0), stig=stig)


def optical_score(gray):
    """Edge energy above the local noise floor in 48 spatial tiles.

    Smooth before gradients, use robust upper quantiles within each tile, then
    compare edge energy to mid-band fluctuations. A rare hot pixel or one
    saturated row cannot drive the score. No target coordinates enter here.
    """
    raw = np.asarray(gray, dtype=np.float32)
    if raw.ndim != 2 or min(raw.shape) < 48 or not np.isfinite(raw).all():
        raise ValueError("Expected finite grayscale microscope image")
    im = gaussian_filter(raw, 1.1)
    dy, dx = np.gradient(im)
    p = (dx * dx + dy * dy)[4:-4, 4:-4]
    h, w = p.shape[0] // 6, p.shape[1] // 8
    blocks = (
        p[: 6 * h, : 8 * w].reshape(6, h, 8, w).transpose(0, 2, 1, 3).reshape(48, h * w)
    )
    q50, q95, q99 = np.percentile(blocks, [50, 95, 99], axis=1)
    # For pure Gaussian noise gradient power is approximately exponential,
    # with a 95th percentile 4.32 times the median and a 99th 6.64 times.
    signal = np.maximum(0, q95 - 4.5 * q50) + np.maximum(0, q99 - 7 * q50)
    score = float(np.mean(np.sort(np.sqrt(signal))[-12:-1]))
    return dict(
        score=score,
        edge_tiles=int(np.sum(signal > 4)),
        noise_proxy=float(np.sqrt(np.median(q50))),
        clipped_fraction=float(np.mean((raw <= 0) | (raw >= 255))),
    )


def align(camera, x, y, width, *, stig=True):
    """Bracket WD and coordinate-search stigmation in at most seven scans.

    Camera coordinates are in µm. Working distance and focus are in meters.
    Each output includes the actual settings and why it was accepted or rejected.
    The next acquisition uses the highest supported settings jointly.
    """
    if not 1.53 <= width <= 1270.00001 or not 0.00305 <= camera._wd <= 0.04:
        raise ValueError("Unsafe focus bracket")
    frames = []

    def probe(axis):
        f = camera.acquire(x_um=x, y_um=y, hfw_um=width, quality=False, tilt_deg=0)
        f.update(optical_score(f["gray"]))
        f.update(probe=axis, sharpness=f["score"], selected=False, decision="reference")
        f.setdefault("focus_mm", camera._focus * 1000)
        for key, value in camera._stig.items():
            f.setdefault(key, value)
        frames.append(f)
        return f

    def improve(best, candidates):
        replacement = best
        for f in candidates:
            f["reference_score"] = best["score"]
            f["minimum_gain"] = max(0.06 * best["score"], 0.15 * f["noise_proxy"], 0.2)
            if (
                f["edge_tiles"] < 3
                or f["clipped_fraction"] > 0.35
                or f["score"] <= 1.2 * f["noise_proxy"]
            ):
                f["decision"] = "insufficient spatial edge evidence or saturation"
            elif f["score"] <= best["score"] + f["minimum_gain"]:
                f["decision"] = "gain below margin"
            elif f["score"] <= replacement["score"]:
                f["decision"] = "better probe available"
            else:
                replacement = f
                f["decision"] = "improved sharpness"
        return replacement

    initial_focus, initial_stig = camera._focus, dict(camera._stig)
    try:
        camera._focus = camera._wd
        reference = probe("focus")
        step_um = float(np.clip(width * 0.55, 8, 70))
        for sign in (-1, 1):
            camera._focus = float(
                np.clip(camera._wd + sign * step_um * 1e-6, 0.00305, 0.04)
            )
            probe("focus")
        best = improve(reference, frames[1:])
        camera._focus = best["focus_mm"] / 1000
        best["focus_selected"] = True
        if stig:
            for axis in ("stigX", "stigY"):
                origin = camera._stig[axis]
                for sign in (-1, 1):
                    camera._stig[axis] = float(np.clip(origin + sign * 0.15, -1, 1))
                    probe(axis)
                best = improve(best, frames[-2:])
                camera._stig[axis] = best[axis]
        best["selected"] = True
        # Preserve the quality evidence even when a V5 recorder exports a
        # restricted set of top-level keys. Keep derived metrics separate.
        for candidate in frames:
            candidate.setdefault("readouts", {})["alignment"] = {
                k: candidate[k]
                for k in (
                    "score",
                    "edge_tiles",
                    "noise_proxy",
                    "clipped_fraction",
                    "reference_score",
                    "minimum_gain",
                    "decision",
                    "selected",
                )
                if k in candidate
            }
        return frames
    except Exception:
        camera._focus = initial_focus
        camera._stig.update(initial_stig)
        raise
