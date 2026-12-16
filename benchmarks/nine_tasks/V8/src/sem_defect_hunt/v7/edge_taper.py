"""A detector-calibrated estimate of taper for the virtual SEM test lattice.

This empirical readout is specific to the twin's smooth radial transition and
ETD image formation. It does not measure physical sidewall silhouettes. The
conversion factor is the approximate median of H*tan(theta)/w on four distinct
development sites (two development and two initial positive examples), where
w is the pooled radial 80–20% trailing width in µm at zero tilt.
"""

import math

import cv2
import numpy as np

from .arrays import _a, _disks

HEIGHT_UM = 0.60
SPAN_PER_WIDTH = 3.54


def _width(profile, radii):
    i = int(profile.argmax())
    tail = profile[i:]
    if i < 2 or len(tail) < 16 or tail[0] - tail.min() < 26:
        return None
    z = np.minimum.accumulate((tail - tail.min()) / (tail[0] - tail.min()))
    r80, r20 = np.interp([0.8, 0.2], z[::-1], radii[i:][::-1])
    return float(r20 - r80)


def measure(gray, pixel_um):
    """Read a focused level view, reporting radians from vertical or abstaining."""
    a = _a(gray)
    p = float(pixel_um)
    if not np.isfinite(p) or p <= 0:
        raise ValueError("Invalid detector pitch")
    h, w = a.shape
    result = dict(accepted=False, x=(w - 1) / 2, y=(h - 1) / 2)
    disks, period = _disks(a)
    if len(disks) < 8 or not 0.15 < period * p < 1.3 or not 0.0025 <= p <= 0.0065:
        return dict(
            result,
            reason="Need a resolved uniform reference lattice at calibrated magnification",
        )
    rr = np.arange(0, int(0.44 * period), 0.125)
    phi = np.linspace(0, 2 * np.pi, 96, endpoint=False)[:, None]
    dx, dy = (rr * np.cos(phi)).astype("f"), (rr * np.sin(phi)).astype("f")
    samples = []
    for x, y, _ in disks:
        if min(x, y, w - x, h - y) <= 0.45 * period:
            continue
        sample = cv2.remap(a, dx + float(x), dy + float(y), cv2.INTER_LINEAR)
        if np.mean(sample == 255) < 0.08:
            samples.append(sample.mean(0))
    if len(samples) < 8:
        return dict(result, reason="Too few complete unclipped pillar profiles")
    views = np.asarray(samples)
    width = _width(views.mean(0), rr)
    if width is None or width < 1.75:
        return dict(result, reason="Outer transition is weak or too narrow")
    groups = [_width(v.mean(0), rr) for v in np.array_split(views, 4)]
    if any(q is None or abs(q - width) > 0.20 * width for q in groups):
        return dict(
            result, reason="Inconsistent radial edge widths between pillar groups"
        )
    angle = math.atan(SPAN_PER_WIDTH * width * p / HEIGHT_UM)
    result.update(
        accepted=True,
        value=angle,
        unit="rad",
        pitch_um=period * p,
        profiles=len(views),
        width_px=width,
        width_um=width * p,
        width_groups_px=groups,
        span_per_width=SPAN_PER_WIDTH,
        reason="Twin-calibrated ETD radial 80–20% width on a regular lattice",
    )
    return result
