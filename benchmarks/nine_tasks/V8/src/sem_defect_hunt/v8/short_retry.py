"""Confirm an ASIC bridge from the local disturbance of a periodic wire bank."""

import math

import cv2
import numpy as np

from ..v6.circuits import _runs
from ..v7 import wires
from ..v7.bridge_retry import windows as windows


def _envelope(gray, p):
    """Require a rounded disturbance, two matching side profiles and two contacts."""
    h, w = gray.shape
    if not (20 <= w * p <= 35 and p <= 0.06 and h >= 128):
        return None
    a = gray if gray.dtype == np.uint8 else (gray >> 8).astype(np.uint8)
    g = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 0.036 / p)
    profile = np.median(g[:, w // 4 : -w // 4 : 3], axis=1)
    # The rim brightens the trench but can darken the wire. Use both signs.
    power = cv2.GaussianBlur(abs(g - profile[:, None]), (0, 0), 0.085 / p)
    floor = max(14.0, 1.2 * float(np.percentile(power[::3, w // 4 : -w // 4 : 3], 90)))
    contours = cv2.findContours(
        (power > floor).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    proposals = []
    for c in contours:
        _, _, dx, dy = cv2.boundingRect(c)
        if not (
            0.7 <= min(dx, dy) * p
            and max(dx, dy) * p <= 3.4
            and min(dx, dy) >= 0.64 * max(dx, dy)
        ):
            continue
        if cv2.contourArea(c) < 0.35 * dx * dy:
            continue
        hull = cv2.convexHull(c)
        if len(hull) < 5 or cv2.contourArea(hull) < 0.60 * dx * dy:
            continue
        (x, y), (minor, major), _ = cv2.fitEllipse(hull)
        radius = (major + minor) / 4
        if not 0.7 <= minor * p <= major * p <= 3.4 or major > 1.5 * minor:
            continue
        if min(x, y, w - x, h - y) < 2.1 * radius:
            continue
        x0, x1 = round(x - 2 * radius), round(x + 2 * radius)
        y0, y1 = round(y - 2 * radius), round(y + 2 * radius)
        left = g[y0:y1, x0 : round(x - 1.3 * radius)].mean(1)
        right = g[y0:y1, round(x + 1.3 * radius) : x1].mean(1)
        flank = np.minimum(left, right)
        lo, hi = np.percentile(flank, [8, 94])
        if (
            hi - lo < 22
            or min(left.std(), right.std()) < 6
            or np.corrcoef(left, right)[0, 1] < 0.82
        ):
            continue
        bands = [
            (i + y0, j + y0)
            for i, j in _runs(flank > (lo + hi) / 2)
            if 0.08 < (j - i) * p < 2.5
        ]
        # Estimate contact inside the inner rim, not the outer blur envelope.
        if not any(
            y - 0.75 * radius < top < y < bottom < y + 0.75 * radius
            and (bottom - top) * p > 0.09
            for (_, top), (bottom, _) in zip(bands, bands[1:])
        ):
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        distance = np.hypot(xx - x, yy - y) / radius
        annulus = (distance > 0.58) & (distance < 1)
        field = g[y0:y1, x0:x1]
        rim = [
            np.percentile(field[annulus & (xx * side > x * side)], 80)
            for side in (-1, 1)
        ]
        if min(rim) < lo + 0.8 * (hi - lo):
            continue
        proposals.append((float(x), float(y)))
    return proposals[0] if len(proposals) == 1 else None


def detect(gray, pixel_um, task):
    if not math.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("Invalid scan pitch")
    original = wires.detect(gray, pixel_um, task)
    if task != "short_circuit" or original.get("accepted") or original.get("refine"):
        return original
    center = _envelope(np.asarray(gray), pixel_um)
    if center is None:
        return original
    return dict(
        accepted=True,
        x=center[0],
        y=center[1],
        reason="Rounded disturbance spans adjacent conductors with matching transverse profiles",
    )
