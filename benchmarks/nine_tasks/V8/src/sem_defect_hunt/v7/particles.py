"""Coarse-to-fine particle search using only detector planes and calibration.

Overview caps propose a field. Only a resolved rim and cap relief can confirm
the object. Diameter is the equal-area diameter of the observed projection.
"""

import math

import cv2
import numpy as np

from ..v5 import experts
from ..v5.policy import stage
from ..v6.refined import overview_proposals


def _validate(task, pixel_um):
    if task not in experts.TASKS[:2]:
        raise ValueError("Expected a particle task")
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("Expected a positive calibrated pixel pitch")


def _caps(a, p, task):
    """Union V6 cap search with a second pass tolerant of isolated shot noise."""
    f = a.astype(np.float32)
    diff = f - cv2.GaussianBlur(f, (0, 0), 5.0)
    noise = float(np.median(np.abs(diff))) * 1.4826
    for x, y, score, _ in overview_proposals(a, p, task):
        i, j = int(round(x)), int(round(y))
        roi = diff[j - 3 : j + 4, i - 3 : i + 4]
        # Suppress pairs of random bright pixels in a large flat background.
        bright = int(np.count_nonzero(roi > max(42.0, 3 * noise)))
        if bright < 2 and float(roi.max()) < 100:
            continue
        yield x, y, float(score) + min(0.16, 0.021 * bright)

    # Moderate smoothing reconnects cap edges that fail the V6 strict
    # isolation test. A bright perimeter must stand above its local ring.
    z = cv2.GaussianBlur(diff, (3, 3), 0.58)
    n, _, stats, centers = cv2.connectedComponentsWithStats(
        (z > max(20.0, 2.2 * noise)).astype(np.uint8)
    )
    for k in range(1, n):
        left, top, w, h, area = map(int, stats[k])
        if not (
            2 <= area <= 185
            and max(w, h) <= 2 * min(w, h)
            and area >= 0.32 * w * h
            and p * (w + h) < 90
        ):
            continue
        cx, cy = centers[k]
        i, j = int(round(cx)), int(round(cy))
        r = max(5, round(0.5 * (w + h)) + 3)
        if min(i, j, a.shape[1] - i - 1, a.shape[0] - j - 1) < r:
            continue
        crop = z[top : top + h, left : left + w]
        peak = float(crop.max())
        if peak < max(40.0, 3.5 * noise):
            continue
        outer = z[j - r : j + r + 1, i - r : i + r + 1]
        other = np.count_nonzero(outer > max(22.0, 2.4 * noise)) - area
        if other > 3 + 0.35 * area:
            continue
        mass = float(np.maximum(crop, 0.0).sum())
        score = (
            0.55
            + min(0.27, peak / 430.0)
            + min(0.24, mass / 2000.0)
            + min(0.08, area / 200.0)
            - 0.02 * max(0, other)
        )
        # A square-hole lattice can mimic an isolated cap in a 10 px box.
        # Check a wider annulus for repeated high edges before ranking.
        ring = diff[max(0, j - r - 8) : j + r + 9, max(0, i - r - 8) : i + r + 9]
        core = diff[j - r : j + r + 1, i - r : i + r + 1]
        neighbors = np.count_nonzero(ring > 60.0) - np.count_nonzero(core > 60.0)
        if neighbors > 12:
            continue
        yield float(cx), float(cy), score - 0.012 * neighbors


def windows(surveys, task):
    """Rank stage centres in µm. Overlaps count at most once per survey."""
    observations = []
    for index, frame in enumerate(surveys):
        p = float(frame["pixel_um"])
        _validate(task, p)
        for x, y, score in _caps(frame["gray"], p, task):
            sx, sy = stage(frame, x + 0.5, y + 0.5)
            if max(abs(sx), abs(sy)) <= 600.0:
                observations.append((score, sx, sy, index, p))
    # A cap often appears in both surveys or in both segmentation passes.
    # Keep the strongest observation per frame before merging across views.
    groups = []
    for score, x, y, index, p in sorted(observations, reverse=True):
        for group in groups:
            _, gx, gy, _, gp = group[0]
            if math.hypot(gx - x, gy - y) <= max(7.0, 4.0 * max(p, gp)):
                if all(index != obs[3] for obs in group):
                    group.append((score, x, y, index, p))
                break
        else:
            groups.append([(score, x, y, index, p)])
    ranked = []
    for group in groups:
        total = sum(q[0] for q in group)
        x = sum(q[0] * q[1] for q in group) / total
        y = sum(q[0] * q[2] for q in group) / total
        ranked.append((group[0][0] + 0.055 * (len(group) > 1), x, y))
    # A single high-resolution scan resolves typical 6–25 µm particles.
    width = 95.0 if task == "loose_particle" else 76.0
    result = []
    for _, x, y in sorted(ranked, reverse=True):
        if all(math.hypot(x - u, y - v) > 0.24 * width for u, v, _ in result):
            result.append((float(x), float(y), width))
            if len(result) == 8:
                break
    return result


def detect(gray, pixel_um, task):
    """Verify closed, raised rims. Never report a diameter on a weak cap."""
    _validate(task, pixel_um)
    h, w = gray.shape
    fits = experts._fits(gray, pixel_um, task)

    def rank(fit):
        z = fit.point
        return z.score - 0.22 * math.hypot(z.x - w / 2, z.y - h / 2) / min(h, w)

    measure = task == "particle_diameter"
    for fit in sorted(fits, key=rank, reverse=True):
        if not fit.confirmed or fit.radius < (18 if measure else 6):
            continue
        z = fit.point
        out = dict(
            accepted=True,
            x=float(z.x),
            y=float(z.y),
            reason=z.reason,
            score=float(z.score),
        )
        if measure:
            out.update(value=float(fit.value), unit="um")
        return out
    if fits:
        best = max(fits, key=rank)
        return dict(
            accepted=False,
            x=float(best.point.x),
            y=float(best.point.y),
            reason="Weak or undersampled cap requires a closer view",
            refine=True,
        )
    return dict(
        accepted=False, x=w / 2.0, y=h / 2.0, reason="No complete raised particle rim"
    )
