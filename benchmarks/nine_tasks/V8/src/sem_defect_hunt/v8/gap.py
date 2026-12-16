"""Check a 7 µm confirmation for compact contrast between electrode edges.

The search reuses V7's layout and coarse proposals. The small field is centered
on a coarse observation. Long oblique streaks may have a bright center even
when the projected particle position is unreliable. Require a localized
bright core and agreement with the center of the whole excess.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from ..v7 import gap_profile, gap_retry, soi
from ..v7.soi import windows as windows


def _core(a, p, location):
    w = a.shape[1]
    scale = w / 256.0
    pitch = p * scale
    x, y = (np.asarray(location) + 0.5) / scale - 0.5
    # The surveyed position is at the center of the follow-up. Avoid
    # substituting a different feature in the same gap.
    if math.hypot(x - 127.5, y - 95.5) * pitch > 0.35:
        return None
    small = cv2.resize(a.astype(np.float32), (256, 192), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small, (0, 0), 0.055 / pitch)
    excess = g - np.median(g, axis=1)[:, None]
    # Select the connected island containing the local peak.
    u, v = round(x), round(y)
    d = max(1, round(0.40 / pitch))
    patch = excess[v - d : v + d + 1, u - d : u + d + 1]
    _, peak, _, (dx, dy) = cv2.minMaxLoc(patch)
    if peak < 10.0:
        return None
    # A compact central particle may lie on a long, weaker streak. If
    # half-height spans the streak, require a distinct three-quarter core.
    for level in (0.50, 0.75):
        mask = (excess >= level * peak).astype(np.uint8)
        _, labels = cv2.connectedComponents(mask)
        k = labels[v - d + dy, u - d + dx]
        if not k:
            return None
        rows, cols = np.nonzero(labels == k)
        if len(rows) * pitch**2 < 0.020:
            return None
        weight = excess[rows, cols].astype(float) - 0.5 * level * peak
        axy = np.stack([cols, rows], axis=1)
        center = np.average(axy, axis=0, weights=weight)
        if math.dist(center, (x, y)) * pitch > 0.15:
            return None
        offset = axy - center
        covariance = (offset.T * weight) @ offset / weight.sum()
        minor, major = np.linalg.eigvalsh(covariance)
        # For a filled ellipse the two standard deviations are half-axes / 2.
        # Require axis ratio <= 2 and allow modest probe broadening.
        if minor <= 0 or major > 4.0 * minor or 4.0 * math.sqrt(major) * pitch > 1.45:
            continue
        return tuple(float(z) for z in ((center + 0.5) * scale - 0.5))
    return None


def detect(gray, pixel_um, task):
    if task != soi.GAP:
        return soi.detect(gray, pixel_um, task)
    a = np.asarray(gray)
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    if (
        a.ndim != 2
        or a.dtype != np.uint8
        or not math.isfinite(pixel_um)
        or pixel_um <= 0
    ):
        raise ValueError("Invalid field")
    if pixel_um > 0.035:
        return gap_retry.detect(a, pixel_um, task)
    h, w = a.shape
    location = gap_profile.residual(a, pixel_um)
    if location is not None:
        core = _core(a, pixel_um, location)
        if core is not None:
            return dict(
                accepted=True,
                x=core[0],
                y=core[1],
                reason="Compact bright core between two electrode edges, consistent with the survey",
            )
    disk = dark_core(a, pixel_um)
    if disk is not None:
        return dict(
            accepted=True,
            x=disk[0],
            y=disk[1],
            reason="Single dark disk inside a bright gap bounded by two matching electrode edges",
        )
    return dict(
        accepted=False,
        x=(w - 1) / 2,
        y=(h - 1) / 2,
        reason=(
            "Unreliable electrode center or elongated contrast"
            if location is not None
            else "No isolated contrast between two supported electrode edges"
        ),
    )


def dark_core(a, p, *, hint=False):
    """A dark disk on a bright central strip needs two opposite edges on both sides."""
    h, w = a.shape
    if not (6.7 <= w * p <= 7.3 and 4 * h == 3 * w and w >= 512):
        return None
    q = w * p / 256
    g = cv2.resize(a.astype("f"), (256, 192), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (0, 0), 0.05 / q)
    base = np.median(g, axis=1)
    residual = base[:, None] - g
    noise = 1.4826 * np.median(np.abs(residual))
    mask = (residual > max(9.0, noise * 6)).astype("uint8")
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    hits = []
    for k, (x, y, b, d, n) in enumerate(stats[1:], 1):
        u, v = centers[k]
        if (
            min(b, d) * q < 0.18
            or max(b, d) * q > 1.1
            or min(b, d) < 0.7 * max(b, d)
            or n < 0.55 * b * d
            or math.hypot(u - 127.5, v - 95.5) * q > (1.85 if hint else 0.85)
        ):
            continue
        if np.median(residual[labels == k]) < max(12, noise * 7):
            continue
        # Estimate both boundaries from the largest step in each flank.
        pairs = []
        for side in (g[:, 10:54], g[:, -54:-10]):
            profile = np.median(side, axis=1)
            grad = profile[5:] - profile[:-5]
            j = round(v)
            top = int(grad[: j - 5].argmax())
            bottom = int(grad[j:].argmin() + j)
            if min(grad[top], -grad[bottom]) < 10:
                break
            if (
                not 1.35 < (bottom - top) * q < 2.6
                or abs((top + bottom + 5) / 2 - v) * q > 0.32
            ):
                break
            if not top + 5 < y < y + d < bottom:
                break
            pairs.append([top, bottom])
        if len(pairs) == 2 and np.ptp(pairs, axis=0).max() * q < 0.2:
            hits.append(
                ((float(u) + 0.5) * w / 256 - 0.5, (float(v) + 0.5) * h / 192 - 0.5)
            )
    return hits[0] if len(hits) == 1 else None
