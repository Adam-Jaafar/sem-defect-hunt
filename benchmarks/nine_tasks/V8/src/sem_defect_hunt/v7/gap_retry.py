"""Recheck unresolved SOI gaps using the two local finger edges as a reference."""

import cv2
import numpy as np

from . import soi
from .soi import windows as windows


def _gap_spot(gray, p):
    # A flank 1 µm to either side measures the same rows clear of the particle.
    a = gray.astype(np.float32)
    r = round(1.0 / p)
    if r < 4 or 5 * r >= min(a.shape):
        return None
    smooth = cv2.GaussianBlur(a, (0, 0), max(0.6, 0.032 / p))
    lateral = cv2.blur(smooth, (r | 1, 1))
    excess = smooth - np.maximum(np.roll(lateral, r, 1), np.roll(lateral, -r, 1))
    stats = cv2.connectedComponentsWithStats((excess > 17).astype(np.uint8))[2]
    sites = []
    for x, y, w, h, n in stats[1:]:
        if (
            n < 5
            or min(w, h) < 2
            or min(w, h) < 0.62 * max(w, h)
            or not 0.16 < max(w, h) * p < 1.05
            or n < 0.45 * w * h
        ):
            continue
        u, v = x + w // 2, y + h // 2
        if min(u, v, a.shape[1] - u, a.shape[0] - v) < 2 * r + 1:
            continue
        # Independently require paired raised ridges along both flanks.
        profiles = lateral[v - 2 * r : v + 2 * r + 1, [u - r, u + r]].T
        baseline = profiles[:, 2 * r]
        if abs(float(baseline[0] - baseline[1])) > 12:
            continue
        edges = np.stack([profiles[:, : 2 * r][:, ::-1], profiles[:, 2 * r + 1 :]])
        # A broad metal plateau can peak far from the edge. Locate the
        # largest positive step over 0.12 µm in each outward profile.
        span = max(1, round(0.12 / p))
        rise = edges[:, :, span:] - edges[:, :, :-span]
        distance = rise.argmax(2) + 1 + span / 2
        if rise.max(2).min() < 18 or np.max(abs(np.diff(distance, axis=1))) * p > 0.22:
            continue
        if (
            distance.min() * p < 0.4
            or distance.min() <= h * 0.55
            or np.ptp(distance) * p > 0.5
        ):
            continue
        patch = excess[y : y + h, x : x + w]
        if patch.max() < 30 or np.median(patch[patch > 17]) < 23:
            continue
        weights = np.maximum(patch - 17, 0.0)
        cy, cx = np.indices(weights.shape)
        sites.append(
            (
                float(patch.max()),
                float(x + np.average(cx, weights=weights)),
                float(y + np.average(cy, weights=weights)),
            )
        )
    return sites[0] if len(sites) == 1 else None


def detect(gray, pixel_um, task):
    original = soi.detect(gray, pixel_um, task)
    if task != soi.GAP or original["accepted"] or original.get("refine"):
        return original
    gray = np.asarray(gray)
    if gray.dtype == np.uint16:
        gray = gray >> 8
    found = _gap_spot(gray, pixel_um)
    if not found:
        return original
    _, x, y = found
    detail = pixel_um <= 0.035
    return dict(
        accepted=detail,
        refine=not detail,
        x=x,
        y=y,
        reason="Isolated spot with two independently supported finger edges",
    )
