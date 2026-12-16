"""Alternate M4 readout for textured conductors. V6 remains frozen in circuits.py.

Estimate wire positions over many scan rows before looking for a local loss of
contrast. This preserves the interior of conductors with bright rims. A grain
boundary generally leaves some metal signal or fails the full-width test.
"""

import math

import cv2
import numpy as np

from . import circuits

Candidate = circuits.Candidate
TASKS = circuits.TASKS


def _lane_breaks(gray, pixel_um):
    a = np.asarray(gray)
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("Expected positive finite pixel pitch")
    if a.ndim != 2 or a.dtype not in (np.uint8, np.uint16) or min(a.shape) < 8:
        raise ValueError("Expected a uint8 or uint16 detector image")
    if a.dtype == np.uint16:
        a = a >> 8
    a = cv2.GaussianBlur(a.astype(np.float32), (5, 5), 0.85)
    transverse = np.median(a[::3], axis=0)
    bg, metal = np.percentile(transverse, [10, 75])
    if metal - bg < 11:
        return []
    lanes = [
        (int(i), int(j))
        for i, j in circuits._runs(transverse > bg + 0.48 * (metal - bg))
        if 0.20 < (j - i) * pixel_um < 3.5 and j - i >= 6
    ]
    # Unconfirmed single edges cannot identify a patterned conductor field.
    if len(lanes) < 2:
        return []
    results = []
    for left, right in lanes:
        width = right - left
        shoulder = max(2, width // 6)
        if left < shoulder or right + shoulder >= a.shape[1]:
            continue
        trim = max(1, width // 12)
        body = a[:, left + trim : right - trim]
        edge = np.column_stack(
            (
                a[:, left - shoulder : left].mean(1),
                a[:, right : right + shoulder].mean(1),
            )
        )
        relief = body.mean(1) - edge.mean(1)
        normal = np.median(relief)
        if normal < 12:
            continue
        depth = max(3, width // 3)
        for start, stop in circuits._runs(relief < 0.34 * normal):
            length = stop - start
            if (
                length < 3
                or not 0.08 < length * pixel_um < 2.0
                or start < depth
                or stop + depth > len(a)
            ):
                continue
            before = body[start - depth : start]
            after = body[stop : stop + depth]
            floor = np.median(body[start:stop], axis=0)
            near = np.median(edge[start:stop])
            delta = np.minimum(before.mean(0), after.mean(0)) - floor
            coverage = np.mean(
                (delta > 0.45 * normal) & (abs(floor - near) < max(9, 0.35 * normal))
            )
            if coverage < 0.85:
                continue
            # Reject line dropouts shared with a neighbouring wire.
            neighbors = []
            for i, j in lanes:
                if i == left:
                    continue
                cross = a[start:stop, i:j].mean()
                neighbors.append(cross - bg)
            if np.median(neighbors) < 0.45 * normal:
                continue
            # Both local ends should be at least as bright as intact wire.
            end_relief = min(
                relief[start - depth : start].max(), relief[stop : stop + depth].max()
            )
            if end_relief < 0.91 * normal:
                continue
            score = 0.6 * coverage + 0.4 * min(1, end_relief / (1.5 * normal))
            results.append(
                Candidate(
                    float((left + right - 1) / 2),
                    float((start + stop - 1) / 2),
                    float(score),
                    "full M4 interruption across a textured wire",
                )
            )
    return sorted(results, key=lambda q: -q.score)


def propose(gray, pixel_um, task) -> list[Candidate]:
    if task == "open_track":
        sites = _lane_breaks(gray, pixel_um)
        if sites:
            return sites
    return circuits.propose(gray, pixel_um, task)


def verify(gray, pixel_um, task, x, y) -> dict:
    if task == "open_track":
        if not np.isfinite([x, y]).all():
            raise ValueError("Expected finite pixel coordinates")
        for z in _lane_breaks(gray, pixel_um):
            if math.hypot(z.x - x, z.y - y) <= max(3, 0.035 * min(gray.shape)):
                return dict(x=z.x, y=z.y, accepted=True, score=z.score, reason=z.reason)
    return circuits.verify(gray, pixel_um, task, x, y)
