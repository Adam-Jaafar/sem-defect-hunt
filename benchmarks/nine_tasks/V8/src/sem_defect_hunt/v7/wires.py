"""Trace the ASIC wiring window in calibrated, unrotated ETD survey frames.

A bright step edge bounds alternating transverse and longitudinal wire bands.
Estimate their positions from the measured profiles instead of using a die map.
Search scans must retain 1024 columns to resolve narrow M4 gaps.
"""

import math

import cv2
import numpy as np

from ..v5.policy import stage
from ..v6 import highres

TASKS = ("open_track", "short_circuit")


def _runs(mask):
    pairs = np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)
    return [(int(i), int(j)) for i, j in pairs]


def _bands(frame):
    """Find a finite vertical step and two separated, parallel conductor groups."""
    a = frame["gray"].astype(np.float32)
    pitch = frame["pixel_um"]
    smooth = cv2.blur(a, (1, max(5, round(27 / pitch)) | 1))
    offset = max(2, round(7 / pitch))
    edge = smooth - 0.5 * (
        np.roll(smooth, offset, axis=1) + np.roll(smooth, -offset, axis=1)
    )
    edge[:, :offset] = edge[:, -offset:] = 0
    best = None
    for cut in (25, 17, 11):
        stripes = cv2.connectedComponentsWithStats((edge > cut).astype(np.uint8))[2][1:]
        for x, y, w, h, n in stripes:
            x, y, w, h = map(int, (x, y, w, h))
            if not 290 < h * pitch < 500 or w > 5 or n < 0.86 * h:
                continue
            if y < 2 or y + h > len(a) - 2:
                continue
            # Average along the wire axis. Longitudinal stripes survive while
            # transverse ones have low contrast in this projection.
            inset = h // 12
            patch = a[y + inset : y + h - inset, x : x + round(0.70 * h)]
            if patch.shape[1] < 0.48 * h:
                continue
            profile = patch.mean(axis=0)
            k = max(3, round(0.037 * h))
            energy = np.convolve(abs(np.diff(profile)), np.ones(k) / k, "same")
            peaks = [
                (i, j)
                for i, j in _runs(energy > 9)
                if i > 0.04 * h and 0.052 * h < j - i < 0.20 * h
            ]
            for (i, j), (l, r) in zip(peaks, peaks[1:]):
                if not 0.055 * h < l - j < 0.21 * h:
                    continue
                strength = np.median(edge[y + inset : y + h - inset, x])
                first, second = energy[i:j].mean(), energy[l:r].mean()
                score = float(strength + first + second)
                cx_m4 = x + (l + r - 1) / 2
                cx_m3 = x + (j + l - 1) / 2
                cy = y + (h - 1) / 2
                m4, sy = stage(frame, cx_m4, cy)
                m3, _ = stage(frame, cx_m3, cy)
                result = (score, m4, m3, sy, h * pitch)
                if best is None or score > best[0]:
                    best = result
        if best:
            break
    if best:
        return best
    # Defocus or contrast inversion can suppress the step edge. Detect the
    # two stripe groups independently by directional energy in this case.
    longitudinal = cv2.blur(a, (1, max(5, round(57 / pitch)) | 1))
    texture = cv2.blur(abs(np.diff(longitudinal, axis=1)), (9, 21))
    for threshold in (8.0, 5.0):
        boxes = cv2.connectedComponentsWithStats(
            (texture > threshold).astype(np.uint8)
        )[2][1:]
        bands = [
            (x + (w - 1) / 2, y + (h - 1) / 2, h, n)
            for x, y, w, h, n in boxes
            if 290 < h * pitch < 510 and 30 < w * pitch < 88 and n > 0.48 * h * w
        ]
        for x1, y1, h1, n1 in bands:
            for x2, y2, h2, n2 in bands:
                if not (70 < (x2 - x1) * pitch < 125 and abs(y2 - y1) * pitch < 35):
                    continue
                cy = 0.5 * (y1 + y2)
                m4, sy = stage(frame, x2, cy)
                m3, _ = stage(frame, 0.5 * (x1 + x2), cy)
                # The energy kernel expands the ends by several rows.
                span = 0.5 * (h1 + h2) * pitch - (18 if threshold == 8 else 35)
                guess = (float((n1 + n2) / 160), m4, m3, sy, span)
                if best is None or guess[0] > best[0]:
                    best = guess
        if best:
            break
    return best


def windows(surveys, task):
    """Return ordered detail centres, covering a measured lane with overlap."""
    if task not in TASKS:
        raise ValueError("Unsupported wire task")
    evidence = [z for f in surveys if (z := _bands(f)) is not None]
    if not evidence:
        return []
    _, x4, x3, y, span = max(evidence)
    aligned = [
        e
        for e in evidence
        if abs(e[1] - x4) < 15 and abs(e[2] - x3) < 15 and abs(e[3] - y) < 18
    ]
    # A single field normally spans both adjoining strips. Keeping the same
    # frame list for both tasks allows safe reuse on an unchanged specimen.
    m4, m3, y, span = np.median(np.asarray(aligned)[:, 1:], axis=0)
    x = (m4 + m3) * 0.5 if abs(m4 - m3) < 56 else (m4 if task == "open_track" else m3)
    return sweep(x, y, span)


def sweep(x, y, span):
    """Cover a measured M3/M4 band with overlapping fields."""
    if abs(x) > 600:
        return []
    width = 122.0
    height = width * 0.75
    count = max(1, math.ceil((span + 4) / (height - 6)))
    centers = np.linspace(
        y - (span + 4 - height) / 2, y + (span + 4 - height) / 2, count
    )
    # Middle first, then distant ends and the remaining overlap intervals.
    order = [count // 2, 0, count - 1, *range(count)]
    return [
        (float(x), float(centers[i]), width)
        for i in dict.fromkeys(order)
        if abs(centers[i]) <= 600
    ]


def _gap_hint(a, p):
    """Recover weak interruptions between two intact vertical wire segments."""
    profile = np.median(a[::4], axis=0)
    low, high = np.percentile(profile, [12, 84])
    if high - low < 12:
        return None
    best = None
    for left, right in _runs(profile > low + 0.57 * (high - low)):
        width = right - left
        if not (0.32 < width * p < 2.0 and width >= 4):
            continue
        margin = max(2, width // 3)
        if left < margin or right + margin > a.shape[1]:
            continue
        center = a[:, left + 1 : right - 1].mean(1)
        side = 0.5 * (
            a[:, left - margin : left].mean(1) + a[:, right : right + margin].mean(1)
        )
        relief = center - side
        base = np.median(relief)
        if base < 19:
            continue
        # A true gap depresses all columns in a wire without depressing both
        # neighboring valleys. Use a fresh field before accepting a weak hint.
        for i, j in _runs(relief < 0.44 * base):
            if not (
                2 <= j - i and 0.12 < (j - i) * p < 1.4 and min(i, len(a) - j) >= width
            ):
                continue
            top, bottom = a[i - width : i, left:right], a[j : j + width, left:right]
            delta = np.minimum(top.mean(0), bottom.mean(0)) - a[i:j, left:right].mean(0)
            support = np.mean(delta > 0.40 * base)
            if support < 0.72:
                continue
            score = support * np.median(delta) / base
            if best is None or score > best[0]:
                best = (score, (left + right - 1) / 2, (i + j - 1) / 2)
    return best


def _thin_gap(a, p):
    """A single dark raster row is a reason to zoom, never a final answer.

    Require two bright terminations, simultaneous darkening across the lane,
    and intact neighbouring wires. This suppresses whole-row scan artefacts.
    """
    if p < 0.07:
        return None
    profile = np.median(a[::3], axis=0)
    low, high = np.percentile(profile, [12, 84])
    if high - low < 17:
        return None
    best = None
    for left, right in _runs(profile > low + 0.53 * (high - low)):
        w = right - left
        if not (
            6 <= w and 0.35 < w * p < 2.0 and min(left, a.shape[1] - right) > 2 * w
        ):
            continue
        lane = a[:, left:right].astype(np.float32)
        signal = lane.mean(1)
        typical = np.median(signal)
        relief = typical - low
        if relief < 24:
            continue
        for y in np.flatnonzero(signal < low + 0.27 * relief):
            if min(y, len(a) - 1 - y) < w:
                continue
            support = np.mean(lane[y] < low + 0.45 * relief)
            if support < 0.88:
                continue
            ends = min(signal[y - w : y - 1].max(), signal[y + 2 : y + w + 1].max())
            adjacent = a[y, np.r_[left - 2 * w : left - w, right + w : right + 2 * w]]
            if ends < typical + 0.10 * relief or adjacent.mean() < low + 0.35 * relief:
                continue
            score = support * (ends - signal[y]) / relief
            if best is None or score > best[0]:
                best = score, (left + right - 1) / 2, y
    return best


def _bridge_hint(a, p):
    """Look for a bright compact rim within a horizontal track pattern."""
    local = cv2.blur(a, (max(9, round(4 / p)) | 1, 1))
    residual = a - local
    threshold = max(24.0, float(np.percentile(residual[::2, ::2], 99.9)))
    best = None
    for x, y, w, h, n in cv2.connectedComponentsWithStats(
        (residual > threshold).astype(np.uint8)
    )[2][1:]:
        x, y, w, h = map(int, (x, y, w, h))
        if not (
            0.55 < max(w, h) * p < 3.4
            and min(w, h) > 0.56 * max(w, h)
            and n > 0.15 * w * h
            and min(x, y, a.shape[1] - x - w, len(a) - y - h) >= 2
        ):
            continue
        lo, hi = max(0, y - h), min(len(a), y + 2 * h)
        across = local[lo:hi, x : x + w].mean(1)
        if np.ptp(across) < 16:
            continue
        score = float(residual[y : y + h, x : x + w].max()) * n / (w * h)
        if best is None or score > best[0]:
            best = score, x + (w - 1) / 2, y + (h - 1) / 2
    return best


def detect(gray, pixel_um, task):
    """Accept strong task geometry or request a tighter follow-up at a weak site."""
    if task not in TASKS:
        raise ValueError("Unsupported wire task")
    a = np.asarray(gray)
    if a.dtype == np.uint16:
        a = (a >> 8).astype(np.uint8)
    p = float(pixel_um)
    proposals = highres.propose(a, p, task)
    if proposals:
        z = proposals[0]
        check = highres.verify(a, p, task, z.x, z.y)
        if check["accepted"]:
            return check
        if p > 0.06:
            return {**check, "refine": True}
    if p > 0.06:
        image = cv2.GaussianBlur(a.astype(np.float32), (3, 3), 0.65)
        hint = (_gap_hint if task == "open_track" else _bridge_hint)(image, p)
        if hint is None and task == "open_track":
            hint = _thin_gap(a, p)
        if hint:
            return dict(
                accepted=False,
                x=float(hint[1]),
                y=float(hint[2]),
                refine=True,
                reason="incomplete wire geometry, inspect at finer pitch",
            )
    return dict(
        accepted=False,
        x=(a.shape[1] - 1) / 2,
        y=(a.shape[0] - 1) / 2,
        reason="no isolated full wire break or two-contact particle",
    )
