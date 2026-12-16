"""Conservative M4 retry for abstentions on textured or blurred wire interiors.

Preserve prior detections and requests for a sharper view. Require simultaneous
loss on both edges and the core, intact shoulders and unaffected neighbours.
"""

import numpy as np

from . import wires
from .wires import windows

__all__ = ["detect", "windows"]


def _paired_ends(a, p):
    # Use the lower shoulder of the transverse profile. A bright-rim threshold
    # can split a wire with a darker interior into two independent stripes.
    profile = np.median(a[::3], axis=0)
    low, high = np.percentile(profile, [10, 80])
    if high - low < 18:
        return
    lanes = [
        (i, j)
        for i, j in wires._runs(profile > low + 0.38 * (high - low))
        if j - i >= 6 and 0.35 <= (j - i) * p <= 2.0
    ]
    for index, (left, right) in enumerate(lanes[1:-1], 1):
        width = right - left
        flank = max(2, width // 5)
        before, after = lanes[index - 1], lanes[index + 1]
        if not all(
            flank <= gap <= 2 * width for gap in (left - before[1], after[0] - right)
        ):
            continue
        lane = a[:, left:right]
        signal = lane.mean(1)
        sides = (
            a[:, left - flank : left].mean(1) + a[:, right : right + flank].mean(1)
        ) / 2
        normal = np.median(signal)
        relief = normal - np.median(sides)
        if relief < 22:
            continue
        for start, stop in wires._runs(signal < normal - 0.52 * relief):
            if min(start, len(a) - stop) < width or (stop - start) * p > 1.4:
                continue
            y = start + int(signal[start:stop].argmin())
            # Use a symmetric band of at least three rows. An isolated scan-line
            # dropout cannot pass the adjacent-row and paired-end tests.
            r = max(1, (stop - start) // 2)
            region = slice(y - r, y + r + 1)
            if (2 * r + 1) * p < 0.10 or signal[y] > normal - 0.65 * relief:
                continue
            if max(signal[y - r], signal[y + r]) > normal - 0.31 * relief:
                continue
            if any(
                a[region, i:j].mean() < normal - 0.4 * relief
                for i, j in (before, after)
            ):
                continue
            upper = lane[y - width : y - r]
            lower = lane[y + r + 1 : y + width + 1]
            if not len(upper) or not len(lower):
                continue
            ends = min(upper.mean(1).max(), lower.mean(1).max())
            if ends < normal + (0.16 if p > 0.06 else 0.06) * relief:
                continue
            # The core can be intrinsically dimmer than the rims. Normalize
            # each third by its own longitudinal contrast against the valleys.
            loss = np.minimum(upper.mean(0), lower.mean(0)) - lane[region].mean(0)
            local = profile[left:right] - np.median(sides)
            ratios = [
                drop.mean() / max(12.0, contrast.mean())
                for drop, contrast in zip(
                    np.array_split(loss, 3), np.array_split(local, 3)
                )
            ]
            if min(ratios) < 0.38:
                continue
            if abs(sides[region].mean() - np.median(sides)) > 0.23 * relief:
                continue
            yield (float((ends - signal[y]) / relief), (left + right - 1) / 2, float(y))


def detect(gray, pixel_um, task):
    result = wires.detect(gray, pixel_um, task)
    if task != "open_track" or result["accepted"] or result.get("refine"):
        return result
    a = (gray >> 8) if gray.dtype == np.uint16 else gray
    best = max(_paired_ends(a, pixel_um), default=None)
    if best is None:
        return result
    _, x, y = best
    return dict(
        accepted=True,
        x=x,
        y=y,
        reason="M4 signal loss across both rims and core between two intact ends",
    )
