"""Propose a closer M4 scan on a unique, isolated loss of wire contrast."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from ..v7 import track_retry, wires
from ..v7.wires import windows as windows


def valley(a, p):
    if not 0.07 < p < 0.19:
        return None
    profile = np.median(a, axis=0)
    lo, hi = np.percentile(profile, [5, 95])
    if hi - lo < 22:
        return None
    lanes = [
        (i, j)
        for i, j in wires._runs(profile > lo + 0.45 * (hi - lo))
        if 0.46 <= (j - i) * p <= 1.5
    ]
    if len(lanes) < 5:
        return None
    signals = np.stack([np.mean(a[:, i:j], axis=1) for i, j in lanes])
    residual = uniform_filter1d(signals, 31, axis=1) - uniform_filter1d(
        signals, 3, axis=1
    )
    residual[:, :20] = residual[:, -20:] = 0
    hits = []
    for k, (left, right) in enumerate(lanes[1:-1], 1):
        if not all(
            0.2 < (q * p) < 1.5
            for q in (left - lanes[k - 1][1], lanes[k + 1][0] - right)
        ):
            continue
        y = int(residual[k].argmax())
        z = residual[k, y]
        if (
            z < max(12.0, 0.27 * (hi - lo), 5.2 * np.std(residual[k]))
            or max(residual[k - 1, y], residual[k + 1, y]) > 0.42 * z
        ):
            continue
        hits.append(((left + right - 1) * 0.5, float(y)))
    return hits[0] if len(hits) == 1 else None


def detect(gray, pixel_um, task):
    r = track_retry.detect(gray, pixel_um, task)
    if task != "open_track" or r.get("accepted") or r.get("refine"):
        return r
    if 0.010 < pixel_um < 0.032 and gray is not None and gray.dtype == np.uint8:
        inv = track_retry.detect(255 - gray, pixel_um, task)
        if inv.get("accepted"):
            inv["reason"] = "Inverted wire contrast. " + inv["reason"]
            return inv
    pair = terminations(gray, pixel_um)
    if pair is not None:
        return dict(
            accepted=True,
            x=pair[0],
            y=pair[1],
            reason="Finite discontinuity with two transverse ends and unaffected neighboring conductors",
        )
    point = valley(gray, pixel_um)
    if point is None:
        return r
    return dict(
        accepted=False,
        refine=True,
        x=point[0],
        y=point[1],
        reason="Isolated drop on one conductor. Inspect at higher resolution.",
    )


def terminations(gray, p):
    """Detect paired transverse ends on a close-up even when wire polarity reverses.

    Suppress vertical texture by referencing the same columns above and below.
    Remove scan-line fluctuations with the median of the surrounding conductors.
    Require a bounded region, two ends of opposite contrast to the gap, and
    longitudinal structure in both flanks. Never use a survey here.
    """
    if not 0.010 < p < 0.032:
        return None
    h, w = gray.shape
    d = round(2.5 / p)
    a = gray[:, w // 2 - d : w // 2 + d].astype(float)
    a -= np.median(a, axis=0)
    a -= np.median(a, axis=1)[:, None]
    smooth = uniform_filter1d(
        uniform_filter1d(a, max(3, round(0.11 / p)), axis=0),
        max(3, round(0.48 / p)),
        axis=1,
    )
    b = round(1.25 / p)
    zone = smooth[h // 2 - b : h // 2 + b, d - b : d + b]
    sd = max(1.0, 1.4826 * np.median(abs(smooth)))
    for sign in (1, -1):
        best = sign * zone
        iy, ix = np.unravel_index(best.argmax(), best.shape)
        x, y = int(ix + d - b), int(iy + h // 2 - b)
        g = sign * smooth
        peak = g[y, x]
        if peak < max(5.0, 3.8 * sd):
            continue
        col = g[:, x]
        limits = next(
            ((l, r) for l, r in wires._runs(col > 0.42 * peak) if l <= y < r), None
        )
        if not limits:
            continue
        l, r = limits
        if not 0.12 < (r - l) * p < 1.3:
            continue
        y = (l + r - 1) // 2
        flank = round(0.29 / p)
        st = max(g[l - flank : l, x].min(), g[r : r + flank, x].min())
        if st > -max(3.0, 0.25 * peak):
            shoulders = [
                gray[i:j, x + w // 2 - d - 4 : x + w // 2 - d + 5].mean()
                for i, j in ((l - flank, l), (r, r + flank))
            ]
            interior = gray[l:r, x + w // 2 - d - 4 : x + w // 2 - d + 5].mean()
            if (
                peak < 6 * sd
                or min(sign * (interior - level) for level in shoulders) < 0.66 * peak
            ):
                continue
        # A wire-wide interruption should have a single finite transverse span.
        v = g[l:r].mean(0)
        span = next(
            ((i, j) for i, j in wires._runs(v > 0.33 * peak) if i <= x < j), None
        )
        if not span or not 0.37 < (span[1] - span[0]) * p < 1.55:
            continue
        xmid = sum(span) // 2
        if abs(xmid - x) * p > 0.35:
            continue
        if min(xmid, len(v) - 1 - xmid) < round(1.6 / p):
            continue
        if (
            max(abs(v[xmid - round(1.6 / p)]), abs(v[xmid + round(1.6 / p)]))
            > 0.50 * peak
        ):
            continue
        return (float(xmid + w // 2 - d), float(y))
    return None
