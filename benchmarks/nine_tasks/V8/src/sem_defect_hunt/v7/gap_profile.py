"""Optional detail-only gap verification by subtracting the common electrode profile."""

import cv2
import numpy as np
from . import soi
from .soi import windows as windows


def residual(gray, pixel_um):
    """Find one localized excess between two laterally persistent electrode ridges."""
    h, w = gray.shape
    if not 6.7 <= pixel_um * w <= 7.3 or w < 512 or 4 * h != 3 * w:
        return None
    g = cv2.resize(gray.astype(np.float32), (256, 192), interpolation=cv2.INTER_AREA)
    p = pixel_um * w / 256
    g = cv2.GaussianBlur(g, (0, 0), 0.055 / p)
    base = np.median(g, axis=1)
    extra = g - base[:, None]
    # Estimate contrast noise on the two ends of each row.
    ends = np.hstack((extra[:, :32], extra[:, -32:]))
    noise = 1.4826 * np.median(abs(ends))
    floor = max(5.0, 6 * float(noise))
    n, label, stats, _ = cv2.connectedComponentsWithStats(
        (extra > floor).astype(np.uint8)
    )
    found = []
    for i, (x, y, a, b, count) in enumerate(stats[1:], 1):
        if not (
            0.08 < count * p * p < 2.4
            and min(a, b) * p >= 0.18
            and max(a, b) * p <= 3.5
            and count > 0.18 * a * b
        ):
            continue
        if x < 24 or x + a > 232 or y < 10 or y + b > 182:
            continue
        t, u = np.where(label == i)
        val = extra[t, u]
        if val.max() < max(10, 1.9 * floor):
            continue
        weight = np.maximum(val - floor * 0.5, 0)
        cx = float(np.average(u, weights=weight))
        cy = float(np.average(t, weights=weight))
        r = round(cy)
        if not 30 < r < 162:
            continue
        # Both flanks must support two raised edges around the same trough.
        edges = []
        for flank in [g[:, :32], g[:, -32:]]:
            profile = np.median(flank, axis=1)
            lo = profile[:r].argmax()
            hi = r + 1 + profile[r + 1 :].argmax()
            if min(profile[lo], profile[hi]) - profile[r] < 12:
                break
            if min(r - lo, hi - r) * p < 0.4 or abs((hi + lo) * 0.5 - cy) * p > 0.35:
                break
            edges.append((lo, hi))
        if len(edges) != 2 or np.max(np.ptp(edges, axis=0)) * p > 0.2:
            continue
        found.append(((cx + 0.5) * w / 256 - 0.5, (cy + 0.5) * h / 192 - 0.5))
    return found[0] if len(found) == 1 else None


def detect(gray, pixel_um, task):
    answer = soi.detect(gray, pixel_um, task)
    if task != soi.GAP or answer.get("accepted") or answer.get("refine"):
        return answer
    a = gray if gray.dtype == np.uint8 else (gray >> 8).astype(np.uint8)
    location = residual(a, pixel_um)
    if not location:
        return answer
    return dict(
        accepted=True,
        x=location[0],
        y=location[1],
        reason="Single excess above the electrode profile between two supported ridges",
    )
