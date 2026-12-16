"""Image checks used before an answer is called verified (owner: Jie). No microscope calls in this file.

There is no absolute number for "sharp": edge energy depends on the pattern. Two comparisons do work:
  * the same place at three values of one control, focus or a stigmator (peak_verdict);
  * different places with the SAME pattern at one focus value (edge_energy, for wires or pillar arrays).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def edge_energy(frame: np.ndarray, sigma: float = 2.5) -> tuple[float, float, float]:
    """Edge energy along x and along y with the share of pixel noise removed, and that noise share.

    The median over three rows removes the bright and dark flashes of the server, which are exactly one row high.
    """
    a = np.asarray(frame)
    scale = np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0
    a = a.astype(float)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    a = ndimage.median_filter(a / scale, size=(3, 1))
    noise = (np.median(np.abs(np.diff(a, 2, axis=1))) / 0.6745) ** 2 / 6 / (8 * np.pi * sigma**4)
    b = ndimage.gaussian_filter(a, sigma)[8:-8, 8:-8]
    gx, gy = (b[1:-1, 2:] - b[1:-1, :-2]) / 2, (b[2:, 1:-1] - b[:-2, 1:-1]) / 2
    return max(0.0, float((gx**2).mean() - noise)), max(0.0, float((gy**2).mean() - noise)), float(noise)


def peak_verdict(below: np.ndarray, centre: np.ndarray, above: np.ndarray) -> tuple[str, int]:
    """Is the middle one of three control values the sharpest? Returns (verdict, number of edge directions judged).

    sharp    every direction that has edges is sharpest in the middle
    blurred  one direction is clearly sharper at another value. With astigmatism the two directions disagree about the focus.
             On edges in one direction only, trying the focus is not enough: in practice track-crack the best focus still gave
             blurred wires. So the stigmators have to be tried too
    flat     the three frames do not differ, so nothing is proven
    """
    e = np.array([edge_energy(f) for f in (below, centre, above)])
    total, judged, flat = e[1, :2].max(), 0, 0
    for k in (0, 1):
        low, mid, high = e[:, k]
        if max(low, mid, high) < max(0.05 * total, 2 * e[1, 2]):
            continue                                             # no edges in this direction
        judged += 1
        if max(low, high) > 1.04 * mid:
            return "blurred", judged
        flat += min(low, high) > 0.97 * mid
    return ("flat" if not judged or flat == judged else "sharp"), judged
