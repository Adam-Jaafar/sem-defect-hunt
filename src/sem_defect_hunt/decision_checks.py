"""Image checks used before an answer is called verified (owner: Jie). No microscope calls in this file.

There is no absolute number for "sharp": edge energy depends on the pattern. Three comparisons do work:
  * five pictures of one place with edges in both directions give the rest of the blur in um (optics_error);
  * the same place at three values of one control, focus or a stigmator (peak_verdict);
  * different places with the SAME pattern at one focus value (edge_energy, for wires or pillar arrays).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


# Weakest edge energy that counts as a signal. The weakest real frame has 2.6e-5; a slow brightness ramp has less than 2e-8. Without this
# guard three constant frames were called sharp: energy and noise are both 0 there, and every comparison with 0 went the wrong way.
MIN_EDGE = 1e-7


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
        if max(low, mid, high) < max(MIN_EDGE, 0.05 * total, 2 * e[1, 2]):
            continue                                             # no edges in this direction
        judged += 1
        if max(low, high) > 1.04 * mid:
            return "blurred", judged
        flat += min(low, high) > 0.97 * mid
    return ("flat" if not judged or flat == judged else "sharp"), judged


BLUR_PER_UM = 0.0054                        # blur radius per distance from focus, sandbox focus series of 15 December


@dataclass(frozen=True)
class Optics:
    """What is left to correct, as distances from focus [um], and the blur radius that this gives."""

    focus_um: float
    split_um: float                         # half the distance between the foci of vertical and horizontal edges
    diagonal_um: float                      # the same for the diagonal directions
    blur_um: float                          # infinite when a trial setting was so much better that nothing can be calculated
    directions: int                         # 2: everything was measured. 1: the split is unknown. 0: no edges, nothing is known
    far: str = ""                           # when blur_um is infinite: "defocus" or "astigmatism", what the trial settings say
    side: int = 0                           # far "defocus": +1 or -1, where the focus lies


def _offset(low: float, mid: float, high: float) -> tuple[float, float] | None:
    """Edge energy falls like exp(-c z^2). Returns (distance from the peak in trial steps, c in 1/steps^2), None without a peak."""
    if min(low, mid, high) <= 0:
        return None
    a, b, c = math.log(low), math.log(mid), math.log(high)
    bend = 2 * b - a - c
    return None if bend < 0.02 else ((c - a) / (2 * bend), bend / 2)


SHARP, DEFOCUS, ASTIGMATISM, NO_SIGNAL, UNKNOWN = "sharp", "defocus", "astigmatism", "no_signal", "unknown"


def _edges(frames: list) -> tuple[list, np.ndarray]:
    """Edge directions that can be judged in these frames, and their energies [frame, direction]."""
    e = np.array(frames)
    best = e[:, :2].max()
    return [k for k in (0, 1) if e[:, k].max() >= max(MIN_EDGE, 0.05 * best, 2 * e[:, 2].max())], e[:, :2]


def far_off(centre: np.ndarray, focus: tuple, sigma: float = 4.5) -> Optics:
    """The trial focus values were much better than the setting. Plain defocus: vertical and horizontal edges both want the same side.
    Astigmatism: they want opposite sides, or one is in focus while the other is far away."""
    use, e = _edges([edge_energy(f, sigma) for f in (centre, *focus)])
    if not use:
        return Optics(math.nan, math.nan, math.nan, math.inf, 0)
    want = [0 if max(e[1, k], e[2, k]) < 1.04 * e[0, k] else (1 if e[2, k] > e[1, k] else -1) for k in use]
    same = len(set(want)) == 1
    return Optics(math.nan, math.nan, math.nan, math.inf, len(use), DEFOCUS if same and want[0] else ASTIGMATISM, want[0] if same else 0)


def diagnose(o: Optics | None, max_blur_um: float) -> str:
    """Why is the picture not good enough, or is it?

    sharp        the beam is fine. If nothing was found here, there is nothing here: go to the next region
    defocus      moving the focus is enough: do that
    astigmatism  no focus value helps, the stigmators have to be corrected: calibrate
    no_signal    no edges at the place of the check, so nothing can be said about the beam
    unknown      not checked, or edges in one direction only
    """
    if o is None:
        return UNKNOWN
    if o.directions == 0:
        return NO_SIGNAL
    if math.isinf(o.blur_um):
        return o.far or ASTIGMATISM
    if BLUR_PER_UM * math.hypot(o.split_um, o.diagonal_um) > max_blur_um:
        return ASTIGMATISM
    if o.blur_um > max_blur_um:
        return DEFOCUS
    return SHARP if o.directions == 2 else UNKNOWN


def optics_error(centre: np.ndarray, focus: tuple, stig: tuple, step_um: float, sigma: float = 4.5) -> Optics:
    """focus, stig: the pictures with the focus and with stigY below and above the centre setting. step_um: the focus step.

    The vertical edges have their peak at focus + split, the horizontal ones at focus - split. How far stigY moves the beam is not
    known beforehand; the curvature of the focus curve gives the scale. In 450 simulated cases the error was about 0.005 um. On the
    real sandbox series it finds the two foci at 50 and 121 um from any start between 82 and 102 um."""
    mid, f0, f1, s0, s1 = (edge_energy(f, sigma) for f in (centre, *focus, *stig))
    use, _ = _edges([mid, f0, f1, s0, s1])
    z, d = [], []
    for k in use:
        q = _offset(f0[k], mid[k], f1[k])
        if q is None or abs(q[0]) > 1.2:                         # too far away: the curve is no longer simple there
            return far_off(centre, focus, sigma)
        z.append(q[0] * step_um)
        c = q[1] / step_um**2                                    # per um^2
        p = _offset(s0[k], mid[k], s1[k])
        if p is not None:
            d.append(p[0] * math.sqrt(p[1] / c))
        elif max(s0[k], s1[k]) > 1.04 * mid[k]:
            return Optics(math.nan, math.nan, math.nan, math.inf, len(use), ASTIGMATISM)
    if not z:
        return Optics(math.nan, math.nan, math.nan, math.inf, 0)
    mean, split = (z[0] + z[-1]) / 2, (z[0] - z[-1]) / 2
    diagonal = sum(d) / len(d) if d else 0.0
    return Optics(mean, split, diagonal, BLUR_PER_UM * math.sqrt(mean**2 + split**2 + diagonal**2), len(z))
