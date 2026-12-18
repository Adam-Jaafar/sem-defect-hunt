"""Where are the combs of soimems?  Stage boxes of the finger regions, found in one levelled overview.

    find_combs(overview, pixel_m, centre_xy_m, srot=0.0) -> list[CombBox]   (largest first)

The layout of soimems moves with the seed (request 03: the comb columns at X +211 um on seed 7 and at
X -211 um on seed 11 hold no fingers; the comb of seed 11 ends before Y +78 um). The grain of
hunt-gap-particle lies on the floor between two fingers, so the survey has to cover the fingers of this
seed and nothing else.

A comb is a field of parallel fingers: across the fingers the grey level oscillates with the finger pitch (about
8.5 um), along them it hardly changes. The energy of the second derivative at a scale of 2.5 um is averaged over a
window of 24 um, across and along the fingers; a comb pixel has much energy across and little along. This survives the
blur of an overview at the start focus as long as the fingers still show as stripes (request 06, seeds 731 and 7; on
seed 11 they are blurred away and the result is []). Both finger directions are tried. The comb regions are the large
parts of the mask; the springs (few long beams) are dropped by their shape; each box is padded by ``pad_m``.

The frame must be levelled like the survey frames (srot = -rot, tilt 0): the box corners are converted to
stage coordinates with the same ``stage_delta`` as every survey candidate. ``srot`` is recorded only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .core import as_float, destreak, native_step, stage_delta


@dataclass
class CombBox:
    x0: float           # stage coordinates [m]
    x1: float
    y0: float
    y1: float
    confidence: float   # 0 to 1
    axis: int           # 1: fingers along image rows, 0: along columns
    info: dict[str, Any] = field(default_factory=dict)


# (scale of the second derivative, averaging window, closing across the fingers) [m], tried in this order until one
# gives a box. The first suits a finger pitch of about 8.5 um (sandbox seeds 731, 7, 11); the second resolves a pitch of
# about 6 um at 150x; the third collects sparse finger pairs about 20 um apart (public simulator, engine mode).
PASSES = ((2.5e-6, 24e-6, 16e-6), (1.2e-6, 16e-6, 12e-6), (4.0e-6, 48e-6, 30e-6))


def comb_mask(frame: np.ndarray, pixel_m: float, window_m: float = 24.0e-6, scale_m: float = 2.5e-6,
              min_rel: float = 0.15, min_ratio: float = 3.0, axis: int | None = None,
              close_m: float = 16.0e-6) -> tuple[np.ndarray, int, dict]:
    """(mask, axis, info): pixels inside a field of parallel fingers, and the finger direction (``axis`` forces it:
    1 fingers along image rows, 0 along columns; default: the axis with the larger mask).

    Measure: energy of the second derivative at the scale ``scale_m`` (matched to the finger pitch of about 8.5 um:
    at 1.2 um the noise of a defocused overview swamps the soft stripes), across and along the
    fingers, averaged over a window of ``window_m``. A comb pixel has much energy across the fingers (at least
    ``min_rel`` of the 99.5th percentile of that energy over the frame) and ``min_ratio`` times less along them. The
    measure keeps working on a defocused overview, where the fingers are soft stripes (request 06: the overview at the
    start focus of a session); the proof mass with its square holes has energy along both axes and drops out."""
    raw = as_float(frame)
    a = destreak(raw, native_step(raw))
    sig = max(1.0, scale_m / pixel_m)
    dvv = ndi.gaussian_filter(a, sig, order=(2, 0))     # across rows: fingers along image rows
    duu = ndi.gaussian_filter(a, sig, order=(0, 2))
    win = max(5, int(round(window_m / pixel_m)))
    e_v = ndi.uniform_filter(dvv * dvv, win, mode="constant")
    e_u = ndi.uniform_filter(duu * duu, win, mode="constant")
    top = float(np.percentile(np.maximum(e_v, e_u), 99.5)) + 1e-30
    out, best = None, None
    for ax, across, along in ((1, e_v, e_u), (0, e_u, e_v)):
        if axis is not None and ax != axis:
            continue
        m = (across >= min_rel * top) & (across >= min_ratio * along)
        score = float(m.mean())
        if best is None or score > best:
            best, out = score, (m, ax)
    m, axis = out
    thr = min_rel * top
    # join the rows of one comb: close over 16 um (about one finger pitch) across the fingers, 3 um along
    ka = max(3, int(round(close_m / pixel_m))) | 1
    kl = max(3, int(round(3e-6 / pixel_m))) | 1
    st = np.ones((ka, kl) if axis == 1 else (kl, ka), bool)
    m = ndi.binary_closing(np.pad(m, ka), structure=st)[ka:-ka, ka:-ka]
    m = ndi.binary_opening(m, iterations=max(1, int(round(2e-6 / pixel_m))))
    return m, axis, {"thr": thr, "win_px": win, "fraction": float(m.mean())}


def _boxes(m: np.ndarray, axis: int, info: dict, pixel_m: float, centre_xy_m: tuple[float, float], srot: float,
           min_across_m: float, min_along_m: float, pad_m: float, min_shape: float) -> list[CombBox]:
    lab, n = ndi.label(m)
    boxes = []                                   # [u0, u1, v0, v1, mask pixels]
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == i
        along = (sl[1].stop - sl[1].start) if axis == 1 else (sl[0].stop - sl[0].start)
        if along * pixel_m >= min_along_m:
            boxes.append([sl[1].start, sl[1].stop, sl[0].start, sl[0].stop, int(comp.sum())])
    # join parts of one column: their extents along the fingers overlap by at least half the shorter one
    merged = True
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                A, B = boxes[i], boxes[j]
                if axis == 1:
                    ov = min(A[1], B[1]) - max(A[0], B[0]); la = min(A[1] - A[0], B[1] - B[0])
                    gap = max(A[2], B[2]) - min(A[3], B[3])
                else:
                    ov = min(A[3], B[3]) - max(A[2], B[2]); la = min(A[3] - A[2], B[3] - B[2])
                    gap = max(A[0], B[0]) - min(A[1], B[1])
                if ov >= 0.5 * la and gap * pixel_m <= 30e-6:
                    boxes[i] = [min(A[0], B[0]), max(A[1], B[1]), min(A[2], B[2]), max(A[3], B[3]), A[4] + B[4]]
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    out: list[CombBox] = []
    across_of = lambda B: (B[3] - B[2]) if axis == 1 else (B[1] - B[0])
    along_of = lambda B: (B[1] - B[0]) if axis == 1 else (B[3] - B[2])
    top = max((across_of(B) for B in boxes), default=0)
    for B in boxes:
        u0i, u1i, v0i, v1i, npx = B
        across, along = across_of(B), along_of(B)
        # the springs above and below the proof mass also carry parallel beams, but few and long: their part spans
        # less than half as far across the beams as a comb does, and less across than along (a comb: 1.7 to 2.3 times
        # more across than along on seeds 731, 7 and 11; a spring: 0.55)
        if across * pixel_m < min_across_m or across < 0.5 * top or across < min_shape * along:
            continue
        fill = npx / float((u1i - u0i) * (v1i - v0i))
        # the energy window loses half its length at the first and last finger: pad across the fingers by half the
        # window plus pad_m, along them by pad_m
        pa = (0.5 * info["win_px"] * pixel_m + pad_m) / pixel_m
        pl = pad_m / pixel_m
        pu, pv = (pl, pa) if axis == 1 else (pa, pl)
        u0, u1 = u0i - 0.5 - pu, u1i - 0.5 + pu
        v0, v1 = v0i - 0.5 - pv, v1i - 0.5 + pv
        corners = [stage_delta(u, v, pixel_m) for u in (u0, u1) for v in (v0, v1)]
        xs = [centre_xy_m[0] + c[0] for c in corners]
        ys = [centre_xy_m[1] + c[1] for c in corners]
        conf = float(np.clip(fill / 0.6, 0.0, 1.0) * np.clip(across * pixel_m / 100e-6, 0.0, 1.0))
        out.append(CombBox(min(xs), max(xs), min(ys), max(ys), conf, axis,
                           {"box_px": (float(u0), float(u1), float(v0), float(v1)), "fill": float(fill),
                            "across_m": float(across * pixel_m), "along_m": float(along * pixel_m), "srot": srot, **info}))
    return out


def find_combs(overview: np.ndarray, pixel_m: float, centre_xy_m: tuple[float, float] = (0.0, 0.0),
               srot: float = 0.0, min_across_m: float = 100.0e-6, min_along_m: float = 25.0e-6, pad_m: float = 4.0e-6,
               max_n: int = 4, min_shape: float = 0.8,
               passes: tuple[tuple[float, float, float], ...] = PASSES) -> list[CombBox]:
    """Stage boxes (metres) of the comb regions in a levelled overview taken with its centre at stage
    ``centre_xy_m``; [] when nothing comb-like and large enough is found.

    Both finger directions are tried; the one whose accepted boxes cover more area wins (on a defocused overview the
    edges of the gold bars can outvote the fingers in the raw mask). A part of the mask counts when it spans at least
    ``min_across_m`` across the fingers (a whole comb spans 160 to 210 um in a 150x to 250x overview; parts smaller
    than 100 um are spring beams or noise) and ``min_along_m`` along them, at least half the largest extent across, and
    at least ``min_shape`` times its extent along. Parts in the same column (overlapping by half along the fingers)
    are joined. Confidence: fraction of the box covered by the mask, and the extent across the fingers against
    100 um.

    Take the overview after the pre-focus: at the start focus of a session the fingers can be blurred away (request 06,
    seed 11), and then the result is [] and the fixed survey grid is the fallback."""
    a = np.asarray(overview)
    if a.ndim != 2 or min(a.shape) * pixel_m < 2 * min_along_m:
        return []
    out: list[CombBox] = []
    for k, (scale_m, window_m, close_m) in enumerate(passes):
        best = -1.0
        for axis in (1, 0):
            m, ax, info = comb_mask(a, pixel_m, window_m, scale_m, axis=axis, close_m=close_m)
            info["pass"] = k
            bs = _boxes(m, ax, info, pixel_m, centre_xy_m, srot, min_across_m, min_along_m, pad_m, min_shape)
            score = sum(b.info["fill"] * b.info["across_m"] * b.info["along_m"] for b in bs)
            if score > best:
                best, out = score, bs
        if out:
            break
    out.sort(key=lambda b: -b.info["across_m"] * b.info["along_m"])
    return out[:max_n]
