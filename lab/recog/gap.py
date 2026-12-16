"""A particle smaller than the gap, in a gap between comb fingers, without a reference frame.

The fingers of the soimems comb run straight for more than 100 um, so along a finger or a gap the image
does not change except at the finger tips, which are step edges. A running median along the finger direction
keeps both (a median keeps a step edge) and removes anything shorter than half its length, so
frame minus median shows a small particle and nothing of the layout. Requires the scan to be levelled
(fingers along image rows or columns).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from .core import Candidate, as_float, destreak, native_step, stage_delta


def _run_length(mask: np.ndarray, axis: int) -> np.ndarray:
    """For every True pixel, the length of the run of True it belongs to along ``axis``."""
    m = np.moveaxis(mask, axis, 0)
    c = np.cumsum(m, axis=0)
    up = c - np.maximum.accumulate(np.where(~m, c, 0), axis=0)
    r = m[::-1]
    c2 = np.cumsum(r, axis=0)
    down = (c2 - np.maximum.accumulate(np.where(~r, c2, 0), axis=0))[::-1]
    return np.moveaxis(np.where(m, up + down - 1, 0), 0, axis)


def finger_axis(a: np.ndarray) -> int:
    """1 when the fingers run along image rows, 0 along columns: the direction along which the image changes less."""
    s = ndi.uniform_filter(a, 3)
    gx = float(np.mean(np.abs(s[:, 4:] - s[:, :-4])))
    gy = float(np.mean(np.abs(s[4:, :] - s[:-4, :])))
    return 1 if gx <= gy else 0


def gap_mask(base: np.ndarray, pixel_m: float, axis: int, max_gap_m: float = 14.0e-6,
             min_gap_m: float = 1.2e-6, min_along_m: float = 15.0e-6) -> np.ndarray | None:
    """Pixels of a gap between fingers: darker than the brightest structure found within ``max_gap_m`` on
    each side across the fingers, by more than half the finger-to-gap contrast of the frame. No global
    grey level is used, so a gold bar in the frame or the darker floor of a narrow gap does not matter;
    the open cavity beside the comb has no finger on one side and is excluded. The frame border counts
    as a finger. Dark lines narrower than ``min_gap_m`` (the outline of a gold bar) are not gaps, and
    neither are isolated dark areas shorter than ``min_along_m`` along the fingers (the etch holes of the
    proof mass, 7 um squares); an area that reaches the frame border is kept."""
    w = max(3, int(round(max_gap_m / pixel_m))) | 1
    ax = 1 - axis                                           # image axis across the fingers
    s = ndi.uniform_filter(base, 3)
    side = []
    for origin in (-(w // 2), w // 2):                      # window of w pixels on one side, then the other
        side.append(ndi.maximum_filter1d(s, w, axis=ax, origin=origin, mode="constant", cval=0.0))
    # The frame border counts as a finger: where the window of one side leaves the frame, that side is
    # taken as bright as the other side. (A border of full white made every finger a gap as soon as both
    # windows left the frame, above about 3400x.)
    pos = np.arange(s.shape[ax]).reshape((-1, 1) if ax == 0 else (1, -1))
    leaves = (pos + w - 1 > s.shape[ax] - 1, pos - w + 1 < 0)   # side 0 looks to higher indices, side 1 to lower
    both = np.maximum(side[0], side[1])
    eff = [np.where(leaves[k], both, side[k]) for k in (0, 1)]
    depth = np.minimum(eff[0], eff[1]) - s
    contrast = float(np.percentile(depth, 99.5))
    if contrast < 0.05:
        return None
    gap = depth > 0.5 * contrast
    gap &= _run_length(gap, ax) * pixel_m >= min_gap_m
    # extent along the fingers of each connected dark area: the gaps of a comb hang together and are long,
    # an etch hole is an island
    lab, n = ndi.label(gap, structure=np.ones((3, 3), bool))
    if n == 0:
        return gap
    keep = np.zeros(n + 1, bool)
    size = gap.shape[axis]
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        a0, a1 = sl[axis].start, sl[axis].stop
        b0, b1 = sl[ax].start, sl[ax].stop
        keep[i] = ((a1 - a0) * pixel_m >= min_along_m or a0 == 0 or a1 == size
                   or b0 == 0 or b1 == gap.shape[ax])
    return keep[lab]


def line_median_residual(frame: np.ndarray, pixel_m: float, axis: int | None = None, length_m: float = 4.0e-6,
                         max_px: int = 81):
    """(residual, base, axis): base is the running median along the fingers (``axis`` 1: along rows),
    residual = frame - base. Structures shorter than half the median length along the fingers stay in the
    residual. The window is ``length_m`` long at every magnification; when that is more than ``max_px``
    pixels, the median is taken on a copy binned along the fingers, so the cost stays bounded. (A window
    cut to 81 pixels is 1.1 um at 9300x and removed a grain of 0.6 um from the residual.)"""
    raw = as_float(frame)
    step = native_step(raw)
    a = destreak(raw, step)
    if axis is None:
        axis = finger_axis(a)
    n_px = max(9, int(round(length_m / pixel_m)))
    b = int(math.ceil(n_px / max_px))
    if b <= 1:
        k = n_px | 1
        base = ndi.median_filter(a, size=(1, k) if axis == 1 else (k, 1), mode="nearest")
    else:
        t = a if axis == 1 else a.T
        n = (t.shape[1] // b) * b
        small = t[:, :n].reshape(t.shape[0], n // b, b).mean(axis=2)
        k = max(9, int(round(n_px / b))) | 1
        med = ndi.median_filter(small, size=(1, k), mode="nearest")
        # back to full size: linear interpolation between the bin centres
        x = np.clip((np.arange(t.shape[1]) - (b - 1) / 2.0) / b, 0, med.shape[1] - 1)
        i0 = np.minimum(x.astype(int), med.shape[1] - 2) if med.shape[1] > 1 else np.zeros(len(x), int)
        f = (x - i0).astype(np.float32)
        base = med[:, i0] * (1 - f) + med[:, np.minimum(i0 + 1, med.shape[1] - 1)] * f
        base = base if axis == 1 else base.T
        base = np.ascontiguousarray(base, dtype=a.dtype)
    # Line-noise streaks (one scan line high) are removed from the residual, not from the frame: a median
    # over three scan lines of the frame moves a streak that lies next to a finger edge onto the line
    # between them, and that looked like a particle at the edge of a gap (seen on frame 033).
    res = raw - base
    res = ndi.median_filter(res, size=(3 * step, 1), mode="nearest") if step == 1 else destreak(res, step)
    return res, base, axis


def _scan_line_glitch(z: np.ndarray, u0: int, v0: int, blob: np.ndarray, sl: tuple) -> bool:
    """True if the peak at (u0, v0) is at most two scan lines high and at least three times as long."""
    uu = np.nonzero(blob.any(axis=0))[0] + sl[1].start
    length = int(uu.max() - uu.min() + 1) if uu.size else 1
    c0, c1 = max(0, int(uu.min()) if uu.size else u0 - 1), min(z.shape[1], (int(uu.max()) if uu.size else u0 + 1) + 1)
    r0, r1 = max(0, v0 - 6), min(z.shape[0], v0 + 7)
    prof = z[r0:r1, c0:c1].mean(axis=1)
    k = v0 - r0
    half = 0.5 * float(prof[k])
    if half <= 0:
        return False
    a = k
    while a > 0 and prof[a - 1] > half:
        a -= 1
    b = k
    while b < len(prof) - 1 and prof[b + 1] > half:
        b += 1
    height = b - a + 1
    return height <= 2 and length >= 3 * height + 2


def comb_context(gap: np.ndarray, u0: int, v0: int, across: int, pixel_m: float, window_m: float = 40.0e-6,
                 min_runs: int = 3, min_span_m: float = 30.0e-6) -> int | None:
    """Number of gap runs met on the line across the fingers through (u0, v0), within ``window_m`` centred on
    it, or None when the frame is narrower than ``min_span_m`` across the fingers (the context cannot be
    judged: zoom and verify frames). A comb shows several gaps in 40 um (two per finger pitch of about 15 um);
    the floor beside a pad or a gold bar shows one or two."""
    line = gap[:, u0] if across == 0 else gap[v0, :]
    if len(line) * pixel_m < min_span_m:
        return None
    pos = v0 if across == 0 else u0
    h = int(round(0.5 * window_m / pixel_m))

    def runs(lo: int, hi: int) -> int:
        seg = line[max(0, lo):max(0, hi)].astype(np.int8)
        return int(seg[0] + np.count_nonzero(np.diff(seg) == 1)) if len(seg) else 0

    n = runs(pos - h, pos + h + 1)
    if n < min_runs:
        # The outermost gap of a comb, or a gap within h of the frame edge, has the comb on one side only:
        # the centred window then holds too few runs (synthetic grains injected into the sandbox frames,
        # 2026-12-16: recall 0 there). Look the full window length to each side as well.
        n = max(n, runs(pos - 2 * h, pos + 1), runs(pos, pos + 2 * h + 1))
    return n


def gap_candidates(frame: np.ndarray, pixel_m: float, size_m: float = 0.5e-6, k_sigma: float = 8.0,
                   max_gap_m: float = 14.0e-6, max_size_m: float = 1.2e-6, sign: str = "pos",
                   axis: int | None = None, max_n: int = 8, min_runs: int = 3) -> list[Candidate]:
    """Small objects in the gaps between fingers, strongest first.

    A gap pixel has brighter structure within ``max_gap_m`` on both sides across the fingers (gap_mask):
    the open cavity beside the comb is excluded.
    The statistic is the residual summed over the gap pixels of a disc of diameter ``size_m``, in units of
    its own spread over the gap pixels. ``sign`` "pos": brighter than the gap, "neg": darker, "both".
    info: snr, size_m (width at half height, from the residual), gap_m (width of the gap at the candidate),
    off_centre (distance of the candidate from the gap centre line, in gap half widths), too_big, n_gaps
    (gap runs within 40 um across the fingers, comb_context).
    A peak with fewer than ``min_runs`` gaps around it is not in a comb (pad corner, floor beside a gold
    bar: the gap-particle rehearsal on sandbox seed 7 answered on such a corner at SNR 14.6) and is dropped;
    in frames narrower than 30 um across the fingers the context is not judged.
    """
    res, base, axis = line_median_residual(frame, pixel_m, axis)
    gap = gap_mask(base, pixel_m, axis, max_gap_m)
    if gap is None:
        return []
    across = 1 - axis                                       # image axis across the fingers
    if gap.mean() < 0.01:
        return []
    r_px = max(1.0, 0.5 * size_m / pixel_m)
    yy, xx = np.mgrid[-int(math.ceil(r_px)):int(math.ceil(r_px)) + 1, -int(math.ceil(r_px)):int(math.ceil(r_px)) + 1]
    disc = (xx ** 2 + yy ** 2 <= r_px ** 2 + 0.5).astype(np.float32)
    z = res if sign == "pos" else (-res if sign == "neg" else np.abs(res))
    # The statistic uses gap pixels only (sum over the disc divided by the root of their number): the
    # fingers are brighter and noisier, and a particle that touches a finger is found by its part in the gap.
    g = gap.astype(np.float32)
    num = ndi.correlate(z.astype(np.float32) * g, disc, mode="nearest")
    cnt = ndi.correlate(g, disc, mode="nearest")
    stat = np.where(cnt >= 0.4 * disc.sum(), num / np.sqrt(np.maximum(cnt, 1.0)), 0.0)
    vals = stat[gap]
    med = float(np.median(vals))
    spread = 1.4826 * float(np.median(np.abs(vals - med))) + 1e-6
    snr = (stat - med) / spread
    win = int(2 * math.ceil(r_px) + 3) | 1
    # Only gap pixels compete: a particle that touches a finger has its strongest pixel on the finger side,
    # and the strongest of its gap pixels is then the candidate (found on an injected particle).
    sg = np.where(gap, snr, -np.inf)
    peak = gap & (sg > k_sigma) & (sg == ndi.maximum_filter(sg, size=win))
    m = int(math.ceil(r_px)) + 3                           # the frame border: the filters have no neighbours there
    peak[:m] = False
    peak[-m:] = False
    peak[:, :m] = False
    peak[:, -m:] = False
    vs, us = np.nonzero(peak)
    out: list[Candidate] = []
    for i in np.argsort(-snr[vs, us]):
        u0, v0 = int(us[i]), int(vs[i])
        if any(abs(c.u - u0) < win and abs(c.v - v0) < win for c in out):
            continue
        # centre and size from the residual around the peak
        h2 = int(max(4, round(1.5e-6 / pixel_m)))
        sl = (slice(max(0, v0 - h2), v0 + h2 + 1), slice(max(0, u0 - h2), u0 + h2 + 1))
        patch = ndi.uniform_filter(z[sl], 3)
        top = float(patch[v0 - sl[0].start, u0 - sl[1].start])
        lab, _ = ndi.label(patch > 0.5 * top)
        blob = lab == lab[v0 - sl[0].start, u0 - sl[1].start]
        wgt = np.where(blob, patch, 0.0)
        vv, uu = np.nonzero(blob)
        cu = float((wgt[vv, uu] * uu).sum() / wgt[vv, uu].sum()) + sl[1].start
        cv = float((wgt[vv, uu] * vv).sum() / wgt[vv, uu].sum()) + sl[0].start
        size = 2.0 * math.sqrt(blob.sum() / math.pi) * pixel_m
        # Scan-line glitches one or two lines high survive the median over three lines (two adjacent lines,
        # found in request 03 on soimems, SNR 11 and 15). A grain is round: reject a peak whose height across
        # the scan lines is at most two lines while it is much longer along them.
        if _scan_line_glitch(z, u0, v0, blob, sl):
            continue
        n_gaps = comb_context(gap, u0, v0, across, pixel_m, min_runs=min_runs)
        if n_gaps is not None and n_gaps < min_runs:
            continue
        # position in the gap
        line = gap[:, u0] if across == 0 else gap[v0, :]
        pos = v0 if across == 0 else u0
        a0 = pos
        while a0 > 0 and line[a0 - 1]:
            a0 -= 1
        a1 = pos
        while a1 < len(line) - 1 and line[a1 + 1]:
            a1 += 1
        width = (a1 - a0 + 1) * pixel_m
        off = abs((cv if across == 0 else cu) - 0.5 * (a0 + a1)) / max(1.0, 0.5 * (a1 - a0 + 1))
        dx, dy = stage_delta(cu, cv, pixel_m)
        s = float(snr[v0, u0])
        out.append(Candidate(cu, cv, dx, dy, size, 1.0 - math.exp(-s / 8.0), "gap_particle",
                             {"snr": s, "size_m": size, "gap_m": width, "off_centre": float(off),
                              "too_big": bool(size > max_size_m), "axis": axis, "n_gaps": n_gaps}))
        if len(out) >= max_n:
            break
    out.sort(key=lambda c: (c.info["too_big"], -c.info["snr"]))
    return out
