"""Defects of a parallel-wire grating without a reference frame: break in a wire, bridge across a gap.

The wires of the asic stepped window run straight through the whole frame, so every pixel has many
defect-free neighbours of its own wire (or gap) along the wire direction. The frame is compared with its own
mean along that direction. The noise of a pixel is independent of the pixels that form its reference, so a
frame without a defect gives no candidate above the threshold apart from chance, and no atlas of the
specimen is needed. Requires the scan to be levelled (wires along image rows or columns within about half
a wire width over the averaging length).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .core import Candidate, as_float, destreak, native_step, stage_delta


@dataclass
class Grating:
    axis: int             # 0: wires run along image columns (vertical wires); 1: along rows
    pitch_px: float
    wire_px: float        # width of the bright wire
    gap_px: float
    is_wire: np.ndarray   # per position across the wires: True on a wire, False in a gap, edges excluded
    is_gap: np.ndarray
    contrast: float       # wire level minus gap level
    along: np.ndarray | None = None   # per position along the wires: True where the wires exist (set by grating_residual)


def describe_grating(frame: np.ndarray, min_contrast: float = 0.08) -> Grating | None:
    """Direction, pitch and wire / gap positions of the grating that fills the frame; None if there is none."""
    a = as_float(frame)
    a = destreak(a, native_step(a))
    # direction: the median along the wires keeps the wire / gap swing, the median across them is flat
    profs = [np.median(a, axis=ax).astype(np.float64) for ax in (0, 1)]
    swings = [float(np.subtract(*np.percentile(p, [90, 10]))) for p in profs]
    axis = 0 if swings[0] >= swings[1] else 1      # 0: vertical wires (the profile runs along x)
    prof = profs[axis]
    lo, hi = np.percentile(prof, [10, 90])
    if hi - lo < min_contrast:
        return None
    p = prof - prof.mean()
    n = 1 << 15
    spec = np.abs(np.fft.rfft(p * np.hanning(p.size), n))
    fq = np.fft.rfftfreq(n, 1.0)
    spec[fq < 3.0 / p.size] = 0.0
    k = int(np.argmax(spec))
    # the fundamental may be weaker than its second harmonic (bright wire edges): accept half the frequency
    # if it carries a comparable peak
    k2 = int(round(k / 2))
    w = max(2, k // 20)
    if k2 > 3 and spec[k2 - w:k2 + w + 1].max() > 0.5 * spec[k]:
        k = k2 - w + int(np.argmax(spec[k2 - w:k2 + w + 1]))
    pitch = 1.0 / fq[k]
    thr = 0.5 * (lo + hi)
    bright = ndi.uniform_filter1d(prof, max(1, int(round(pitch / 16)))) > thr
    edge = max(1, int(round(0.08 * pitch)))
    # where the grating is: the profile swings by at least half the contrast within one pitch; half a pitch
    # is taken off at each end of that range and at the frame border (a band may not fill the frame)
    w1 = int(round(pitch)) | 1
    swing = ndi.maximum_filter1d(prof, w1) - ndi.minimum_filter1d(prof, w1)
    inside = ndi.binary_erosion(ndi.binary_closing(swing > 0.5 * (hi - lo), iterations=w1), iterations=w1 // 2 + 1,
                                border_value=0)
    is_wire = ndi.binary_erosion(bright, iterations=edge) & inside
    is_gap = ndi.binary_erosion(~bright, iterations=edge) & inside
    if is_wire.sum() < 8 or is_gap.sum() < 8:
        return None
    duty = float(bright[inside].mean())
    return Grating(axis, float(pitch), float(duty * pitch), float((1 - duty) * pitch), is_wire, is_gap, float(hi - lo))


def _along_mean(a: np.ndarray, axis: int, length: int, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is None:
        return ndi.uniform_filter1d(a, length, axis=axis, mode="nearest")
    w = (~mask).astype(np.float32)
    num = ndi.uniform_filter1d(a * w, length, axis=axis, mode="nearest")
    den = ndi.uniform_filter1d(w, length, axis=axis, mode="nearest")
    return num / np.maximum(den, 1e-3)


def grating_residual(frame: np.ndarray, pixel_m: float, g: Grating | None = None, length_m: float = 6.0e-6):
    """(z, grating): z = (frame - its mean along the wires) / noise, per pixel.

    The mean is taken over ``length_m`` along the wire, twice: pixels that deviate by more than 3 sigma in
    the first pass are left out of the second, so a defect does not dilute its own reference. The noise is
    estimated per line across the wires (a wire and a gap have different noise). An offset that is common
    to a whole line across the wires (a band of the scan) is removed.
    """
    a = as_float(frame)
    a = destreak(a, native_step(a))
    g = g or describe_grating(frame)
    if g is None:
        return None, None
    ax = g.axis
    n = int(max(15, round(length_m / pixel_m))) | 1
    # extent of the wires along their own direction: where wire lines are brighter than gap lines
    if ax == 0:
        diff = np.median(a[:, g.is_wire], axis=1) - np.median(a[:, g.is_gap], axis=1)
    else:
        diff = np.median(a[g.is_wire, :], axis=0) - np.median(a[g.is_gap, :], axis=0)
    along = ndi.binary_opening(ndi.uniform_filter1d(diff, 5) > 0.5 * np.median(diff), iterations=3)
    lab, k = ndi.label(along)
    if k > 1:
        along = lab == 1 + int(np.argmax(ndi.sum(along, lab, np.arange(1, k + 1))))
    g.along = along
    off = ~along[:, None] if ax == 0 else ~along[None, :]
    off = np.broadcast_to(off, a.shape)
    r = a - _along_mean(a, ax, n, off)

    def sigma_of(res):
        med = np.median(res, axis=ax, keepdims=True)
        return 1.4826 * np.median(np.abs(res - med), axis=ax, keepdims=True) + 1e-4

    s = sigma_of(r)
    out = np.abs(r) > 3.0 * s
    out = ndi.binary_dilation(out, iterations=1) | off
    r = a - _along_mean(a, ax, n, out)
    # band of the scan: an offset common to one line across the wires, separately for wires and gaps
    for cls in (g.is_wire, g.is_gap):
        if cls.sum() < 8:
            continue
        if ax == 0:
            r[:, cls] -= np.median(r[:, cls], axis=1, keepdims=True)
        else:
            r[cls, :] -= np.median(r[cls, :], axis=0, keepdims=True)
    return r / sigma_of(r), g


def _scratch_flags(across, along, val, strong, pitch_px: float, tol_px: float, max_slope: float = 3.0,
                   min_support: float = 0.0) -> np.ndarray:
    """Which of the peaks ``strong`` lie on a straight row of marks over three or more neighbouring wires.

    A supporting mark may be weaker than the candidate (half the threshold is how the peaks were collected),
    but not weaker than 30 % of it: a strong break with noise peaks next to it is not a scratch. The line may
    make any angle with the wires down to atan(1 / max_slope).

    Each supporting mark must also reach ``min_support`` (the caller passes k_sigma): synthetic breaks injected
    into the sandbox track frames (2026-12-16) showed that at a raw score of about 9, two ordinary noise peaks
    on the neighbouring wires (each above 0.3 x 9 = 2.7) were enough to call half of them scratches.
    """
    across = np.asarray(across, float)
    along = np.asarray(along, float)
    wire = np.round(across / pitch_px).astype(int)
    flags = np.zeros(len(val), bool)
    for i in strong:
        if flags[i]:
            continue
        ok = (val >= max(0.3 * val[i], min_support)) & (np.abs(wire - wire[i]) <= 6) & (wire != wire[i])
        ok &= np.abs(along - along[i]) <= max_slope * pitch_px * np.abs(wire - wire[i]) + tol_px
        idx = np.nonzero(ok)[0]
        best = None
        for j in idx:                                        # line through i and j
            slope = (along[j] - along[i]) / (across[j] - across[i])
            d = np.abs(along[idx] - along[i] - slope * (across[idx] - across[i])) / math.hypot(1.0, slope)
            on = idx[d <= tol_px]
            wires = np.unique(np.concatenate([wire[on], [wire[i]]]))
            # neighbouring: a run of at least three wires that contains this one, one missing wire allowed
            run = [wire[i]]
            for step in (1, -1):
                w, miss = wire[i], 0
                while True:
                    w += step
                    if w in wires:
                        run.append(w)
                        miss = 0
                    elif miss == 0 and (w + step) in wires:
                        miss = 1
                    else:
                        break
            if len(run) >= 3 and (best is None or len(run) > best[0]):
                best = (len(run), on[np.isin(wire[on], run)])
        if best is not None:
            flags[i] = True
            flags[best[1]] = True
    return flags


def _two_line_glitch(zz: np.ndarray, u: float, v: float, half_w: int, half_l: int = 4) -> bool:
    """True when the mark at (u, v) is at most two scan lines high: a line-noise glitch that two adjacent
    scan lines carry survives the median over three lines. Measured on the residual (wire pattern removed),
    averaged over the columns u - half_w .. u + half_w."""
    c0, c1 = max(0, int(round(u)) - half_w), min(zz.shape[1], int(round(u)) + half_w + 1)
    v0 = int(round(v))
    r0, r1 = max(0, v0 - half_l - 6), min(zz.shape[0], v0 + half_l + 7)
    if r1 - r0 < 5 or c1 <= c0:
        return False
    prof = zz[r0:r1, c0:c1].mean(axis=1)
    k0 = max(0, v0 - r0 - half_l)                       # the box filter places the peak up to L/2 off the mark
    k = k0 + int(np.argmax(prof[k0:v0 - r0 + half_l + 1]))
    half = 0.5 * float(prof[k])
    if half <= 0:
        return False
    a, b = k, k
    while a > 0 and prof[a - 1] > half:
        a -= 1
    while b < len(prof) - 1 and prof[b + 1] > half:
        b += 1
    return b - a + 1 <= 2


def grating_candidates(frame: np.ndarray, pixel_m: float, kind: str, length_m: float = 0.4e-6,
                       k_sigma: float = 6.0, g: Grating | None = None, max_n: int = 8,
                       along_m: float = 6.0e-6) -> list[Candidate]:
    """``kind`` "break": a wire is dark over its whole width for about ``length_m`` along the wire.
    ``kind`` "bridge": a gap is bright over its whole width for about ``length_m``.

    The score is the mean of z over a box (wire or gap width x length), times the square root of the number
    of pixels: a matched filter for a defect of that size, in units of its own noise. Candidates above
    ``k_sigma``, strongest first. info: snr, across_px (extent across the wires), spans (fraction of the
    wire or gap width that is affected: a break or a bridge is near 1, a speck is not).

    For "break", info["scratch"] is true when the candidate is one of a row of dark marks on three or more
    neighbouring wires along one straight line: a scratch crosses the wires, a break sits on one. Candidates
    that are not on a scratch come first.
    """
    z, g = grating_residual(frame, pixel_m, g, along_m)
    if z is None:
        return []
    cls = g.is_wire if kind == "break" else g.is_gap
    sign = -1.0 if kind == "break" else 1.0
    width = g.wire_px if kind == "break" else g.gap_px
    core = max(2, int(round(0.84 * width)))                # the classes were eroded by 8 % of the pitch
    L = max(2, int(round(length_m / pixel_m)))
    ax = g.axis
    zz = sign * z
    if ax == 0:
        zz = np.where(cls[None, :], zz, 0.0)
    else:
        zz = np.where(cls[:, None], zz, 0.0)
    size = (L, core) if ax == 0 else (core, L)
    box = ndi.uniform_filter(zz.astype(np.float32), size, mode="constant") * math.sqrt(L * core)
    # The noise of neighbouring pixels is not independent (measured: the nominal estimate is 2.6 to 3.2
    # times too small), so the box statistic is scaled by its own spread over the frame.
    live = np.broadcast_to(cls[None, :] if ax == 0 else cls[:, None], box.shape)
    spread = 1.4826 * float(np.median(np.abs(box[live] - np.median(box[live])))) + 1e-6
    box = box / max(spread, 1.0)
    peak = (box == ndi.maximum_filter(box, size=(2 * L + 1, int(g.pitch_px) | 1) if ax == 0 else (int(g.pitch_px) | 1, 2 * L + 1))) & (box > 0.5 * k_sigma)
    m = max(L, 4)                                          # the ends of the wires
    ok_along = ndi.binary_erosion(g.along, iterations=m, border_value=0)
    peak &= ok_along[:, None] if ax == 0 else ok_along[None, :]
    vs, us = np.nonzero(peak)
    keep = []                                              # one peak per mark: equal neighbours are both maxima
    for i in np.argsort(-box[vs, us])[:800]:
        da = np.abs((us if ax == 0 else vs)[keep] - (us if ax == 0 else vs)[i])
        dl = np.abs((vs if ax == 0 else us)[keep] - (vs if ax == 0 else us)[i])
        if not np.any((da < 0.5 * g.pitch_px) & (dl <= L)):
            keep.append(i)
        if len(keep) >= 400:
            break
    keep = np.asarray(keep, int)
    vs, us = vs[keep], us[keep]
    val = box[vs, us]
    strong = np.nonzero(val > k_sigma)[0]
    on_scratch = _scratch_flags(us if ax == 0 else vs, vs if ax == 0 else us, val, strong, g.pitch_px,
                                max(2.0, 0.3e-6 / pixel_m), min_support=k_sigma) if kind == "break" else np.zeros(len(val), bool)
    order = sorted(strong, key=lambda i: (bool(on_scratch[i]), -val[i]))[:4 * max_n]
    out = []
    for i in order:
        u, v = float(us[i]), float(vs[i])
        # Request 03 (asic, three seeds): every false bridge above 8 (six frames, up to 18.4) was a bright
        # glitch on one or two scan lines lying in a gap. A break or a bridge spans the wire or gap width
        # (vertical wires) or is a particle of about 1 um (horizontal wires): more than two lines high.
        if _two_line_glitch(zz, u, v, L + 2, L // 2 + 1):
            continue
        # fraction of the width whose mean over the defect length is beyond 2 sigma / sqrt(L)
        if ax == 0:
            lo, hi = int(max(0, u - width)), int(min(z.shape[1], u + width + 1))
            strip = zz[int(max(0, v - L // 2)):int(v + L // 2 + 1), lo:hi].mean(axis=0)
            members = cls[lo:hi]
        else:
            lo, hi = int(max(0, v - width)), int(min(z.shape[0], v + width + 1))
            strip = zz[lo:hi, int(max(0, u - L // 2)):int(u + L // 2 + 1)].mean(axis=1)
            members = cls[lo:hi]
        hit = (strip > 2.0 / math.sqrt(L)) & members
        spans = float(hit.sum() / max(1, min(core, int(members.sum()))))
        dx, dy = stage_delta(u, v, pixel_m)
        out.append(Candidate(u, v, dx, dy, width * pixel_m, 1.0 - math.exp(-float(box[vs[i], us[i]]) / 8.0), kind,
                             {"snr": float(box[vs[i], us[i]]), "spans": min(spans, 1.0), "pitch_m": g.pitch_px * pixel_m,
                              "wire_m": g.wire_px * pixel_m, "gap_m": g.gap_px * pixel_m,
                              "scratch": bool(on_scratch[i])}))
        if len(out) >= max_n:
            break
    return out
