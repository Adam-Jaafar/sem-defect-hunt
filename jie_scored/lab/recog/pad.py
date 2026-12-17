"""Narrow crack in a gold contact pad (hunt-pad-crack), without a reference frame.

A gold pad is the brightest material of the backscattered electron image, flat and uniform, so its own
median is the reference. A crack is a thin line; one pixel of it is far below the noise at survey
magnification (a pad pixel has 11 % noise at 1 us dwell), but the signal adds up along the line. The pad
interior is therefore filtered with straight line kernels in a set of directions; the response is put in
units of its own spread over the pad, so that correlated noise does not raise the false rate.
A dust grain answers equally in every direction and is rejected by that; the line-noise streaks of the
scan (one scan line high) are removed by a median over three scan lines before the filter.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

from .core import Candidate, as_float, destreak, native_step, stage_delta


def pad_mask(a: np.ndarray, pixel_m: float | None = None, min_side_m: float = 12.0e-6,
             margin_m: float = 1.5e-6, smooth_m: float = 1.0e-6, min_level: float = 0.5) -> np.ndarray:
    """Interior of large bright regions (gold), ``margin_m`` away from their edge (at least 3 pixels).

    The regions are taken from the frame smoothed over ``smooth_m`` (at least 2 pixels), so that a crack
    narrower than about 1 um stays inside its pad at any magnification. A frame without two levels lies
    wholly inside one material, as a frame at the verify magnification inside a pad does. It is one region
    when its level is at least ``min_level`` of full scale (gold is 0.83 at contrast 60 and brightness 11,
    the surface beside the pads 0.27), and no region otherwise; the margin is then kept from the frame
    border only. The same level is asked for when the darker part is less than a fifth of the frame.
    """
    if pixel_m is None:
        min_area_px, erode_px, s = 4000, 6, 2.0
    else:
        min_area_px = max(200, int((min_side_m / pixel_m) ** 2))
        erode_px = max(3, int(round(margin_m / pixel_m)))
        s = max(2.0, smooth_m / pixel_m)
    k = max(1, int(s // 4))                       # smooth a binned copy: the cost does not grow with s
    if k > 1:
        H, W = (a.shape[0] // k) * k, (a.shape[1] // k) * k
        small = a[:H, :W].reshape(H // k, k, W // k, k).mean(axis=(1, 3))
        g = ndi.zoom(ndi.gaussian_filter(small, s / k), k, order=1)
        g = np.pad(g, ((0, a.shape[0] - g.shape[0]), (0, a.shape[1] - g.shape[1])), mode="edge")
    else:
        g = ndi.gaussian_filter(a, s)
    lo, lo20, hi = (float(v) for v in np.percentile(g, [0.2, 20, 99.5]))
    two_levels = max(0.05, 0.35 * hi)             # gold against the surface beside it is 0.67 of hi
    if hi - lo20 >= 0.05:
        lo = lo20                                 # the surroundings fill a fifth of the frame or more
    elif hi < min_level:
        return np.zeros(a.shape, bool)            # no gold in the frame
    if hi - lo < two_levels and hi - lo20 < 0.05:
        keep = np.ones(a.shape, bool)             # gold over the whole frame
    else:
        m = ndi.binary_fill_holes(g > lo + 0.55 * (hi - lo))
        m = ndi.binary_opening(m, iterations=2)
        lab, n = ndi.label(m)
        if n == 0:
            return np.zeros(a.shape, bool)
        sizes = ndi.sum(m, lab, np.arange(1, n + 1))
        min_area_px = min(min_area_px, int(0.25 * a.size))   # a pad larger than the frame is cut by it
        keep = np.isin(lab, 1 + np.nonzero(sizes >= min_area_px)[0])
    return ndi.binary_erosion(keep, iterations=erode_px)


def _line_kernel(length_px: float, theta: float) -> np.ndarray:
    """Anti-aliased straight line of the given length, direction ``theta`` (radians from +u towards +v), unit energy."""
    h = int(math.ceil(length_px / 2)) + 1
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float32)
    t = xx * math.cos(theta) + yy * math.sin(theta)
    q = -xx * math.sin(theta) + yy * math.cos(theta)
    k = np.clip(1.0 - np.abs(q), 0, 1) * np.clip(length_px / 2 + 0.5 - np.abs(t), 0, 1)
    return (k / math.sqrt(float((k * k).sum()))).astype(np.float32)


def _scan_line_dash(a: np.ndarray, u: float, v: float, angle: float, length_px: float, level: float,
                    sign: str) -> bool:
    """True for a line within 15 degrees of the scan lines, at most two lines high and at most 80 pixels long."""
    if abs(math.sin(angle)) > 0.26 or length_px > 80:
        return False
    half_l = max(2, int(round(0.5 * length_px)))
    c0, c1 = max(0, int(round(u)) - half_l), min(a.shape[1], int(round(u)) + half_l + 1)
    v0 = int(round(v))
    r0, r1 = max(0, v0 - 6), min(a.shape[0], v0 + 7)
    if c1 - c0 < 2 or r1 - r0 < 5:
        return False
    prof = (level - a[r0:r1, c0:c1].mean(axis=1)) * (1.0 if sign != "pos" else -1.0)
    k = int(np.argmax(prof[max(0, v0 - r0 - 2):v0 - r0 + 3])) + max(0, v0 - r0 - 2)
    half = 0.5 * float(prof[k])
    if half <= 0:
        return False
    i0 = k
    while i0 > 0 and prof[i0 - 1] > half:
        i0 -= 1
    i1 = k
    while i1 < len(prof) - 1 and prof[i1 + 1] > half:
        i1 += 1
    return (i1 - i0 + 1) <= 2


def find_pad_crack(frame: np.ndarray, pixel_m: float, min_length_m: float = 3.0e-6, k_sigma: float = 7.0,
                   sign: str = "neg", n_angles: int = 12, pad: np.ndarray | None = None,
                   max_n: int = 6) -> list[Candidate]:
    """Cracks in the gold pads of the frame, strongest first.

    ``sign`` "neg": darker than the gold (backscattered electron image), "pos": brighter.
    Each candidate is the middle of the line (half-way between its two ends). info: snr (line filter
    response in units of its own spread over the pad), length_m, angle_rad (direction of the line, image
    axes), anisotropy (1: a line, 0: the same response in every direction, as a grain gives),
    is_line (anisotropy above 0.4 and length above ``min_length_m``), cut (an end is at the pad edge or at
    the frame border: the middle is then not known).
    Candidates with is_line come first.
    """
    raw = as_float(frame)
    step = native_step(raw)
    a = destreak(raw, step)
    inner_all = pad_mask(a, pixel_m) if pad is None else pad
    if inner_all.sum() < 200:
        return []
    # work on a binned copy when the kernel would be long: the cost of the filter bank stays bounded
    lk_full = max(7.0, min_length_m / pixel_m)
    b = max(1, int(math.ceil(lk_full / 24.0)))
    out: list[Candidate] = []
    lab, n = ndi.label(inner_all)
    thetas = [math.pi * i / n_angles for i in range(n_angles)]
    for idx, sl in enumerate(ndi.find_objects(lab), 1):
        inner = lab[sl] == idx
        if inner.sum() < 200:
            continue
        crop = a[sl]
        level = float(np.median(crop[inner]))
        sigma = 1.4826 * float(np.median(np.abs(crop[inner] - level))) + 1e-6
        z = np.where(inner, (level - crop) / sigma, 0.0).astype(np.float32)
        if sign == "pos":
            z = -z
        zb, mb = z, inner
        if b > 1:
            H, W = (z.shape[0] // b) * b, (z.shape[1] // b) * b
            if H < 4 * b or W < 4 * b:
                continue
            zb = z[:H, :W].reshape(H // b, b, W // b, b).mean(axis=(1, 3)) * b       # unit noise again if white
            mb = inner[:H, :W].reshape(H // b, b, W // b, b).mean(axis=(1, 3)) > 0.99
        lk = lk_full / b
        # two kernel lengths: the short one finds a short crack, the long one (3 times) adds up more of a
        # long, thin one. Each is put in units of its own spread, then the larger answer is kept.
        resp = None
        resp_s = None                                      # short kernel only: used to find the two ends
        for mult in (1.0, 3.0):
            if mult > 1.0 and lk * mult > 0.6 * min(zb.shape):
                continue
            rr = np.stack([fftconvolve(zb, _line_kernel(lk * mult, th)[::-1, ::-1], mode="same") for th in thetas])
            vals = rr[:, mb]
            spread = 1.4826 * float(np.median(np.abs(vals - np.median(vals)))) + 1e-6
            rr = rr / max(spread, 1.0)
            if resp is None:
                resp_s = rr
            resp = rr if resp is None else np.maximum(resp, rr)
        best = resp.max(axis=0)
        arg = resp.argmax(axis=0)
        r = int(max(3, round(lk)))
        peak = mb & (best > k_sigma) & (best == ndi.maximum_filter(best, size=2 * r + 1))
        vs, us = np.nonzero(peak)
        taken = np.zeros(best.shape, bool)
        for i in np.argsort(-best[vs, us]):
            v0, u0 = int(vs[i]), int(us[i])
            if taken[v0, u0]:
                continue
            k = int(arg[v0, u0])
            th = thetas[k]
            s = float(best[v0, u0])
            perp = float(resp[(k + n_angles // 2) % n_angles, v0, u0])
            aniso = float(np.clip(1.0 - max(perp, 0.0) / s, 0.0, 1.0))
            near = [(k + d) % n_angles for d in range(-(n_angles // 6), n_angles // 6 + 1)]
            # The two ends, from the short kernel sampled along the line through the peak: its response is
            # flat along the crack and falls linearly over one kernel length at each end, so it passes
            # half of the flat level exactly at the end of the crack.
            rs = resp_s[near].max(axis=0)
            lat = int(max(2, round(0.6e-6 / (pixel_m * b))))
            rs = ndi.maximum_filter(rs, size=2 * lat + 1)   # a crack is not perfectly straight
            # direction and a point of the line: principal axis of the pixels joined to the peak whose response
            # is above 45 % of it (the filter directions are 15 degrees apart, too coarse for a long crack)
            ridge = resp[near].max(axis=0) > 0.45 * s
            cl, _ = ndi.label(ridge, structure=np.ones((3, 3), bool))
            pv, pu = np.nonzero(cl == cl[v0, u0])
            ct, st, uc, vc = math.cos(th), math.sin(th), float(u0), float(v0)
            if len(pu) >= 5:
                w = resp[near].max(axis=0)[pv, pu]
                uc, vc = float(np.average(pu, weights=w)), float(np.average(pv, weights=w))
                cov = np.cov(np.vstack([pu - uc, pv - vc]), aweights=w) + np.eye(2) * 1e-6
                ev, evec = np.linalg.eigh(cov)
                if ev[1] > 4.0 * ev[0]:
                    ct, st = float(evec[0, 1]), float(evec[1, 1])
            T = int(math.hypot(*rs.shape))
            ts = np.arange(-T, T + 1)
            uu = np.rint(uc + ts * ct).astype(int)
            vv = np.rint(vc + ts * st).astype(int)
            ok = (uu >= 0) & (uu < rs.shape[1]) & (vv >= 0) & (vv < rs.shape[0])
            prof = np.where(ok, rs[np.clip(vv, 0, rs.shape[0] - 1), np.clip(uu, 0, rs.shape[1] - 1)], 0.0)
            inside = ok & mb[np.clip(vv, 0, rs.shape[0] - 1), np.clip(uu, 0, rs.shape[1] - 1)]
            prof = ndi.uniform_filter1d(prof, max(3, int(round(lk / 3)) | 1))
            c0 = T                                          # index of the peak
            flat = float(np.median(prof[max(0, c0 - int(lk / 2)):c0 + int(lk / 2) + 1]))
            below = prof < 0.5 * flat
            i1 = c0
            while i1 < 2 * T and not (below[i1] and below[min(2 * T, i1 + 1)]):
                i1 += 1
            i0 = c0
            while i0 > 0 and not (below[i0] and below[max(0, i0 - 1)]):
                i0 -= 1
            t0, t1 = float(ts[i0]), float(ts[i1])
            length = max(0.0, t1 - t0)
            mid_u = uc + 0.5 * (t0 + t1) * ct
            mid_v = vc + 0.5 * (t0 + t1) * st
            # an end that lies at the edge of the pad interior or of the frame: the crack may go on
            cut = bool(not inside[min(2 * T, i1 + 2)] or not inside[max(0, i0 - 2)])
            ax = (ct, st)
            comp = np.zeros(best.shape, bool)
            sel = ok & (ts >= t0) & (ts <= t1)
            comp[vv[sel], uu[sel]] = True
            taken |= ndi.binary_dilation(comp, iterations=r)
            U = (mid_u + 0.5) * b - 0.5 + sl[1].start
            V = (mid_v + 0.5) * b - 0.5 + sl[0].start
            length_m = length * b * pixel_m
            is_line = bool(aniso > 0.4 and length_m >= min_length_m)
            # Scan-line glitches (one or two lines high, 5 to 60 pixels long, along the scan lines) survive
            # the median over three lines when two adjacent lines carry one. The pad-crack rehearsal on
            # sandbox seed 7 fell back to such a dash (SNR 5.7, 5.2 um). Rejected: along the scan lines, at
            # most two lines high, at most 80 pixels long (two offset lines of 60), measured on the frame
            # before the median (the median leaves a weak two-line residue whose direction is 12 degrees off).
            if _scan_line_dash(raw, float(U), float(V), math.atan2(ax[1], ax[0]), length * b, level, sign):
                continue
            dx, dy = stage_delta(U, V, pixel_m)
            out.append(Candidate(float(U), float(V), dx, dy, length_m,
                                 (1.0 - math.exp(-s / 8.0)) * (1.0 if is_line else 0.3), "crack",
                                 {"snr": s, "length_m": length_m, "angle_rad": float(math.atan2(ax[1], ax[0])),
                                  "anisotropy": aniso, "is_line": is_line, "cut": bool(cut)}))
    out.sort(key=lambda c: (not c.info["is_line"], -c.info["snr"]))
    return out[:max_n]
