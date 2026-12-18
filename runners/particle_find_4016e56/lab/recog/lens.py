"""Square patch inside the metalens (hunt-patch-etched, hunt-patch-unetched), without a reference frame.

At a magnification that shows the whole lens (100x to 200x) the pillars are not resolved: the lens is a
disc of one grey level with faint concentric zones, and a patch without pillars is a square of another
level inside it. The zones are circular about the lens centre, so the median over each radius is taken
as the background; what remains is searched for compact areas of one sign. The square test area of the
chip lies outside the lens and is never a candidate.

Seen on two real overview frames of a team member (practice runs): lens diameter 334 and 352 um at the half level, a
flat film square of 22.8 um inside it, test area of about 60 um beside it.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from .core import Candidate, as_float, destreak, native_step, stage_delta
from .square import remove_row_offsets


def find_lens(a: np.ndarray, pixel_m: float, min_d_m: float = 150e-6, max_d_m: float = 700e-6):
    """(u, v, radius) in pixels of the lens: the roundest area of one grey level with a diameter between
    ``min_d_m`` and ``max_d_m`` that does not touch the frame border, or None. ``a`` is a frame as it comes
    from the instrument (any type as_float takes)."""
    if min(a.shape) * pixel_m < min_d_m:
        return None                                         # the field is smaller than a lens
    a = as_float(a)
    a = remove_row_offsets(destreak(a, native_step(a)))     # bright scan lines of a charging chip split the disc
    b = max(1, int(round(2.5e-6 / pixel_m)))                # work at about 2.5 um per pixel
    H, W = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    g = a[:H, :W].reshape(H // b, b, W // b, b).mean(axis=(1, 3)) if b > 1 else a
    g = ndi.gaussian_filter(g, 1.5)
    p = pixel_m * b
    best = None
    for sign in (1, -1):
        for q in range(40, 99, 3):
            t = float(np.percentile(g, q if sign > 0 else 100 - q))
            m = ndi.binary_fill_holes(ndi.binary_opening((g - t) * sign > 0, iterations=2))
            lab, n = ndi.label(m)
            if n == 0 or n > 400:
                continue
            for i, sl in enumerate(ndi.find_objects(lab), 1):
                h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
                d = 0.5 * (h + w)
                if not (min_d_m <= d * p <= max_d_m) or sl[0].start == 0 or sl[1].start == 0 \
                        or sl[0].stop == g.shape[0] or sl[1].stop == g.shape[1]:
                    continue
                area = float((lab[sl] == i).sum())
                err = abs(area / (h * w) - math.pi / 4) + abs(h - w) / d      # 0 for a disc
                if err < 0.08 and (best is None or err < best[0]):
                    cy, cx = ndi.center_of_mass(lab[sl] == i)
                    best = (err, ((sl[1].start + cx + 0.5) * b - 0.5, (sl[0].start + cy + 0.5) * b - 0.5,
                                  math.sqrt(area / math.pi) * b))
    if best is None:
        return None
    # radius and centre at the half level between the lens and the chip around it: the first pass takes
    # whichever threshold gives the roundest area, and its area changes with that threshold
    u, v, R = best[1]
    vv, uu = np.mgrid[0:g.shape[0], 0:g.shape[1]]
    r = np.hypot((uu + 0.5) * b - 0.5 - u, (vv + 0.5) * b - 0.5 - v)
    ring = (r > 1.15 * R) & (r < 1.4 * R)
    if ring.sum() < 20:
        return best[1]
    inner, outer = float(np.median(g[r < 0.7 * R])), float(np.median(g[ring]))
    if abs(inner - outer) < 1e-4:
        return best[1]
    m = ndi.binary_fill_holes(((g - 0.5 * (inner + outer)) * (1 if inner > outer else -1) > 0) & (r < 1.4 * R))
    lab, _ = ndi.label(m)
    k = lab[int(np.clip(round((v + 0.5) / b - 0.5), 0, g.shape[0] - 1)), int(np.clip(round((u + 0.5) / b - 0.5), 0, g.shape[1] - 1))]
    if k == 0:
        return best[1]
    cy, cx = ndi.center_of_mass(lab == k)
    return (cx + 0.5) * b - 0.5, (cy + 0.5) * b - 0.5, math.sqrt(float((lab == k).sum()) / math.pi) * b


def lens_patch_candidates(frame: np.ndarray, pixel_m: float, k_sigma: float = 6.0, min_side_m: float = 4e-6,
                          max_side_m: float = 80e-6, lens: tuple[float, float, float] | None = None,
                          max_n: int = 5) -> list[Candidate]:
    """Compact areas inside the lens whose level differs from the rest of their radius, strongest first.

    info: snr (largest box mean of the residual in units of its own spread over the lens, over a ladder of
    box sizes), sign (+1: brighter), level (mean residual), side_m (square root of the area above half that
    level), square (the area fills its bounding box and the box is about as wide as high), box_m (box
    size of the largest answer), r_m (distance from the lens centre), lens (u, v, radius in pixels).
    Squares come first. A patch closer to the lens centre than about a third of its side is weakened,
    because it is then part of the median of its own radius.
    """
    raw = as_float(frame)
    a = remove_row_offsets(destreak(raw, native_step(raw)))
    if lens is None:
        lens = find_lens(raw, pixel_m)
    if lens is None:
        return []
    cu, cv, R = lens
    H, W = a.shape
    vv, uu = np.mgrid[0:H, 0:W]
    r = np.hypot(uu - cu, vv - cv)
    inside = r < 0.94 * R
    rb = np.where(inside, r.astype(np.int32), -1)
    prof = np.asarray(ndi.median(a, labels=rb, index=np.arange(int(R) + 1)), dtype=np.float32)
    res = np.where(inside, a - prof[np.clip(rb, 0, None)], 0.0).astype(np.float32)
    # box means at a ladder of sizes, each in units of its own spread over the lens: a large patch of low
    # contrast in a noisy frame is found by the large boxes, a small one by the small boxes
    s0 = max(1, int(round(0.5 * min_side_m / pixel_m))) | 1
    sizes = [s0]
    while sizes[-1] * 2 * pixel_m <= max_side_m and sizes[-1] * 2 < 0.8 * R:
        sizes.append((sizes[-1] * 2) | 1)
    cov_all = inside.astype(np.float32)
    zk, sig = [], []
    for b in sizes:
        cover = ndi.uniform_filter(cov_all, b)
        z = ndi.uniform_filter(res, b) / np.maximum(cover, 0.5)
        sel = inside & (cover > 0.9)
        if sel.sum() < 100:
            break
        sg = 1.4826 * float(np.median(np.abs(z[sel] - np.median(z[sel])))) + 1e-6
        zk.append(np.where(sel, z, 0.0))
        sig.append(sg)
    if not zk:
        return []
    out: list[Candidate] = []
    for sign in (1, -1):
        stack = np.stack([sign * z / sg for z, sg in zip(zk, sig)])
        score = stack.max(axis=0)
        which = stack.argmax(axis=0)
        seeds, n = ndi.label(score > k_sigma)
        if n == 0:
            continue
        done = np.zeros(a.shape, bool)
        peaks = ndi.maximum_position(score, seeds, np.arange(1, n + 1))
        for pv, pu in sorted(peaks, key=lambda q: -score[q]):
            if done[pv, pu]:
                continue
            kb = int(which[pv, pu])
            ks = max(0, kb - 1)                             # shape from the box of half the size
            zs = sign * zk[ks]
            level = float(sign * zk[kb][pv, pu])            # mean residual of the patch
            lab, _ = ndi.label(zs > 0.5 * level)
            if lab[pv, pu] == 0:
                continue
            m = lab == lab[pv, pu]
            done |= ndi.binary_dilation(m, iterations=sizes[kb] // 2 + 1)
            sl = ndi.find_objects(m.astype(np.int8))[0]
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            area = float(m.sum())
            side = math.sqrt(area)
            if not (min_side_m <= side * pixel_m <= max_side_m):
                continue
            cy, cx = ndi.center_of_mass(m)
            square = area / (h * w) >= 0.75 and max(h, w) / float(min(h, w)) <= 1.35
            snr = float(score[pv, pu])
            dx, dy = stage_delta(cx, cy, pixel_m)
            out.append(Candidate(float(cx), float(cy), dx, dy, side * pixel_m, min(1.0, snr / (4 * k_sigma)),
                                 "patch", {"snr": snr, "sign": sign, "level": sign * level,
                                           "side_m": side * pixel_m, "square": bool(square),
                                           "box_m": sizes[kb] * pixel_m,
                                           "r_m": float(math.hypot(cx - cu, cy - cv) * pixel_m),
                                           "lens": (float(cu), float(cv), float(R))}))
    out.sort(key=lambda c: (not c.info["square"], -c.info["snr"]))
    return out[:max_n]


def find_test_area(frame: np.ndarray, pixel_m: float, lens: tuple[float, float, float] | None = None,
                   min_side_m: float = 35e-6, max_side_m: float = 100e-6, k_sigma: float = 6.0):
    """The square test area of the chip beside the lens (the place of hunt-cone-angle): a Candidate with
    kind "test_area", or None. It is searched as a square of another grey level between 1.08 and 2.3 lens
    radii from the lens centre; info: snr, sign, side_m, r_m (distance from the lens centre), lens."""
    raw = as_float(frame)
    a = remove_row_offsets(destreak(raw, native_step(raw)))
    if lens is None:
        lens = find_lens(raw, pixel_m)
    if lens is None:
        return None
    cu, cv, R = lens
    H, W = a.shape
    vv, uu = np.mgrid[0:H, 0:W]
    r = np.hypot(uu - cu, vv - cv)
    zone = (r > 1.08 * R) & (r < 2.3 * R)
    if zone.sum() < 1000:
        return None
    b = max(3, int(round(0.6 * min_side_m / pixel_m))) | 1
    big = max(b + 2, int(round(3.0 * max_side_m / pixel_m))) | 1
    cover = ndi.uniform_filter(zone.astype(np.float32), b)
    cover_big = ndi.uniform_filter(zone.astype(np.float32), big)
    az = np.where(zone, a, 0.0).astype(np.float32)
    local = ndi.uniform_filter(az, b) / np.maximum(cover, 0.5)
    around = ndi.uniform_filter(az, big) / np.maximum(cover_big, 0.05)      # level of the chip around it
    sel = zone & (cover > 0.98) & (cover_big > 0.3)
    if sel.sum() < 100:
        return None
    d = np.where(sel, local - around, 0.0)
    sigma = 1.4826 * float(np.median(np.abs(d[sel] - np.median(d[sel])))) + 1e-6
    best = None
    fine = max(3, b // 4) | 1
    af = ndi.uniform_filter(a, fine) - around
    for sign in (1, -1):
        zs = sign * d
        seeds, n = ndi.label(zs > k_sigma * sigma)
        if n == 0:
            continue
        for pv, pu in ndi.maximum_position(zs, seeds, np.arange(1, n + 1)):
            peak = float(zs[pv, pu])
            lab, _ = ndi.label((sign * af > 0.5 * peak) & (r > 1.02 * R))
            if lab[pv, pu] == 0:
                continue
            m = lab == lab[pv, pu]
            sl = ndi.find_objects(m.astype(np.int8))[0]
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            area = float(m.sum())
            side = math.sqrt(area)
            if not (min_side_m <= side * pixel_m <= max_side_m) or area / (h * w) < 0.75 \
                    or max(h, w) / float(min(h, w)) > 1.35:
                continue
            if best is None or peak / sigma > best[0]:
                cy, cx = ndi.center_of_mass(m)
                dx, dy = stage_delta(cx, cy, pixel_m)
                best = (peak / sigma, Candidate(float(cx), float(cy), dx, dy, side * pixel_m, 1.0, "test_area",
                                                {"snr": peak / sigma, "sign": sign, "side_m": side * pixel_m,
                                                 "r_m": float(math.hypot(cx - cu, cy - cv) * pixel_m),
                                                 "lens": (float(cu), float(cv), float(R))}))
    return None if best is None else best[1]
