"""Loose particle (hunt-particle-find, hunt-particle-size) and sub-micrometre gap particle.

Physics used: the target is a gold sphere (the organisers' public example solver says so), so in the
backscattered-electron detector it is a saturated, filled, round disc; lithographic gold (pads, wires)
is as bright but rectangular or elongated; dust specks are much smaller. In the secondary-electron
detector the sphere is a bright rim with a grey interior, so the mask is hole-filled before shape tests.

Diameter definition = the one of the organisers' example: threshold half way between the background
(frame median) and the particle level, area n of the connected region, d = 2 sqrt(n / pi) pixel.
An ellipse fitted to the sub-pixel half-level contour gives a second estimate and a roundness check.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from .core import Blob, Candidate, Measurement, as_float, blobs, destreak, native_step, noise_sigma, stage_delta


def _smooth(frame: np.ndarray) -> tuple[np.ndarray, int]:
    a = as_float(frame)
    k = native_step(a)
    return ndi.uniform_filter(destreak(a, k), 3 * k, mode="nearest"), k


def shape_score(b: Blob) -> float:
    """1 for a filled circle, towards 0 for rectangles, lines, rings and ragged shapes."""
    tol = 1.0 + 6.0 / max(b.eq_diam_px, 3.0)          # small blobs: pixelation loosens every test
    s_fill = math.exp(-(((b.fill - math.pi / 4) / (0.07 * tol)) ** 2))
    s_asp = math.exp(-(((b.aspect - 1.0) / (0.30 * tol)) ** 2))
    s_sol = math.exp(-(((b.solidity - 1.0) / (0.07 * tol)) ** 2))
    return float((s_fill * s_asp * s_sol) ** (1.0 / 3.0))


def find_particles(frame: np.ndarray, pixel_m: float, d_range_m: tuple[float, float] = (3.0e-6, 40e-6),
                   level: float | tuple[float, ...] = (0.6, 0.4, 0.25), min_contrast_sigma: float = 8.0,
                   min_score: float = 0.45, exclude: np.ndarray | None = None) -> list[Candidate]:
    """Round bright particles of a survey frame, largest first.

    ``level``: threshold position between the background (median) and the brightest level present (the
    level reached by a handful of pixels; gold saturates the backscattered-electron image). Several levels are tried and the
    roundest version of each object is kept: where gold sets the brightest level, a sphere of a darker
    material that also darkens towards its rim is cut ragged at 0.6 and round at 0.4 (backscattered
    electron frames at the hunt start settings); in a secondary electron frame the rim sets the brightest
    level and the shaded lower half of the body only joins at 0.25. ``exclude``: optional boolean
    mask of pixels known to be design features (from a golden reference); blobs mostly inside it are dropped.
    A blob that touches the frame border is returned with kind ``particle-cut`` (re-image before trusting it).
    """
    g, k = _smooth(frame)
    bg = float(np.median(g))
    # Brightest level: the level that as many pixels reach as the core of the smallest particle has (at
    # least 5). A percentile of the frame fails when the particle is the only bright object: a 20 um sphere
    # at 100x covers 0.03 % of the frame, so the 99.9th percentile is background.
    n_top = max(5, int(0.2 * (d_range_m[0] / pixel_m) ** 2))
    flat = g.ravel()
    hi = float(np.partition(flat, flat.size - n_top)[flat.size - n_top]) if n_top < flat.size else float(flat.max())
    hi = max(hi, float(np.percentile(g, 99.9)))
    sig = noise_sigma(as_float(frame)) / 3.0 + 1e-6      # after the 3 x 3 mean
    if hi - bg < min_contrast_sigma * sig or hi - bg < 0.08:
        return []
    levels = (level,) if isinstance(level, (int, float)) else tuple(level)
    found: list[Candidate] = []
    for lev in levels:
        mask = g > bg + lev * (hi - bg)
        _, bl = blobs(mask, min_px=max(6, int(0.5 * (d_range_m[0] / pixel_m) ** 2)))
        for b in bl:
            d = b.eq_diam_px * pixel_m
            if not (d_range_m[0] <= d <= d_range_m[1]):
                continue
            if lev != levels[0] and b.eq_diam_px < 8.0:       # a lower level only rescues objects large
                continue                                      # enough for their shape to mean something
            if exclude is not None and exclude[b.sl][...].mean() > 0.5:
                continue
            s = shape_score(b)
            if b.touches_border:
                kind, s = "particle-cut", 0.5 * s if b.fill > 0.5 else 0.0
            else:
                kind = "particle"
            if s < min_score and kind == "particle":
                continue
            dx, dy = stage_delta(b.u, b.v, pixel_m)
            found.append(Candidate(b.u, b.v, dx, dy, d, s, kind,
                                   {"fill": b.fill, "aspect": b.aspect, "solidity": b.solidity, "n_px": b.n,
                                    "level": float(g[b.sl].max()), "cut_level": float(lev)}))
    # the same object at several levels: keep the roundest version (complete ones before cut ones)
    found.sort(key=lambda c: (c.kind != "particle", -c.score))
    out: list[Candidate] = []
    for c in found:
        if all(math.hypot(c.u - o.u, c.v - o.v) > 0.5 * max(c.size_m, o.size_m) / pixel_m for o in out):
            out.append(c)
    out.sort(key=lambda c: (c.kind != "particle", -c.size_m))
    return out


def pick_large_particle(cands: list[Candidate], min_ratio: float = 1.25) -> tuple[Candidate | None, str]:
    """The brief asks for "the large loose particle": the largest round one, if it stands out.

    Returns (candidate, verdict). ``unique``: only one. ``largest``: at least ``min_ratio`` times the
    diameter of the next. ``ambiguous``: two of similar size, the caller should look at both at higher
    magnification (roundness) before answering.
    """
    full = [c for c in cands if c.kind == "particle"]
    if not full:
        return None, "none"
    if len(full) == 1:
        return full[0], "unique"
    return full[0], ("largest" if full[0].size_m >= min_ratio * full[1].size_m else "ambiguous")


def _half_level_region(g: np.ndarray, centre: tuple[float, float], search_px: float):
    H, W = g.shape
    u0, v0 = centre
    r = int(search_px)
    y0, y1 = max(0, int(v0) - r), min(H, int(v0) + r)
    x0, x1 = max(0, int(u0) - r), min(W, int(u0) + r)
    win = g[y0:y1, x0:x1]
    bg = float(np.median(g))
    hi = float(np.percentile(win, 99.5))
    return bg, hi


def _region(g: np.ndarray, thr: float, centre: tuple[float, float], search_px: float) -> np.ndarray | None:
    """Hole-filled connected region above thr that lies nearest to ``centre`` (the one that contains it,
    if any) among those reaching into the search disc; the larger one wins a tie."""
    H, W = g.shape
    vv, uu = np.ogrid[:H, :W]
    d2 = (uu - centre[0]) ** 2 + (vv - centre[1]) ** 2
    lab, n = ndi.label(ndi.binary_fill_holes(g > thr), structure=np.ones((3, 3), bool))
    idx = np.unique(lab[d2 <= search_px ** 2])
    idx = idx[idx > 0]
    if idx.size == 0:
        return None
    dist = ndi.minimum(np.broadcast_to(d2, lab.shape), lab, idx)
    size = ndi.sum(np.ones(lab.shape, np.float32), lab, idx)
    best = int(np.lexsort((-size, np.round(np.sqrt(dist))))[0])
    return lab == idx[best]


def _first_crossing(g: np.ndarray, thr: float, cu: float, cv: float, r_max: float, n_rays: int = 90) -> np.ndarray:
    """Radius at which each ray from (cu, cv) first falls below thr (nan if it never does within r_max)."""
    t = np.arange(n_rays) * (2 * math.pi / n_rays)
    rr = np.arange(0.0, r_max, 0.5)
    prof = ndi.map_coordinates(g, [cv + np.outer(np.sin(t), rr), cu + np.outer(np.cos(t), rr)], order=1, mode="nearest")
    below = prof <= thr
    j = np.argmax(below, axis=1)
    ok = below.any(axis=1) & (j > 0)
    i = np.arange(n_rays)
    a, b = prof[i, np.maximum(j - 1, 0)], prof[i, j]
    rad = rr[np.maximum(j - 1, 0)] + 0.5 * (a - thr) / np.maximum(a - b, 1e-9)
    return np.where(ok, rad, np.nan)


def _last_crossing(g: np.ndarray, thr: float, cu: float, cv: float, r_max: float, n_rays: int = 90) -> np.ndarray:
    """Radius beyond which each ray from (cu, cv) stays below thr up to r_max (nan if it is still above thr
    at r_max, or never above). Unlike the first crossing it ignores dips inside the particle."""
    t = np.arange(n_rays) * (2 * math.pi / n_rays)
    rr = np.arange(0.0, r_max, 0.5)
    prof = ndi.map_coordinates(g, [cv + np.outer(np.sin(t), rr), cu + np.outer(np.cos(t), rr)], order=1, mode="nearest")
    above = prof > thr
    j = above.shape[1] - 1 - np.argmax(above[:, ::-1], axis=1)          # last sample above thr
    ok = above.any(axis=1) & (j < above.shape[1] - 1)
    i = np.arange(n_rays)
    jn = np.minimum(j + 1, above.shape[1] - 1)
    a, b = prof[i, j], prof[i, jn]
    rad = rr[j] + 0.5 * (a - thr) / np.maximum(a - b, 1e-9)
    return np.where(ok, rad, np.nan)


def _edge_radii(g: np.ndarray, cu: float, cv: float, r_guess: float, n_rays: int = 180) -> np.ndarray:
    """Radius of the steepest fall of the grey level along rays from (cu, cv), between 0.5 and 1.6 r_guess.

    Unlike a level between the background and the brightest part, this does not depend on how the
    brightness varies across the particle: a secondary electron image has a bright rim, a backscattered
    electron image darkens towards the rim, and both fall steeply at the same radius.
    """
    t = np.arange(n_rays) * (2 * math.pi / n_rays)
    rr = np.arange(0.5 * r_guess, 1.6 * r_guess + 6.0, 0.5)
    if rr.size < 5:
        return np.full(n_rays, np.nan)
    prof = ndi.map_coordinates(g, [cv + np.outer(np.sin(t), rr), cu + np.outer(np.cos(t), rr)], order=1, mode="nearest")
    prof = ndi.gaussian_filter1d(prof, 1.0, axis=1)
    fall = prof[:, :-2] - prof[:, 2:]                       # centred difference, positive where the level falls
    j = np.argmax(fall, axis=1)
    i = np.arange(n_rays)
    f0, f1, f2 = fall[i, np.maximum(j - 1, 0)], fall[i, j], fall[i, np.minimum(j + 1, fall.shape[1] - 1)]
    den = f0 - 2.0 * f1 + f2
    sub = np.where(np.abs(den) > 1e-12, 0.5 * (f0 - f2) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
    rad = rr[1:-1][j] + 0.5 * np.clip(sub, -1.0, 1.0)
    ok = (j > 0) & (j < fall.shape[1] - 1) & (f1 > 0)
    return np.where(ok, rad, np.nan)


def _contour_radii(g: np.ndarray, thr: float, cu: float, cv: float, r_guess: float, n_rays: int = 180):
    """Sub-pixel radius of the outermost crossing of thr along rays from (cu, cv)."""
    t = np.arange(n_rays) * (2 * math.pi / n_rays)
    rr = np.arange(0.0, 1.6 * r_guess + 6.0, 0.5)
    us = cu + np.outer(np.cos(t), rr)
    vs = cv + np.outer(np.sin(t), rr)
    prof = ndi.map_coordinates(g, [vs, us], order=1, mode="nearest")
    above = prof > thr
    rad = np.full(n_rays, np.nan)
    for i in range(n_rays):
        idx = np.nonzero(above[i])[0]
        if idx.size == 0:
            continue
        j = idx[idx <= int(2 * (1.25 * r_guess + 2))]      # ignore other objects far outside
        if j.size == 0:
            continue
        j = int(j[-1])
        if j + 1 >= rr.size:
            continue
        a, b = prof[i, j], prof[i, j + 1]
        rad[i] = rr[j] + 0.5 * (a - thr) / max(a - b, 1e-9)
    return t, rad


def _fit_ellipse(x: np.ndarray, y: np.ndarray):
    """Algebraic least-squares ellipse; returns (cx, cy, a, b) with a >= b, or None."""
    mx, my = x.mean(), y.mean()
    s = max(x.std() + y.std(), 1e-9)
    xn, yn = (x - mx) / s, (y - my) / s
    D = np.column_stack([xn * xn, xn * yn, yn * yn, xn, yn])
    try:
        p, *_ = np.linalg.lstsq(D, np.ones_like(xn), rcond=None)
    except np.linalg.LinAlgError:
        return None
    A, B, C, Dd, E = p
    M = np.array([[A, B / 2], [B / 2, C]])
    if np.linalg.det(M) <= 0:
        return None
    c0 = -0.5 * np.linalg.solve(M, np.array([Dd, E]))
    k = 1.0 + c0 @ M @ c0
    ev = np.linalg.eigvalsh(M)
    if k <= 0 or ev[0] <= 0:
        return None
    a, b = math.sqrt(k / ev[0]) * s, math.sqrt(k / ev[1]) * s
    return c0[0] * s + mx, c0[1] * s + my, a, b


def measure_particle(frame: np.ndarray, pixel_m: float, centre: tuple[float, float] | None = None,
                     search_px: float = 60.0, min_diam_px: float = 15.0, min_sharp: float = 0.7,
                     max_disagreement: float = 0.03) -> Measurement:
    """Centre, diameter and edge sharpness of the bright particle nearest to ``centre`` (default: image centre).

    info: u, v (sub-pixel centre), dx_m, dy_m (stage step that centres it), diameter_area_m (organisers'
    definition), diameter_ellipse_m, axes_px, roundness (rms radial residual / radius), sharp (diameter at the
    75 % level / diameter at the 25 % level; the organisers' example accepts >= 0.7), diam_px.
    """
    g, k = _smooth(frame)
    H, W = g.shape
    centre = centre or (W / 2.0, H / 2.0)
    bg, hi = _half_level_region(g, centre, search_px)
    if hi - bg < 0.1:
        return Measurement(float("nan"), 1.0, False, "no_bright_object")
    # Secondary electron image at low brightness: the rim of a sphere saturates while its body stays below
    # half of the rim level, so the upper levels cut out a ring (often an open one) instead of a disc. Then
    # the levels are taken between the background and the body, and the image is capped at the body level.
    rim_capped = False
    low = _region(g, bg + 0.25 * (hi - bg), centre, search_px)
    if low is not None:
        inner = ndi.binary_erosion(low, iterations=max(2, int(0.2 * math.sqrt(low.sum() / math.pi))))
        if inner.sum() >= 9:
            body = float(np.median(g[inner]))
            if bg + 0.3 * (hi - bg) < body < bg + 0.8 * (hi - bg):
                hi, rim_capped = body, True
                g = np.minimum(g, hi)
    regs = {f: _region(g, bg + f * (hi - bg), centre, search_px) for f in (0.25, 0.5, 0.75)}
    if any(r is None for r in regs.values()):
        return Measurement(float("nan"), 1.0, False, "no_region")
    # A neighbouring bright structure (gold line, second particle) can merge with the particle at the
    # lower levels. Keep only what lies inside a disc around the 75 % core: 1.45 x the core radius.
    # Core centre and radius: the largest inscribed circle of the 75 % region near the requested centre
    # (a line or pad merged with the particle is narrower or lies outside the search disc).
    vv, uu = np.ogrid[:H, :W]
    edt = ndi.distance_transform_edt(regs[0.75])
    edt_near = np.where((uu - centre[0]) ** 2 + (vv - centre[1]) ** 2 <= (search_px + edt) ** 2, edt, 0.0)
    cv0, cu0 = (float(q) for q in np.unravel_index(int(np.argmax(edt_near)), edt.shape))
    r_core = float(edt_near.max())
    if r_core < 1.0:
        return Measurement(float("nan"), 1.0, False, "no_region")
    for _ in range(2):
        disc = (uu - cu0) ** 2 + (vv - cv0) ** 2 <= (1.45 * r_core + 2.0) ** 2
        yc, xc = np.nonzero(regs[0.5] & disc)
        if yc.size == 0:
            return Measurement(float("nan"), 1.0, False, "no_region")
        cu0, cv0 = float(xc.mean()), float(yc.mean())
    clipped = float(1.0 - (regs[0.25] & disc).sum() / max(regs[0.25].sum(), 1))
    regs = {f: r & disc for f, r in regs.items()}
    m = regs[0.5]
    n = int(m.sum())
    yy, xx = np.nonzero(m)
    cu, cv = float(xx.mean()), float(yy.mean())
    d_area = 2.0 * math.sqrt(n / math.pi)
    info = {"u": cu, "v": cv, "diam_px": d_area, "diameter_area_m": d_area * pixel_m,
            "sharp": float(math.sqrt(regs[0.75].sum() / max(regs[0.25].sum(), 1))), "level_bg": bg, "level_hi": hi,
            "neighbour_clipped": clipped, "rim_capped": rim_capped}
    info["dx_m"], info["dy_m"] = stage_delta(cu, cv, pixel_m)
    if xx.min() <= 1 or yy.min() <= 1 or xx.max() >= W - 2 or yy.max() >= H - 2:
        return Measurement(d_area * pixel_m, 1.0, False, "touches_border", info)
    t, rad = _contour_radii(g, bg + 0.5 * (hi - bg), cu, cv, d_area / 2.0)
    ok = np.isfinite(rad)
    if ok.any():                                   # rays that ran into a neighbouring structure
        med = float(np.median(rad[ok]))
        ok &= np.abs(np.where(ok, rad, med) - med) <= 0.2 * med + 1.5
    d_ell = float("nan")
    if ok.sum() >= 0.6 * rad.size:
        ex, ey = cu + rad[ok] * np.cos(t[ok]), cv + rad[ok] * np.sin(t[ok])
        fit = _fit_ellipse(ex, ey)
        if fit is not None and not (fit[2] / fit[3] < 2.0 and 0.6 < 2.0 * math.sqrt(fit[2] * fit[3]) / d_area < 1.6
                                    and math.hypot(fit[0] - cu, fit[1] - cv) < 0.5 * d_area):
            fit = None                             # degenerate fit (rim-only image, open contour)
        if fit is not None:
            fu, fv, a, b = fit
            d_ell = 2.0 * math.sqrt(a * b)
            rfit = np.hypot(ex - fu, ey - fv)
            info.update(u=float(fu), v=float(fv), axes_px=(2 * a, 2 * b), diameter_ellipse_m=d_ell * pixel_m,
                        roundness=float(np.std(rad[ok]) / np.mean(rad[ok])), aspect=float(a / b),
                        ellipse_residual=float(np.std(rfit - np.mean(rfit)) / np.mean(rfit)))
            info["dx_m"], info["dy_m"] = stage_delta(fu, fv, pixel_m)
    # Diameter by the steepest fall along each ray: the same for both detectors (see _edge_radii).
    re = _edge_radii(g, info["u"], info["v"], d_area / 2.0)
    fin = np.isfinite(re)
    if fin.sum() >= 0.6 * re.size:
        med = float(np.median(re[fin]))
        keep = fin & (np.abs(np.where(fin, re, med) - med) <= 0.2 * med + 1.5)
        if keep.sum() >= 0.5 * re.size:
            info["diameter_edge_m"] = 2.0 * float(np.mean(re[keep])) * pixel_m
            info["edge_rays"] = float(keep.mean())
            info["edge_spread"] = float(np.std(re[keep]) / np.mean(re[keep]))
    # Edge sharpness per ray (radius at the 75 % level / radius at the 25 % level), median over the rays:
    # a neighbouring structure spoils some rays only. For a round particle this equals the organisers'
    # ratio of the diameters at the two levels.
    # With the image capped at the body level the body itself dips below the 75 % level in places, so the
    # outermost crossing is used there, within 1.5 radii (a ray that is still above the level there counts
    # as not closed).
    if rim_capped:
        r25 = _last_crossing(g, bg + 0.25 * (hi - bg), info["u"], info["v"], 0.75 * d_area + 4.0)
        r75 = _last_crossing(g, bg + 0.75 * (hi - bg), info["u"], info["v"], 0.75 * d_area + 4.0)
    else:
        r25 = _first_crossing(g, bg + 0.25 * (hi - bg), info["u"], info["v"], 3.0 * d_area + 8.0)
        r75 = _first_crossing(g, bg + 0.75 * (hi - bg), info["u"], info["v"], 3.0 * d_area + 8.0)
    both = np.isfinite(r25) & np.isfinite(r75) & (r25 > 0)
    info["sharp_area"] = info["sharp"]
    if both.sum() >= 20:
        info["sharp"] = float(np.median(r75[both] / r25[both]))
    elif np.isfinite(r75).sum() >= 20:
        info["sharp"] = 0.0                        # the 25 % level never closes: badly blurred or merged all round
    if d_area < min_diam_px:
        return Measurement(d_area * pixel_m, 1.0, False, "too_small", info)
    if not math.isfinite(d_ell):
        return Measurement(d_area * pixel_m, 0.1, False, "no_contour", info)
    dis = abs(d_ell - d_area) / d_area
    info["disagreement"] = dis
    value = 0.5 * (d_area + d_ell) * pixel_m
    sigma = max(dis, 1.0 / d_area)                 # about one pixel on the diameter, or the disagreement
    if info["sharp"] < min_sharp:
        return Measurement(value, sigma, False, "not_sharp", info)
    if dis > max_disagreement:
        return Measurement(value, sigma, False, "estimates_disagree", info)
    return Measurement(value, sigma, True, "", info)


# Edge diameter (diameter_edge_m of measure_particle) / the simulator's particle_d, by detector.
# Public simulator, engine mode, 31 in-focus frames of icosahedral particles on soimems, asic and metalens
# (seeds 101-103): backscattered electron image 0.977 (1000x), 0.980 (2500x), 0.981 (5000x), standard
# deviation 0.001-0.002; secondary electron image 0.989 (2500x, standard deviation 0.004). particle_d is
# the circumscribed diameter of the icosahedron; the area-equivalent diameter of its outline is 0.983 of it.
# Added blur of 2 pixels (standard deviation) changes the ratio by less than 0.2 %; 4 pixels lowers it by 1 %
# (backscattered) to 5 % (secondary electron image), so the measurement needs an in-focus frame.
EDGE_TO_TRUE = {"bse": 0.979, "etd": 0.989}
EDGE_TO_TRUE_SIGMA = 0.004


def particle_size(frame: np.ndarray, pixel_m: float, detector: str = "bse", centre: tuple[float, float] | None = None,
                  search_px: float = 60.0, min_diam_px: float = 15.0, min_sharp: float = 0.7,
                  min_edge_rays: float = 0.6) -> Measurement:
    """Diameter of the particle as the simulator defines it (particle_d): the edge diameter of measure_particle
    divided by EDGE_TO_TRUE[detector].

    The half-level diameter (measure_particle's value) reads 2-12 % low on the simulator's particles: the
    shading darkens towards the outline, by an amount that depends on the detector and the magnification. The
    steepest fall of the grey level along each ray lies at the outline for both detectors.

    ok needs: the whole particle in the frame, at least ``min_diam_px`` pixels across, edge sharpness (radius at
    the 75 % level / radius at the 25 % level) >= ``min_sharp``, and an edge found on ``min_edge_rays`` of the
    rays. info is measure_particle's, plus diameter_half_level_m, edge_to_true and detector.
    """
    m = measure_particle(frame, pixel_m, centre, search_px=search_px, min_diam_px=min_diam_px, min_sharp=0.0,
                         max_disagreement=1.0)
    info = dict(m.info or {})
    det = (detector or "").lower()
    factor = EDGE_TO_TRUE.get(det, 0.5 * (EDGE_TO_TRUE["bse"] + EDGE_TO_TRUE["etd"]))
    f_sigma = EDGE_TO_TRUE_SIGMA if det in EDGE_TO_TRUE else 0.5 * (EDGE_TO_TRUE["etd"] - EDGE_TO_TRUE["bse"])
    info.update(detector=det, edge_to_true=factor, diameter_half_level_m=m.value)
    if m.reason in ("no_bright_object", "no_region", "touches_border", "too_small"):
        return Measurement(m.value, 1.0, False, m.reason, info)
    de = info.get("diameter_edge_m")
    if de is None or info.get("edge_rays", 0.0) < min_edge_rays:
        return Measurement(m.value, 0.1, False, "no_edge", info)
    n = info["edge_rays"] * 180.0
    sigma = math.hypot(info.get("edge_spread", 0.0) / math.sqrt(n), f_sigma) + 0.25 / max(info["diam_px"], 1.0)
    value = de / factor
    if info.get("sharp", 0.0) < min_sharp:
        return Measurement(value, sigma, False, "not_sharp", info)
    return Measurement(value, sigma, True, "", info)
