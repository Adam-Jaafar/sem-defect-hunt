"""Pillar sidewall angle (hunt-cone-angle): geometry, two estimators and a synthetic renderer.

Pillar = truncated cone: height h (0.6 um, given by the brief), base radius Rb, top radius Rt,
sidewall angle from the vertical theta, tan(theta) = (Rb - Rt) / h.

A. Top-down (tilt 0). Base and top edge are concentric circles; the sidewall projects to an annulus
   of width w = Rb - Rt = h tan(theta). ``ring_width`` fits "plateau + annulus, blurred" to the radial
   profile, so that the beam blur is separated from w.

B. Tilted by alpha about the image X axis (stage tilt; Y is foreshortened by cos(alpha)).
   A point (x, y, z) images at (x, y cos(alpha) -+ z sin(alpha)). Stretch the image by 1 / cos(alpha)
   in Y: base and top become circles of radius Rb and Rt whose centres are D = h tan(alpha) apart.
   The outline is their convex hull; its straight sides are the common tangents, at angle beta to the
   tilt direction with
        sin(beta) = (Rb - Rt) / D = tan(theta) / tan(alpha)
   so   theta = atan(tan(alpha) sin(beta)),   valid for theta < alpha (otherwise the top lies inside
   the base outline and method A applies).
   ``halfwidth_fit`` fits the half width of the outline, row by row, to this hull. Only the left and
   right outline is used, so pillars that hide each other along the tilt direction do not matter, and
   both edges are the same kind of edge (pillar against background), so a constant edge-definition
   offset cancels in Rb - Rt.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from scipy.special import erf

from .core import Measurement, as_float, destreak, native_step


# ----------------------------------------------------------------------------- geometry
def theta_from_beta(beta: float, tilt: float) -> float:
    return math.atan(math.tan(tilt) * math.sin(beta))


def beta_from_theta(theta: float, tilt: float) -> float:
    s = math.tan(theta) / math.tan(tilt)
    if not -1.0 < s < 1.0:
        raise ValueError("sidewall not visible as a tangent: theta >= tilt")
    return math.asin(s)


def hull_halfwidth(y: np.ndarray, y0: float, rb: float, rt: float, d: float) -> np.ndarray:
    """Half width at height y (stretched coordinates) of the hull of circle (y0, rb) and (y0 + d, rt)."""
    y = np.asarray(y, float)
    t = np.linspace(0.0, 1.0, 65)[:, None]
    r = rb + t * (rt - rb)
    c = y0 + t * d
    h2 = r * r - (y[None, :] - c) ** 2
    return np.sqrt(np.clip(h2.max(axis=0), 0.0, None))


# ----------------------------------------------------------------------------- estimator B
def row_halfwidths(frame: np.ndarray, u0: float, v0: float, half_window: int, level: float | None = None,
                   smooth: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sub-pixel left / right outline of the bright object around (u0, v0), row by row.

    Returns (rows v, half width [px], centre line u [px]) for the rows where both crossings exist.
    ``level``: absolute threshold; default half way between the window's 10th and 95th percentile.
    """
    a = as_float(frame)
    a = destreak(a, native_step(a))
    if smooth > 0:
        a = ndi.gaussian_filter(a, smooth)
    H, W = a.shape
    x0, x1 = max(0, int(u0) - half_window), min(W, int(u0) + half_window + 1)
    y0, y1 = max(0, int(v0) - half_window), min(H, int(v0) + half_window + 1)
    win = a[y0:y1, x0:x1]
    if level is None:
        lo, hi = np.percentile(win, [10, 95])
        level = 0.5 * (lo + hi)
    lab, n = ndi.label(ndi.binary_fill_holes(win > level))
    if n == 0:
        return np.array([]), np.array([]), np.array([])
    cy, cx = int(round(v0 - y0)), int(round(u0 - x0))
    k = lab[min(max(cy, 0), win.shape[0] - 1), min(max(cx, 0), win.shape[1] - 1)]
    if k == 0:
        sizes = ndi.sum(np.ones_like(lab), lab, np.arange(1, n + 1))
        k = 1 + int(np.argmax(sizes))
    m = lab == k
    rows, hw, mid = [], [], []
    for j in range(m.shape[0]):
        idx = np.nonzero(m[j])[0]
        if idx.size < 2 or idx[0] == 0 or idx[-1] == m.shape[1] - 1:
            continue
        i0, i1 = int(idx[0]), int(idx[-1])
        p = win[j]
        left = i0 - (p[i0] - level) / max(p[i0] - p[i0 - 1], 1e-9)
        right = i1 + (p[i1] - level) / max(p[i1] - p[i1 + 1], 1e-9)
        rows.append(j + y0)
        hw.append(0.5 * (right - left))
        mid.append(0.5 * (right + left) + x0)
    return np.array(rows, float), np.array(hw), np.array(mid)


def halfwidth_fit(rows: np.ndarray, hw: np.ndarray, pixel_m: float, tilt: float, height_m: float,
                  free_d: bool = False) -> Measurement:
    """Fit the hull of two circles to the row half widths of one tilted pillar.

    The top may be displaced towards smaller or larger v (it depends on the tilt direction of the
    instrument); both are tried and the better fit is kept. ``free_d``: also fit the separation D
    (a check of the tilt and of the height: the fitted D should be h tan(alpha) / pixel).
    """
    if rows.size < 12:
        return Measurement(float("nan"), 1.0, False, "too_few_rows")
    c = math.cos(tilt)
    d_exp = height_m * math.tan(tilt) / pixel_m
    best = None
    for sgn in (-1.0, 1.0):
        y = sgn * rows / c                              # stretched, top at larger y
        rb0 = float(hw.max())
        y_b0 = float(y[np.argmax(hw)])
        rt0 = max(2.0, float(np.median(hw[np.argsort(y)][-max(3, rows.size // 6):])))

        def resid(p):
            d = p[3] if free_d else d_exp
            return hull_halfwidth(y, p[0], p[1], p[2], d) - hw

        p0 = [y_b0, rb0, min(rt0, rb0), d_exp][: 4 if free_d else 3]
        try:
            sol = least_squares(resid, p0, loss="soft_l1", f_scale=1.0, max_nfev=200)
        except Exception:  # noqa: BLE001
            continue
        cost = float(np.sqrt(np.mean(sol.fun ** 2)))
        if best is None or cost < best[0]:
            best = (cost, sgn, sol)
    if best is None:
        return Measurement(float("nan"), 1.0, False, "fit_failed")
    cost, sgn, sol = best
    y0, rb, rt = sol.x[:3]
    d = sol.x[3] if free_d else d_exp
    s = (rb - rt) / d
    info = {"rb_m": rb * pixel_m, "rt_m": rt * pixel_m, "d_px": d, "d_expected_px": d_exp, "rms_px": cost,
            "top_towards": "smaller v" if sgn < 0 else "larger v", "sin_beta": s}
    if not 0.0 <= s < 1.0:
        return Measurement(float("nan"), 1.0, False, "no_tangent", info)
    theta = math.atan(math.tan(tilt) * s)               # = atan((rb - rt) pixel / h) when d = d_exp
    try:
        J = sol.jac
        cov = np.linalg.inv(J.T @ J) * max(cost, 0.05) ** 2
        var = cov[1, 1] + cov[2, 2] - 2 * cov[1, 2]
        sig = math.sqrt(max(var, 0.0)) / max(rb - rt, 1e-6)
    except np.linalg.LinAlgError:
        sig = 0.2
    return Measurement(theta, float(sig), cost < 1.5, "" if cost < 1.5 else "poor_fit", info)


# ----------------------------------------------------------------------------- estimator A
def radial_profile(frame: np.ndarray, u0: float, v0: float, r_max: float, dr: float = 0.5, smooth: float = 0.0):
    a = as_float(frame)
    a = destreak(a, native_step(a))
    if smooth > 0:
        a = ndi.gaussian_filter(a, smooth)
    t = np.linspace(0, 2 * math.pi, 180, endpoint=False)
    r = np.arange(0.0, r_max, dr)
    us = u0 + np.outer(np.cos(t), r)
    vs = v0 + np.outer(np.sin(t), r)
    p = ndi.map_coordinates(a, [vs, us], order=1, mode="nearest")
    return r, np.median(p, axis=0)


def _ring_model(r, bg, a_top, a_side, rt, w, sig):
    """Blurred top plateau (r < rt) plus blurred sidewall annulus (rt < r < rt + w) on a background."""
    s = math.sqrt(2.0) * max(sig, 1e-3)
    step = lambda x: 0.5 * (1.0 - erf((r - x) / s))      # noqa: E731  1 inside radius x
    return bg + a_top * step(rt) + a_side * (step(rt + w) - step(rt))


def ring_width(r: np.ndarray, prof: np.ndarray, pixel_m: float, height_m: float) -> Measurement:
    """Sidewall annulus width from a top-down radial profile, with the blur fitted separately."""
    i_pk = int(np.argmax(prof))
    bg0, top0 = float(np.median(prof[-max(3, prof.size // 8):])), float(np.median(prof[: max(2, i_pk // 3 + 1)]))
    half = bg0 + 0.5 * (prof[i_pk] - bg0)
    out = np.nonzero(prof[i_pk:] < half)[0]
    r_out = r[i_pk + (int(out[0]) if out.size else 0)]
    inn = np.nonzero(prof[:i_pk] < top0 + 0.5 * (prof[i_pk] - top0))[0]
    r_in = r[int(inn[-1])] if inn.size else max(0.0, r[i_pk] - 2.0)
    w0 = max(r_out - r_in, 1.0)
    best = None
    for sig0 in (0.7, 2.0, 4.0):
        p0 = [bg0, top0 - bg0, prof[i_pk] - bg0, r_in, w0, sig0]
        try:
            sol = least_squares(lambda p: _ring_model(r, *p) - prof, p0,
                                bounds=([-1, -2, 0, 0, 0.2, 0.2], [2, 2, 4, r[-1], r[-1], 30]), max_nfev=400)
        except Exception:  # noqa: BLE001
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        return Measurement(float("nan"), 1.0, False, "fit_failed")
    bg, a_top, a_side, rt, w, sig = best.x
    rms = float(np.sqrt(np.mean(best.fun ** 2)))
    contrast = max(float(prof.max() - prof.min()), 1e-6)
    theta = math.atan(w * pixel_m / height_m)
    try:
        cov = np.linalg.inv(best.jac.T @ best.jac) * rms ** 2
        sig_w = math.sqrt(max(cov[4, 4], 0.0))
    except np.linalg.LinAlgError:
        sig_w = w
    info = {"w_m": w * pixel_m, "rt_m": rt * pixel_m, "rb_m": (rt + w) * pixel_m, "blur_sigma_m": sig * pixel_m,
            "rms_rel": rms / contrast, "w_px": w}
    ok = rms / contrast < 0.08 and w > 1.0 and sig_w / w < 0.2
    return Measurement(theta, float(sig_w / max(w, 1e-6)), ok, "" if ok else "poor_fit", info)


# ----------------------------------------------------------------------------- synthetic
def render_pillar(shape: tuple[int, int], pixel_m: float, rb_m: float, theta: float, height_m: float, tilt: float,
                  blur_m: float = 5e-9, noise: float = 0.03, levels=(0.15, 0.45, 0.85), top_up: bool = True,
                  rng: np.random.Generator | None = None, centre: tuple[float, float] | None = None) -> np.ndarray:
    """One truncated cone as the detector would show it: background, top face, visible sidewall.

    levels = (background, top face, sidewall). Geometry is exact (orthographic projection of the cone
    tilted about the image X axis); the shading is a three-level caricature, enough to test the geometry.
    """
    rng = rng or np.random.default_rng(0)
    H, W = shape
    ss = 3                                               # supersampling
    cu, cv = centre or (W / 2.0, H / 2.0)
    v, u = (np.mgrid[: H * ss, : W * ss] + 0.5) / ss
    x = (u - cu) * pixel_m
    y = (v - cv) * pixel_m
    rt = rb_m - height_m * math.tan(theta)
    c, s = math.cos(tilt), math.sin(tilt)
    sgn = -1.0 if top_up else 1.0
    yt = sgn * height_m * s                              # image offset of the top centre
    ys = y / c                                           # stretched
    d = yt / c
    t = np.linspace(0.0, 1.0, 33)
    inside = np.zeros(x.shape, bool)
    for ti in t:
        r = rb_m + ti * (rt - rb_m)
        inside |= (x * x + (ys - ti * d) ** 2) <= r * r
    top = (x * x + (ys - d) ** 2) <= rt * rt
    img = np.full(x.shape, levels[0], np.float32)
    img[inside] = levels[2]
    img[top] = levels[1]
    img = img.reshape(H, ss, W, ss).mean((1, 3))
    img = ndi.gaussian_filter(img, blur_m / pixel_m)
    img = img + rng.normal(0.0, noise, img.shape) * np.sqrt(np.clip(img, 0.02, None) / 0.5)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


# ----------------------------------------------------------------------------- lattice estimator (hunt-cone-angle)
# The organisers' simulator draws the test-area pillars as a height map, not as geometry, so a tilted view shows no
# true outline. Top-down, the sidewall appears as a fall of the grey level from the pillar top to a dark band; its
# width grows with the taper. cone_angle measures that fall along the fast scan axis, averaged over every whole
# pillar of a frame, and converts it with a calibration from public-simulator frames (engine mode).


def lattice_period(frame: np.ndarray, pixel_m: float) -> float:
    """Distance [m] to the nearest neighbour of the pillar lattice, from the autocorrelation of the frame."""
    a = as_float(frame)
    a = destreak(a, native_step(a))
    b = a - float(a.mean())
    ac = np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(b)) ** 2, s=b.shape))
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
    yy, xx = np.mgrid[: ac.shape[0], : ac.shape[1]]
    r = np.hypot(yy - cy, xx - cx)
    ri = r.astype(int)
    rad = np.bincount(ri.ravel(), ac.ravel()) / np.maximum(np.bincount(ri.ravel()), 1)
    k = 3                                         # end of the central lobe: first local minimum of the radial mean
    while k < rad.size - 2 and not (rad[k] <= rad[k - 1] and rad[k] <= rad[k + 1]):
        k += 1
    m = (r > k) & (r < min(cy, cx) - 2)
    if not m.any():
        return float("nan")
    j = int(np.argmax(np.where(m, ac, -np.inf)))
    return float(r.ravel()[j]) * pixel_m


def _mirror_shift(line: np.ndarray, max_s: float) -> float:
    """Shift s [px] of the centre of ``line`` (from its middle) that makes it most nearly mirror-symmetric."""
    n = line.size
    idx = np.arange(n, dtype=float)
    c = (n - 1) / 2.0
    lo, hi = int(max_s) + 1, n - int(max_s) - 1
    best, bs = -np.inf, 0.0
    for s in np.arange(-max_s, max_s + 0.125, 0.25):
        mir = np.interp(2.0 * (c + s) - idx, idx, line)
        q = -float(np.mean((mir[lo:hi] - line[lo:hi]) ** 2))
        if q > best:
            best, bs = q, float(s)
    return bs


def _point_centre(a: np.ndarray, u: float, v: float, half: int, iters: int = 3):
    """Centre (u, v) [px] of point symmetry of the pillar near (u, v), or None at the frame border. The self-convolution
    of the patch (tapered by a disc of radius ``half``) peaks at twice the centre. Uses the whole disc, so it holds
    where the line-mirror refinement alone does not: wide pillars whose rim is brighter than the top put the first
    maximum on the rim, beyond the reach of the line search (sandbox s7, pitch 0.7 um: falls of 100 to 200 nm from
    pillars of 20 to 35 nm each)."""
    H, W = a.shape
    n = 2 * half + 1
    yy, xx = np.mgrid[:n, :n] - half
    taper = np.clip((half - np.hypot(yy, xx)) / (0.25 * half), 0.0, 1.0)

    def vertex(m1, m0, p1):
        d = m1 - 2.0 * m0 + p1
        return 0.0 if d >= 0 else 0.5 * (m1 - p1) / d

    for _ in range(iters):
        ui, vi = int(round(u)), int(round(v))
        if ui - half < 0 or ui + half >= W or vi - half < 0 or vi + half >= H:
            return None
        f = a[vi - half: vi + half + 1, ui - half: ui + half + 1].astype(np.float64)
        f = (f - float((f * taper).sum() / taper.sum())) * taper
        F = np.fft.rfft2(f, s=(2 * n, 2 * n))
        c = np.fft.irfft2(F * F, s=(2 * n, 2 * n))
        jy, jx = np.unravel_index(int(np.argmax(c)), c.shape)
        sy = vertex(c[jy - 1, jx], c[jy, jx], c[(jy + 1) % c.shape[0], jx])
        sx = vertex(c[jy, jx - 1], c[jy, jx], c[jy, (jx + 1) % c.shape[1]])
        nu, nv = ui - half + 0.5 * (jx + sx), vi - half + 0.5 * (jy + sy)
        done = abs(nu - u) < 0.3 and abs(nv - v) < 0.3
        u, v = nu, nv
        if done:
            break
    return u, v


def pillar_profile(frame: np.ndarray, pixel_m: float, period_m: float | None = None, rows: int = 3):
    """(x [m], grey level, number of pillars, period [m]): half-profile along the fast scan axis from the pillar centre
    outwards, averaged over both sides of every whole pillar. None when fewer than two pillars are whole in the frame.

    Centres: local maxima of the frame smoothed at a tenth of the period, moved to the centre of point symmetry of
    the whole pillar (_point_centre), then refined twice by mirror symmetry of the line through the centre along each
    axis. Only the fast-axis line enters the profile: charging distorts the slow
    axis."""
    a = as_float(frame)
    a = destreak(a, native_step(a))
    period_m = period_m or lattice_period(a, pixel_m)
    if not np.isfinite(period_m):
        return None
    p = period_m / pixel_m
    if p < 12:
        return None
    g = ndi.gaussian_filter(a, max(1.0, p / 10))
    mx = ndi.maximum_filter(g, int(0.7 * p) | 1)
    vs, us = np.nonzero((g == mx) & (g > np.percentile(g, 40)))
    if us.size:                                   # pillar tops, not maxima of the background between pillars
        gc = g[vs, us]
        med = float(np.median(g))
        keep = gc >= med + 0.25 * (float(np.percentile(gc, 95)) - med)
        vs, us = vs[keep], us[keep]
    half = int(0.5 * p)
    H, W = a.shape
    xq = np.arange(0, half + 0.01, 0.5)
    lines = []
    for u, v in zip(us.astype(float), vs.astype(float)):
        pc = _point_centre(a, u, v, half)
        if pc is None:
            continue
        u, v = pc
        whole = True
        for _ in range(2):
            ui, vi = int(round(u)), int(round(v))
            if ui - half < 0 or ui + half >= W or vi - half < 0 or vi + half >= H:
                whole = False
                break
            hl = a[vi - 2: vi + 3, ui - half: ui + half + 1].mean(0)
            vl = a[vi - half: vi + half + 1, ui - 2: ui + 3].mean(1)
            u = ui + _mirror_shift(hl, max(2, half // 4))
            v = vi + _mirror_shift(vl, max(2, half // 4))
        if not whole:
            continue
        ui, vi = int(math.floor(u)), int(round(v))
        if ui - half < 1 or ui + half + 2 >= W or vi - rows < 0 or vi + rows + 1 > H:
            continue
        seg = a[vi - rows: vi + rows + 1, ui - half - 1: ui + half + 3].mean(0)
        xs = np.arange(-half - 1, half + 3) - (u - ui)
        lines.append(0.5 * (np.interp(xq, xs, seg) + np.interp(-xq, xs, seg)))
    if len(lines) < 2:
        return None
    return xq * pixel_m, np.mean(lines, 0), len(lines), period_m


def fall_widths(x_m: np.ndarray, prof: np.ndarray) -> dict:
    """Radii [m] where the profile falls from its top (maximum inside the dark band) to the dark band (minimum):
    x10, x50, x90 at 10, 50 and 90 % of the fall; w1090 = x90 - x10; x_min; x_out where it has come back half way to the
    background; contrast of the fall and of the recovery."""
    f = ndi.gaussian_filter1d(np.asarray(prof, float), 1.0)
    n = f.size
    i_min = int(np.argmin(f[: max(3, int(0.95 * n))]))
    i_top = int(np.argmax(f[: i_min + 1]))
    T, M = float(f[i_top]), float(f[i_min])
    B = float(np.median(f[i_min + (n - i_min) // 2:])) if n - i_min > 4 else float(f[-1])

    def cross(level, lo, hi, falling=True):
        seg = f[lo: hi + 1]
        idx = np.nonzero(seg <= level)[0] if falling else np.nonzero(seg >= level)[0]
        if not idx.size:
            return float("nan")
        k = lo + int(idx[0])
        if k == lo:
            return float(x_m[k])
        return float(x_m[k - 1] + (level - f[k - 1]) / (f[k] - f[k - 1]) * (x_m[k] - x_m[k - 1]))

    x10 = cross(T - 0.1 * (T - M), i_top, i_min)
    x50 = cross(T - 0.5 * (T - M), i_top, i_min)
    x90 = cross(T - 0.9 * (T - M), i_top, i_min)
    xo = cross(M + 0.5 * (B - M), i_min, n - 1, falling=False)
    # bright rim just inside the top edge: parabola through the maximum and its neighbours
    dx = float(x_m[1] - x_m[0]) if n > 1 else 0.0
    if 0 < i_top < n - 1:
        f0, f1, f2 = f[i_top - 1], f[i_top], f[i_top + 1]
        den = f0 - 2.0 * f1 + f2
        xtop = float(x_m[i_top] + (0.5 * (f0 - f2) / den * dx if den < 0 else 0.0))
    else:
        xtop = float(x_m[i_top])
    # centre of the dark band: weighted centre of the part within 15 % of the fall above the minimum
    lev = M + 0.15 * (T - M)
    lo = i_min
    while lo > 0 and f[lo - 1] <= lev:
        lo -= 1
    hi = i_min
    while hi < n - 1 and f[hi + 1] <= lev:
        hi += 1
    w = lev - f[lo: hi + 1]
    xband = float(np.sum(w * x_m[lo: hi + 1]) / max(float(np.sum(w)), 1e-12))
    return {"x10_m": x10, "x50_m": x50, "x90_m": x90, "w1090_m": x90 - x10, "xmin_m": float(x_m[i_min]),
            "xout_m": xo, "xtop_m": xtop, "xband_m": xband, "rim_band_m": xband - xtop,
            "contrast_fall": T - M, "contrast_rise": B - M}


# Calibration (public simulator, engine mode, fable/work/cone_fit.py and cone_loo.py): 12 seeds (501-512) with the
# cone flaw, 4.3 to 9.2 degrees, test pitch 300 to 760 nm, 30000x (pixel 4.13 nm), backscattered electron detector,
# tilt 0, 5.5 kV, spot 5, dwell 1 us (the slope shading depends on the beam voltage: measure at these settings).
# The horizontal run h tan(cone) is the mean of two straight-line fits [m]: one on the 10-90 % fall width and
# one on the distance from the bright rim (just inside the top edge) to the centre of the dark band. Leave-one-seed-out
# angle error: root mean square 10.4 %, largest 24 %, 9 of 12 seeds within 10 %. Pixel-size dependent: valid at about
# 30000x only. At 60000x a frame holds too few whole pillars when the pitch is 0.5 um or more.
CONE_CAL = {"w1090": (2.1812, -12.6068e-9), "rim_band": (1.3885, -25.9052e-9), "rel_sigma": 0.104,
            "pixel_range_m": (3.5e-9, 4.8e-9)}


def cone_angle(frame: np.ndarray, pixel_m: float, detector: str = "bse", height_m: float = 0.6e-6,
               min_pillars: int = 4, min_contrast: float = 0.03, period_m: float | None = None) -> Measurement:
    """Sidewall angle [rad] of the test-area pillars from a top-down frame (tilt 0) at about 30000x (pixel 3.5 to
    4.8 nm), backscattered electron detector. info: period_m, pillars, radius_m (x50: the middle of the fall lies at
    the pillar radius), run_m (h tan(cone)), the fall widths and the two runs it averages."""
    det = (detector or "").lower()
    if det not in ("bse", ""):
        return Measurement(float("nan"), 1.0, False, "detector_not_calibrated", {"detector": det})
    pp = pillar_profile(frame, pixel_m, period_m)   # period_m: e.g. lattice_contrast's, when charging fools lattice_period
    if pp is None:
        return Measurement(float("nan"), 1.0, False, "no_lattice")
    x, f, n, period = pp
    fw = fall_widths(x, f)
    info = {"period_m": period, "pillars": n, "radius_m": fw["x50_m"], "pixel_m": pixel_m, **fw}
    if not (np.isfinite(fw["w1090_m"]) and np.isfinite(fw["rim_band_m"])) or fw["contrast_fall"] < min_contrast:
        return Measurement(float("nan"), 1.0, False, "no_sidewall", info)
    a1, b1 = CONE_CAL["w1090"]
    a2, b2 = CONE_CAL["rim_band"]
    r1, r2 = a1 * fw["w1090_m"] + b1, a2 * fw["rim_band_m"] + b2
    run = 0.5 * (r1 + r2)
    info.update(run_m=run, run_w1090_m=r1, run_rim_band_m=r2)
    theta = math.atan(max(run, 0.0) / height_m)
    lo, hi = CONE_CAL["pixel_range_m"]
    if n < min_pillars:
        return Measurement(theta, CONE_CAL["rel_sigma"], False, "few_pillars", info)
    if not lo <= pixel_m <= hi:
        return Measurement(theta, CONE_CAL["rel_sigma"], False, "outside_calibration", info)
    if run <= 0:
        return Measurement(theta, 1.0, False, "no_sidewall", info)
    return Measurement(theta, CONE_CAL["rel_sigma"], True, "", info)


def lattice_contrast(frame: np.ndarray, pixel_m: float, period_range_m: tuple[float, float] = (0.25e-6, 0.9e-6)) -> tuple[float, float]:
    """(contrast, period [m]) of a pillar lattice: the highest normalised autocorrelation at a shift of 0.25 to 0.9 um,
    more than 14 degrees from the horizontal shift axis (scan-line streaks and bands correlate along it). A focus score for the test area: it falls to
    about zero when the lattice blurs out, where the gradient energy of the frame is dominated by noise."""
    a = as_float(frame)
    a = destreak(a, native_step(a))
    # band-pass for pillar-sized structure: noise below 20 nm and charging gradients above 150 nm are removed
    b = ndi.gaussian_filter(a, max(0.7, 20e-9 / pixel_m)) - ndi.gaussian_filter(a, max(2.0, 150e-9 / pixel_m))
    ac = np.fft.fftshift(np.fft.irfft2(np.abs(np.fft.rfft2(b)) ** 2, s=b.shape))
    cy, cx = ac.shape[0] // 2, ac.shape[1] // 2
    ac = ac / max(float(ac[cy, cx]), 1e-30)
    yy, xx = np.mgrid[: ac.shape[0], : ac.shape[1]]
    r = np.hypot(yy - cy, xx - cx) * pixel_m
    m = (r >= period_range_m[0]) & (r <= period_range_m[1]) & (np.abs(yy - cy) >= np.maximum(3.0, 0.25 * np.abs(xx - cx)))
    if not m.any():
        return 0.0, float("nan")
    j = int(np.argmax(np.where(m, ac, -np.inf)))
    return float(ac.ravel()[j]), float(r.ravel()[j])
