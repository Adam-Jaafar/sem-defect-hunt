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
