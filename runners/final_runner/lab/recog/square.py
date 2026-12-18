"""Side length of a square patch without pillars inside the pillar array of the metalens (hunt-patch-unetched).

Three edge definitions are measured, because the appearance of the real patch is not known yet. The value
returned is the film edge:

* film edge: where the image stops being flat at the film level. The profile of |image - film level|,
  averaged along an edge, is noise inside and large outside, whatever the mean level of the array.
* texture edge: where the pillar texture starts. Local roughness (standard deviation in a small window)
  is low on the flat film and high on the array; each of the four edges is the half-level crossing of the
  roughness profile averaged along that edge. This edge lies between the film edge and the rim of the first
  pillars, so the texture side exceeds the film side by at most (pitch - pillar diameter).
* level edge: where the mean grey level leaves the film level (first dark gap beside the film), if there is
  such a step.

The array pitch is measured from the autocorrelation of the texture, so that the possible offset between
the definitions (one pitch at most) can be stated with the result.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage as ndi

from .core import Measurement, as_float, destreak, native_step, stage_delta


def roughness(a: np.ndarray, win: int) -> np.ndarray:
    m = ndi.uniform_filter(a, win)
    return np.sqrt(np.maximum(ndi.uniform_filter(a * a, win) - m * m, 0.0))


def lattice_pitch_px(a: np.ndarray, max_px: int = 80) -> float:
    """Pitch of a periodic texture [px] from the first off-centre maximum of the autocorrelation (0 if none)."""
    b = a - ndi.uniform_filter(a, 2 * max_px + 1)
    f = np.fft.rfft2(b)
    ac = np.fft.irfft2(f * np.conj(f), s=b.shape)
    ac /= ac[0, 0] + 1e-12
    est = []
    for prof in (ac[0, : max_px + 1], ac[: max_px + 1, 0]):
        d = np.diff(prof)
        up = np.nonzero((d[:-1] > 0) & (d[1:] <= 0))[0] + 1          # local maxima
        up = up[(up >= 3) & (up < prof.size - 1) & (prof[up] > 0.15)]
        if up.size == 0:
            continue
        # walk along the maxima: each is a multiple of the pitch; a higher multiple refines the estimate
        p = 0.0
        for i in (int(j) for j in up):
            den = prof[i - 1] - 2 * prof[i] + prof[i + 1]
            pos = i + (0.5 * (prof[i - 1] - prof[i + 1]) / den if abs(den) > 1e-12 else 0.0)
            if p == 0.0:
                p = pos
                continue
            k = int(round(pos / p))
            if k >= 1 and abs(pos / p - k) < 0.25:
                p = pos / k
        est.append(p)
    return float(np.median(est)) if est else 0.0


def find_flat_patch(frame: np.ndarray, pixel_m: float, min_side_m: float = 2e-6) -> tuple[float, float, float] | None:
    """(u, v, approximate side [px]) of the largest compact low-roughness region that does not touch the border."""
    a = as_float(frame)
    k = native_step(a)
    a = destreak(a, k)
    win = 9 * k
    r = ndi.uniform_filter(roughness(a, win), win)
    lo, hi = np.percentile(r, [3, 60])
    if hi < 1.5 * lo + 1e-4:
        return None
    lab, n = ndi.label(ndi.binary_opening(r < lo + 0.5 * (hi - lo), iterations=2))
    best = None
    H, W = a.shape
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i
        h, w = m.shape
        if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W:
            continue
        side = math.sqrt(float(m.sum()))
        if side * pixel_m < min_side_m or m.sum() / float(h * w) < 0.75 or max(h, w) / float(min(h, w)) > 1.3:
            continue
        if best is None or side > best[2]:
            best = (0.5 * (sl[1].start + sl[1].stop - 1), 0.5 * (sl[0].start + sl[0].stop - 1), side)
    return best


def _half_crossing(prof: np.ndarray, inside_first: bool) -> float:
    """Sub-pixel index where a profile that runs from the inside level to the outside level (or the reverse)
    crosses half way; the crossing nearest to the steepest slope."""
    p = ndi.gaussian_filter1d(prof.astype(np.float64), 1.0)
    n = p.size
    q = max(3, n // 6)
    a, b = np.median(p[:q]), np.median(p[-q:])
    mid = 0.5 * (a + b)
    s = p - mid
    idx = np.nonzero(np.sign(s[1:]) != np.sign(s[:-1]))[0]
    if idx.size == 0 or abs(a - b) < 1e-6:
        return float("nan")
    g = np.abs(np.gradient(ndi.gaussian_filter1d(p, 2.0)))
    i = int(idx[np.argmax(g[idx])])
    return i + (mid - p[i]) / (p[i + 1] - p[i] + 1e-12)


def remove_row_offsets(a: np.ndarray, rows: int = 15) -> np.ndarray:
    """Frame without the offsets of single scan lines. On a charging specimen whole lines come out brighter
    (seen on the real metalens: bright stripes one to three lines high over the full width). The offset of a
    line is its median minus the running median of the line medians over ``rows`` lines."""
    med = np.median(a, axis=1)
    return a - (med - ndi.median_filter(med, size=rows | 1, mode="nearest"))[:, None]


def find_level_square(a: np.ndarray, pixel_m: float, min_side_m: float = 4e-6, max_side_m: float = 120e-6,
                      centre: tuple[float, float] | None = None):
    """(left, right, top, bottom, sign) in pixels of a square that differs from its surroundings in mean grey
    level (sign +1: brighter), or None. Used when the pillars are not resolved: the flat film is then a
    uniform square on a uniform background. Of several squares, the one nearest to ``centre`` (default: the
    frame centre) is taken."""
    H, W = a.shape
    g = ndi.gaussian_filter(a, 2.0)
    bg = float(np.median(g))
    cu, cv = centre if centre is not None else (0.5 * (W - 1), 0.5 * (H - 1))
    best = None
    for sign, ext in ((1, float(np.percentile(g, 99.9))), (-1, float(np.percentile(g, 0.1)))):
        if abs(ext - bg) < 0.02:
            continue
        for frac in (0.35, 0.5, 0.65):
            m = (g - bg) * sign > frac * abs(ext - bg)
            lab, n = ndi.label(ndi.binary_opening(m, iterations=2))
            for i, sl in enumerate(ndi.find_objects(lab), 1):
                h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
                if sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W:
                    continue
                side = 0.5 * (h + w) * pixel_m
                if not (min_side_m <= side <= max_side_m) or max(h, w) / float(min(h, w)) > 1.25:
                    continue
                fill = float((lab[sl] == i).sum()) / (h * w)
                if fill < 0.88:
                    continue
                u, v = 0.5 * (sl[1].start + sl[1].stop - 1), 0.5 * (sl[0].start + sl[0].stop - 1)
                key = (math.hypot(u - cu, v - cv) > 0.5 * max(h, w), -fill)   # one that holds the centre first
                if best is None or key < best[0]:
                    best = (key, (sl[1].start, sl[1].stop - 1, sl[0].start, sl[0].stop - 1, sign))
    return None if best is None else best[1]


def _edge_pairs(a: np.ndarray, lo: int, hi: int, r0: int, r1: int, group: int = 4) -> np.ndarray:
    """Rows r0..r1 of ``a`` in groups of ``group`` lines: for each group the sub-pixel columns where the mean
    profile crosses half way between the inside level and the level outside, at the left and at the right
    edge of a square that spans columns lo..hi. Returns an array (n, 3): row, left, right (nan if not found)."""
    W = a.shape[1]
    side = hi - lo + 1
    reach = int(max(6, 0.35 * side))
    c0, c1 = max(0, lo - reach), min(W, hi + reach + 1)
    out = []
    for r in range(r0, r1 - group + 2, group):
        p = ndi.gaussian_filter1d(a[r:r + group, c0:c1].mean(axis=0).astype(np.float64), 1.0)
        inside = float(np.median(p[lo - c0 + side // 4: hi - c0 - side // 4 + 1]))
        res = [r + 0.5 * (group - 1)]
        for edge, flank in ((lo - c0, p[: max(3, lo - c0 - reach // 3)]), (hi - c0, p[min(p.size - 3, hi - c0 + reach // 3):])):
            if flank.size < 3:
                res.append(float("nan"))
                continue
            mid = 0.5 * (inside + float(np.median(flank)))
            sgn = np.sign(p - mid)
            idx = np.nonzero(sgn[1:] != sgn[:-1])[0]
            idx = idx[np.abs(idx - edge) <= reach // 2]
            if idx.size == 0 or abs(inside - mid) < 1e-4:
                res.append(float("nan"))
                continue
            i = int(idx[np.argmin(np.abs(idx - edge))])
            res.append(c0 + i + (mid - p[i]) / (p[i + 1] - p[i] + 1e-12))
        out.append(res)
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def _robust(x: np.ndarray) -> tuple[float, float, int]:
    """Median, standard error from the median absolute deviation, count; values beyond 3 deviations dropped."""
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan"), float("nan"), int(x.size)
    m = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - m))) + 1e-9
    x = x[np.abs(x - m) <= 3 * s]
    m = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - m))) + 1e-9
    return m, 1.2533 * s / math.sqrt(x.size), int(x.size)


def measure_square_level(frame: np.ndarray, pixel_m: float, centre: tuple[float, float] | None = None,
                         max_spread: float = 0.01) -> Measurement:
    """Side length [m] of a square of uniform grey level on a background of another level (the flat film of
    the metalens at a magnification that does not resolve the pillars).

    value = width along the scan lines (fast scan axis): each group of four lines gives a left and a right
    half-level crossing, and the width is the median of their differences. The height along the slow scan
    axis is measured the same way after the line offsets are removed and is reported in info["height_m"]
    only: on the charging metalens the slow axis is distorted (a team member measured 7 to 25.6 um for a
    22.77 um square there), the fast axis is not.
    info: width_m, height_m, slow_axis_disagreement, width_sigma_m, n_profiles, edge_tilt_rad (slope of the
    left edge against the scan columns), u, v, dx_m, dy_m, sign, mode "level".
    ok requires: square found, at least 60 pixels across, 8 or more line groups, standard error of the width
    below ``max_spread`` of the width, edge tilt below 0.15 rad. (The real frame has a tilt of 0.064 rad:
    the square is sheared by the drift, which leaves the width along a scan line unchanged; a rotation of
    0.15 rad would lengthen it by 1.1 %.)
    """
    raw = as_float(frame)
    k = native_step(raw)
    a = remove_row_offsets(destreak(raw, k))
    box = find_level_square(a, pixel_m, centre=centre)
    if box is None:
        return Measurement(float("nan"), 1.0, False, "no_level_square", {"mode": "level"})
    lo, hi, top, bot, sign = box
    hgt, wid = bot - top + 1, hi - lo + 1
    ex = _edge_pairs(a, lo, hi, top + int(0.15 * hgt), bot - int(0.15 * hgt))
    ey = _edge_pairs(a.T, top, bot, lo + int(0.15 * wid), hi - int(0.15 * wid))
    w, w_se, n = _robust(ex[:, 2] - ex[:, 1])
    h, _h_se, _ = _robust(ey[:, 2] - ey[:, 1])
    if not math.isfinite(w):
        return Measurement(float("nan"), 1.0, False, "edge_not_found", {"mode": "level", "box_px": box[:4]})
    good = np.isfinite(ex[:, 1]) & np.isfinite(ex[:, 2])
    tilt = float(np.polyfit(ex[good, 0], ex[good, 1], 1)[0]) if good.sum() >= 4 else 0.0
    u = float(np.median(0.5 * (ex[good, 1] + ex[good, 2])))
    gy = np.isfinite(ey[:, 1]) & np.isfinite(ey[:, 2])
    v = float(np.median(0.5 * (ey[gy, 1] + ey[gy, 2]))) if gy.any() else 0.5 * (top + bot)
    dx, dy = stage_delta(u, v, pixel_m)
    dis = abs(h - w) / w if math.isfinite(h) else float("nan")
    info = {"mode": "level", "width_m": w * pixel_m, "height_m": h * pixel_m if math.isfinite(h) else None,
            "slow_axis_disagreement": dis, "width_sigma_m": w_se * pixel_m, "n_profiles": n,
            "edge_tilt_rad": math.atan(tilt), "u": u, "v": v, "dx_m": dx, "dy_m": dy, "sign": sign,
            "side_px": w, "box_px": box[:4]}
    reason = ("too_small" if w < 60 else "few_profiles" if n < 8 else "width_scatters" if w_se > max_spread * w
              else "edges_tilted" if abs(math.atan(tilt)) > 0.15 else "")
    return Measurement(w * pixel_m, max(w_se / w, 1.0 / w), reason == "", reason, info)


def measure_square(frame: np.ndarray, pixel_m: float, centre: tuple[float, float] | None = None,
                   approx_side_px: float | None = None, max_disagreement: float = 0.03,
                   mode: str = "auto") -> Measurement:
    """Side length [m] of the flat square around ``centre`` (default: found automatically).

    ``mode`` "lattice": the pillars are resolved and the square is the area without texture (below).
    "level": the pillars are not resolved and the square is a uniform patch of another grey level
    (measure_square_level; this is what the real metalens shows at 800x). "auto": the level measurement
    when the pixel is larger than a third of the pillar pitch and a square of another level is found (with
    its checks in ok and reason), else the lattice measurement, else the level measurement if that passes
    its checks.

    value = film side (mean of width and height), from the profiles of |image - film level|; info: width_m,
    height_m, u, v, dx_m, dy_m (stage step that centres the square), pitch_m, side_texture_m and side_level_m
    (the two other edge definitions, None when not found), edge_used, edges_px. ok requires: four edges found, inside the frame, width and height agree within
    ``max_disagreement``, at least 100 pixels across.
    """
    if mode != "lattice":
        by_level = measure_square_level(frame, pixel_m, centre)
        if mode == "level" or (math.isfinite(by_level.value) and pixel_m > 0.34e-6 / 3.0):
            return by_level                                 # pillars of 0.34 um pitch are not resolved
    a = as_float(frame)
    k = native_step(a)
    a = destreak(a, k)
    H, W = a.shape
    if centre is None or approx_side_px is None:
        f = find_flat_patch(frame, pixel_m)
        if f is None:
            if mode == "auto" and math.isfinite(by_level.value):
                return by_level
            return Measurement(float("nan"), 1.0, False, "no_flat_patch")
        centre = centre or (f[0], f[1])
        approx_side_px = approx_side_px or f[2]
    cu, cv = centre
    pitch = lattice_pitch_px(a[: min(H, 256), : min(W, 256)]) or lattice_pitch_px(a[-256:, -256:])
    win = int(max(5 * k, round(1.5 * pitch))) | 1 if pitch > 0 else 9 * k
    # film edge: where the image stops being "flat at the film level". |a - film level| is small inside (noise
    # only) and large outside whatever the mean level of the array; no window across the edge is needed,
    # because each profile is averaged along the edge.
    q4 = int(0.25 * approx_side_px)
    core = a[int(max(0, cv - q4)): int(cv + q4) + 1, int(max(0, cu - q4)): int(cu + q4) + 1]
    film_level = float(np.median(core))
    feats = {"film": np.abs(a - film_level), "texture": roughness(a, win),
             "level": ndi.uniform_filter(a, max(3, int(round(pitch)) | 1) if pitch > 0 else 5)}
    half, span, reach = 0.5 * approx_side_px, int(0.3 * approx_side_px), int(max(3 * win, 0.3 * approx_side_px))
    out = {}
    for name, f in feats.items():
        e = {}
        for side, sgn, horiz in (("left", -1, True), ("right", 1, True), ("top", -1, False), ("bottom", 1, False)):
            c = (cu if horiz else cv) + sgn * half
            lim = W if horiz else H
            i0, i1 = int(max(0, c - reach)), int(min(lim, c + reach))
            if horiz:
                prof = f[int(max(0, cv - span)): int(min(H, cv + span)), i0:i1].mean(axis=0)
            else:
                prof = f[i0:i1, int(max(0, cu - span)): int(min(W, cu + span))].mean(axis=1)
            e[side] = i0 + _half_crossing(prof, sgn > 0) if prof.size > 8 else float("nan")
        out[name] = e
    def side_of(e: dict) -> float | None:
        if not all(math.isfinite(x) for x in e.values()):
            return None
        return 0.5 * ((e["right"] - e["left"]) + (e["bottom"] - e["top"]))

    used = "film" if side_of(out["film"]) is not None else "texture"
    t = out[used]
    if not all(math.isfinite(x) for x in t.values()):
        if mode == "auto" and math.isfinite(by_level.value):
            return by_level
        return Measurement(float("nan"), 1.0, False, "edge_not_found", {"edges_px": out})
    wpx, hpx = t["right"] - t["left"], t["bottom"] - t["top"]
    side = 0.5 * (wpx + hpx)
    dis = abs(wpx - hpx) / max(side, 1e-9)
    u, v = 0.5 * (t["left"] + t["right"]), 0.5 * (t["top"] + t["bottom"])
    lv = out["level"]
    side_level = (0.5 * ((lv["right"] - lv["left"]) + (lv["bottom"] - lv["top"])) * pixel_m
                  if all(math.isfinite(x) for x in lv.values()) else None)
    if side_level is not None and abs(side_level / (side * pixel_m) - 1.0) > 0.2:
        side_level = None                                   # the level profile locked on something else
    dx, dy = stage_delta(u, v, pixel_m)
    s_tex = side_of(out["texture"])
    info = {"width_m": wpx * pixel_m, "height_m": hpx * pixel_m, "u": u, "v": v, "dx_m": dx, "dy_m": dy,
            "pitch_m": pitch * pixel_m, "side_level_m": side_level, "edges_px": out, "side_px": side,
            "disagreement": dis, "edge_used": used, "film_level": film_level,
            "side_texture_m": None if s_tex is None else s_tex * pixel_m}
    inside = min(t["left"], t["top"]) > win and t["right"] < W - win and t["bottom"] < H - win
    ok = inside and dis <= max_disagreement and side >= 100
    reason = "" if ok else "touches_border" if not inside else "width_height_disagree" if dis > max_disagreement else "too_small"
    if not ok and mode == "auto" and by_level.ok:
        return by_level
    if not side > 0:
        return Measurement(float("nan"), 1.0, False, "edge_not_found", info)
    return Measurement(side * pixel_m, max(dis, 2.0 / max(side, 1.0)), ok, reason, info)


def render_lattice_patch(shape: tuple[int, int], pixel_m: float, side_m: float, pitch_m: float = 0.34e-6,
                         pillar_d_m: float = 0.2e-6, centre: tuple[float, float] | None = None, blur_m: float = 8e-9,
                         noise: float = 0.05, levels=(0.2, 0.65, 0.6), rng: np.random.Generator | None = None,
                         lattice_phase: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Pillar array (discs on a square lattice) with a flat film square. levels = (floor, pillar top, film).
    The film covers the square exactly; pillars whose centre lies inside it are absent."""
    rng = rng or np.random.default_rng(0)
    H, W = shape
    ss = 2
    cu, cv = centre or (W / 2.0, H / 2.0)
    v, u = (np.mgrid[: H * ss, : W * ss] + 0.5) / ss - 0.5
    x, y = (u - cu) * pixel_m, (v - cv) * pixel_m
    fx = (x / pitch_m - lattice_phase[0]) % 1.0 - 0.5
    fy = (y / pitch_m - lattice_phase[1]) % 1.0 - 0.5
    pillar = (fx * fx + fy * fy) * pitch_m ** 2 <= (0.5 * pillar_d_m) ** 2
    # centre of the lattice cell each point belongs to: no pillar if that centre is inside the square
    cx = (np.floor(x / pitch_m - lattice_phase[0]) + 0.5 + lattice_phase[0]) * pitch_m
    cy = (np.floor(y / pitch_m - lattice_phase[1]) + 0.5 + lattice_phase[1]) * pitch_m
    pillar &= ~((np.abs(cx) <= 0.5 * side_m) & (np.abs(cy) <= 0.5 * side_m))
    film = (np.abs(x) <= 0.5 * side_m) & (np.abs(y) <= 0.5 * side_m)
    img = np.where(film, levels[2], np.where(pillar, levels[1], levels[0])).astype(np.float32)
    img = img.reshape(H, ss, W, ss).mean(axis=(1, 3))
    img = ndi.gaussian_filter(img, max(0.3, blur_m / pixel_m))
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 1).astype(np.float32)
