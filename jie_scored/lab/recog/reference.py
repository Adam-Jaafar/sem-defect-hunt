"""Golden-reference comparison: register a live frame to a defect-free atlas and subtract.

The specimen layout is lithographic: the same design sits at the same stage coordinates in every
session (stage X, Y move with the rotation axis, so a levelled frame shows the design in its own
orientation whatever ``rot`` is). An atlas of sandbox frames taken at known stage positions therefore
predicts what a defect-free live frame must look like; what is left after subtraction is the defect
(plus dust, plus our own contamination marks).

Coordinates. A frame centred at stage (X, Y) with pixel p shows at pixel (u, v) the feature whose
"feature coordinate" (the stage position that centres it) is
    Xf = X - (u - 511.5) p ,  Yf = Y - (v - 383.5) p .
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .core import CENTRE_U, CENTRE_V, HEIGHT, WIDTH, as_float, destreak, native_step, noise_sigma, phase_shift, xcorr_shift_info


@dataclass
class Tile:
    img: np.ndarray       # float32, destreaked
    x: float              # stage X of the tile centre [m]
    y: float
    pixel: float
    name: str = ""
    group: str = ""       # one group per (specimen seed): groups are alternative references of the same place


class Atlas:
    """Frames of one specimen under one imaging condition (detector, voltage), levelled, tilt 0."""

    def __init__(self, tiles: list[Tile]) -> None:
        self.tiles = tiles

    @classmethod
    def merge(cls, *atlases: "Atlas") -> "Atlas":
        return cls([t for a in atlases for t in a.tiles])

    @property
    def groups(self) -> list[str]:
        return sorted({t.group for t in self.tiles})

    @classmethod
    def from_dir(cls, directory: str | Path, select: Callable[[dict], bool] | None = None,
                 group: str | None = None) -> "Atlas":
        """Load frames written by the sandbox capture scripts (PNG + meta.json with controls / readouts).
        ``group`` defaults to the directory name (one directory per specimen seed)."""
        d = Path(directory)
        group = d.name if group is None else group
        tiles = []
        for f in json.loads((d / "meta.json").read_text())["frames"]:
            c, r = f.get("controls") or {}, f.get("readouts") or {}
            if select is not None and not select(f):
                continue
            if abs(float(c.get("tilt", 0.0))) > 1e-6:
                continue
            if abs(math.sin(float(c.get("srot", 0.0)) + float(c.get("rot", 0.0)))) > 1e-3:
                continue                                   # not levelled
            a = as_float(np.asarray(Image.open(d / f["file"])))
            tiles.append(Tile(destreak(a, native_step(a)), float(c["stageX"]), float(c["stageY"]),
                              float(r["pixel"]), f["file"], group))
        return cls(tiles)

    def positions(self, group: str | None = None) -> list[tuple[float, float, float]]:
        """(stage x, stage y, magnification) of the tiles (of one group, default the first): survey exactly
        there, so that the live frame and its reference have the same pixel grid and magnification."""
        g = self.groups[0] if group is None and self.tiles else group
        seen, out = set(), []
        for t in self.tiles:
            key = (round(t.x * 1e7), round(t.y * 1e7), round(t.pixel * 1e11))
            if t.group == g and key not in seen:
                seen.add(key)
                out.append((t.x, t.y, 0.127 / t.pixel / WIDTH))
        return out

    def coverage(self, x: float, y: float, pixel: float, tile: Tile) -> float:
        """Fraction of a live frame at (x, y, pixel) that lies inside ``tile``."""
        hw, hh = 0.5 * WIDTH * pixel, 0.5 * HEIGHT * pixel
        tw, th = 0.5 * WIDTH * tile.pixel, 0.5 * HEIGHT * tile.pixel
        ox = max(0.0, min(x + hw, tile.x + tw) - max(x - hw, tile.x - tw))
        oy = max(0.0, min(y + hh, tile.y + th) - max(y - hh, tile.y - th))
        return ox * oy / (4.0 * hw * hh)

    def render_groups(self, x: float, y: float, pixel: float, max_ratio: float = 4.0,
                      min_cover: float = 0.6) -> list[tuple[np.ndarray, np.ndarray, Tile]]:
        """One reference per group (seed) that covers the frame: alternative views of the same place."""
        out = []
        for g in self.groups:
            r = Atlas([t for t in self.tiles if t.group == g]).render(x, y, pixel, max_ratio, min_cover)
            if r is not None:
                out.append(r)
        return out

    def render(self, x: float, y: float, pixel: float, max_ratio: float = 4.0,
               min_cover: float = 0.4) -> tuple[np.ndarray, np.ndarray, Tile] | None:
        """Reference image for a live frame centred at stage (x, y) with pixel size ``pixel``.

        Uses the tile with the best coverage among those whose pixel is at most ``max_ratio`` times
        coarser than the live pixel (finest such tile wins when coverage ties within 5 %). Returns
        (reference, valid mask, tile) or None when nothing covers at least ``min_cover`` of the frame.
        """
        best, best_key = None, None
        for t in self.tiles:
            if t.pixel > max_ratio * pixel:
                continue
            cov = self.coverage(x, y, pixel, t)
            if cov < min_cover:
                continue
            key = (round(cov / 0.05), -t.pixel)
            if best_key is None or key > best_key:
                best, best_key = t, key
        if best is None:
            return None
        t = best
        vv, uu = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
        u0 = CENTRE_U + ((uu - CENTRE_U) * pixel - (x - t.x)) / t.pixel
        v0 = CENTRE_V + ((vv - CENTRE_V) * pixel - (y - t.y)) / t.pixel
        src = t.img
        if pixel > 1.5 * t.pixel:                          # live is coarser: low-pass the tile first
            src = ndi.gaussian_filter(src, 0.5 * pixel / t.pixel)
        ref = ndi.map_coordinates(src, [v0, u0], order=1, mode="nearest")
        valid = (u0 >= 0) & (u0 <= WIDTH - 1) & (v0 >= 0) & (v0 <= HEIGHT - 1)
        return ref.astype(np.float32), valid, t


@dataclass
class Diff:
    pos: np.ndarray        # live brighter than the reference allows, in units of the noise sigma
    neg: np.ndarray        # live darker than the reference allows
    valid: np.ndarray
    shift: tuple[float, float]
    corr: float            # phase-correlation peak of the registration (0..1)
    gain: float
    offset: float
    sigma: float
    blur: float = 0.0      # Gaussian sigma [px] applied to the reference to match the live frame
    resid: np.ndarray | None = None   # signed (live - reference) / sigma, no tolerance envelope
    flat: np.ndarray | None = None    # reference is locally uniform here (no design edge within the tolerance)
    noisy: np.ndarray | None = None   # live frame is not clipped to black or white here (it carries noise)
    reg: dict | None = None           # registration details: kappa_u, kappa_v, ok_u, ok_v, alias_u, alias_v


def _edges(a: np.ndarray, s: float = 1.5) -> np.ndarray:
    g = ndi.gaussian_filter(a, s)
    return np.hypot(ndi.sobel(g, 1), ndi.sobel(g, 0))


def _robust_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """y = gain * x + offset by reweighted least squares; third value: robust residual spread."""
    gain, offset, s = 1.0, 0.0, 1.0
    if x.size < 100 or x.std() < 1e-4:
        return gain, offset, float(1.4826 * np.median(np.abs(y - x)) + 1e-6)
    w = np.ones_like(x)
    for _ in range(3):
        sw = w.sum()
        mx, my = (w * x).sum() / sw, (w * y).sum() / sw
        gain = float((w * (x - mx) * (y - my)).sum() / max((w * (x - mx) ** 2).sum(), 1e-12))
        offset = float(my - gain * mx)
        res = y - (gain * x + offset)
        s = float(1.4826 * np.median(np.abs(res)) + 1e-6)
        w = 1.0 / (1.0 + (res / (2.5 * s)) ** 2)
    return gain, offset, s


def golden_diff(live: np.ndarray, ref: np.ndarray, valid: np.ndarray | None = None, tol_px: int = 2,
                smooth: float = 1.0, max_shift: float = 80.0, edge_sigma: float = 1.5,
                match_blur: bool = False, method: str = "xcorr") -> Diff:
    """Residual of a live frame against its registered, intensity-matched reference.

    Registration: cross-correlation of edge-strength images (insensitive to gain, offset and to which
    material is brighter; ``method="phase"`` uses phase correlation, sharper but only for a reference of
    the same resolution and detector). Intensity match: robust straight line live = gain * ref + offset.
    Tolerance: a pixel is compared with the minimum and maximum of the reference within ``tol_px``,
    so that a residual registration error of that size leaves no edge ghosts.
    ``match_blur``: the live frame may be less sharp than the reference (survey before focusing); the
    reference is blurred by the Gaussian that leaves the smallest robust residual.
    """
    a = as_float(live)
    a = destreak(a, native_step(a))
    if valid is None:
        valid = np.ones(a.shape, bool)
    ea, er = _edges(a, edge_sigma), _edges(ref, edge_sigma)
    reg = None
    if method == "phase":
        du, dv, corr = phase_shift(er, ea, max_shift=max_shift)
    else:
        reg = xcorr_shift_info(er, ea, max_shift=max_shift)
        du, dv, corr = reg["du"], reg["dv"], reg["ncc"]
        # An axis the pattern does not constrain (lines along it) would get a shift made of noise: keep 0 there.
        if reg["det_u"] != reg["det_v"]:
            du, dv = (du if reg["det_u"] else 0.0), (dv if reg["det_v"] else 0.0)
    r = ndi.shift(ref, (dv, du), order=1, mode="nearest")
    val = ndi.shift(valid.astype(np.float32), (dv, du), order=0, mode="constant", cval=0.0) > 0.5
    a_s = ndi.gaussian_filter(a, smooth) if smooth > 0 else a
    m = val & (a > 0.01) & (a < 0.99)
    if m.sum() < 500:
        m = val
    ya = a_s[m][::7]
    best = None
    for sb in ((0.0, 1.5, 3.0, 5.0, 8.0, 12.0) if match_blur else (0.0,)):
        r_s = ndi.gaussian_filter(r, math.hypot(smooth, sb)) if (smooth > 0 or sb > 0) else r
        gain, offset, spread = _robust_line(r_s[m][::7], ya)
        if best is None or spread < 0.97 * best[0]:
            best = (spread, sb, r_s, gain, offset)
    _, blur, r_s, gain, offset = best
    rm = np.clip(gain * r_s + offset, 0.0, 1.0)
    k = 2 * int(tol_px) + 1
    hi = ndi.maximum_filter(rm, size=k)
    lo = ndi.minimum_filter(rm, size=k)
    sig = max(noise_sigma(a) / max(1.0, 2.0 * math.sqrt(math.pi) * smooth), 1e-4)   # white noise after the Gaussian
    sig = math.hypot(sig, abs(gain) * noise_sigma(ref) / max(1.0, 2.0 * math.sqrt(math.pi) * math.hypot(smooth, blur)))
    pos = np.where(val, np.maximum(a_s - hi, 0.0), 0.0) / sig
    neg = np.where(val, np.maximum(lo - a_s, 0.0), 0.0) / sig
    span = float(np.percentile(rm[::5, ::5], 99) - np.percentile(rm[::5, ::5], 1)) + 1e-6
    r2 = ndi.gaussian_filter(rm, 2.0)
    k2 = 2 * int(tol_px) + 5
    flat = val & ((ndi.maximum_filter(r2, size=k2) - ndi.minimum_filter(r2, size=k2)) < 0.12 * span)
    noisy = val & (a > 0.004) & (a < 0.996)
    resid = np.where(val, (a_s - rm) / sig, 0.0)
    # The frame noise is not white (the smoothing removes less than assumed) and the reference adds its own.
    # Calibrate on the residual itself, over the uniform, unclipped part: robust, so a defect does not count.
    cal = flat & noisy
    if cal.sum() > 5000:
        z = resid[cal][::3]
        s_emp = float(1.4826 * np.median(np.abs(z - np.median(z))))
        if s_emp > 1.0:
            sig *= s_emp
            pos, neg, resid = pos / s_emp, neg / s_emp, resid / s_emp
    return Diff(pos.astype(np.float32), neg.astype(np.float32), val, (du, dv), corr, gain, offset, sig, blur,
                resid.astype(np.float32), flat, noisy, reg)


def line_candidates(d: Diff, pixel_m: float, sign: str = "neg", width_m: tuple[float, float] = (0.1e-6, 1.0e-6),
                    min_length_m: float = 2.0e-6, k_sigma: float = 5.0, min_elong: float = 3.0) -> list[dict]:
    """Thin lines in the signed residual inside locally uniform parts of the reference (a crack in a pad,
    a scratch): ridge filter (largest Hessian eigenvalue, lines only) at a few scales, thresholded at
    ``k_sigma`` robust standard deviations of its own response, then elongated connected components.

    Returns dicts with u, v (middle of the line), length_m, width_m, angle_rad, peak (response in standard
    deviations), sum; strongest first. Integrating along the line is what makes a line of sub-pixel width
    detectable, which the tolerance envelope of ``diff_candidates`` cannot.
    """
    if d.resid is None or d.flat is None:
        return []
    r = d.resid if sign == "neg" else -d.resid               # make the wanted line dark
    inner = ndi.binary_erosion(d.flat, iterations=2)
    if inner.sum() < 2000:
        return []
    s_lo = max(1.0, 0.5 * width_m[0] / pixel_m)
    s_hi = max(s_lo, min(6.0, 0.5 * width_m[1] / pixel_m))
    resp = np.zeros(r.shape, np.float32)
    for sg in np.unique(np.round(np.geomspace(s_lo, s_hi, 3), 1)):
        hxx = ndi.gaussian_filter(r, sg, order=(0, 2))
        hyy = ndi.gaussian_filter(r, sg, order=(2, 0))
        hxy = ndi.gaussian_filter(r, sg, order=(1, 1))
        tr, det = hxx + hyy, hxx * hyy - hxy * hxy
        disc = np.sqrt(np.maximum(0.25 * tr * tr - det, 0.0))
        l1, l2 = 0.5 * tr + disc, 0.5 * tr - disc
        lineness = np.maximum(l1, 0.0) * (1.0 - np.clip(np.maximum(l2, 0.0) / (l1 + 1e-9), 0.0, 1.0))
        # noise scale: spread of one Hessian component (zero-mean, symmetric) where the frame is not clipped
        sel = inner & d.noisy if d.noisy is not None and (inner & d.noisy).sum() > 3000 else inner & (hxx != 0)
        h = hxx[sel][::3]
        z = lineness / (1.4826 * float(np.median(np.abs(h - np.median(h)))) + 1e-9)
        resp = np.maximum(resp, z.astype(np.float32))
    resp = np.where(inner, resp, 0.0)
    # hysteresis: strong seeds, grown along weaker response
    weak = resp > 0.5 * k_sigma
    lab, n = ndi.label(ndi.binary_closing(weak, structure=np.ones((3, 3), bool)) & inner, structure=np.ones((3, 3), bool))
    if n == 0:
        return []
    strong = np.unique(lab[resp > k_sigma])
    out = []
    objs = ndi.find_objects(lab)
    for i in strong[strong > 0]:
        sl = objs[i - 1]
        m = lab[sl] == i
        if m.sum() < 6:
            continue
        yy, xx = np.nonzero(m)
        w = resp[sl][m]
        pts = np.column_stack([xx + sl[1].start, yy + sl[0].start]).astype(np.float64)
        c = np.average(pts, axis=0, weights=w)
        ev, evec = np.linalg.eigh(np.cov((pts - c).T, aweights=w) + np.eye(2) * 1e-6)
        axis = evec[:, 1]
        t = (pts - c) @ axis
        length = float(t.max() - t.min()) + 1.0
        width = float(4.0 * math.sqrt(max(ev[0], 1e-9))) + 1.0
        if length * pixel_m < min_length_m or length < min_elong * width:
            continue
        t_mid = 0.5 * (t.max() + t.min())
        near = np.abs(t - t_mid) <= max(1.5, 0.05 * length)
        mid = np.average(pts[near], axis=0, weights=w[near])
        out.append({"u": float(mid[0]), "v": float(mid[1]), "length_m": length * pixel_m, "width_m": width * pixel_m,
                    "angle_rad": float(math.atan2(axis[1], axis[0])), "peak": float(w.max()), "sum": float(w.sum()),
                    "n": int(m.sum())})
    out.sort(key=lambda e: -e["sum"])
    return out


def matched_candidates(d: Diff, pixel_m: float, sign: str = "pos", size_m: float = 1.0e-6, k_sigma: float = 6.0,
                       scales: tuple[float, ...] = (0.5, 1.0, 2.0)) -> list[dict]:
    """Compact objects in the uniform parts of the reference, by a matched filter on the signed residual.

    The residual is averaged with Gaussians of about the expected object size (normalised convolution over
    the uniform area, so design edges do not leak in) and each scale is divided by its own robust spread.
    Compared with ``diff_candidates`` there is no tolerance envelope to exceed and the whole object area is
    integrated, so smaller and fainter objects are found; near design edges only ``diff_candidates`` works.
    Returns dicts like ``diff_candidates`` (peak = matched z-score).
    """
    if d.resid is None or d.flat is None:
        return []
    m = ndi.binary_erosion(d.flat, iterations=1)
    if m.sum() < 3000:
        return []
    mf = m.astype(np.float32)
    r = np.where(m, d.resid if sign == "pos" else -d.resid, 0.0).astype(np.float32)
    best = np.zeros(r.shape, np.float32)
    for sc in scales:
        sg = max(0.8, sc * size_m / pixel_m / 2.355)
        w = ndi.gaussian_filter(mf, sg)
        z = np.where(m & (w > 0.6), ndi.gaussian_filter(r, sg) / np.maximum(w, 0.6), 0.0)
        v = z[m & (w > 0.6)][::3]
        if v.size < 500:
            continue
        # spread of the filtered noise, but never below half of what white noise of unit variance would
        # leave: a residual with (almost) no noise, e.g. a frame compared with itself, must not be amplified
        spread = max(1.4826 * float(np.median(np.abs(v - np.median(v)))), 0.5 / (2.0 * math.sqrt(math.pi) * sg))
        z = (z - np.median(v)) / spread
        best = np.maximum(best, np.where(m & (w > 0.6), z, 0.0))
    lab, n = ndi.label(best > 0.6 * k_sigma)
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        seg = np.where(lab[sl] == i, best[sl], 0.0)
        pk = float(seg.max())
        if pk < k_sigma:
            continue
        yy, xx = np.nonzero(seg > 0.5 * pk)
        wt = seg[yy, xx]
        h, w_ = seg.shape
        out.append({"u": float((xx * wt).sum() / wt.sum()) + sl[1].start, "v": float((yy * wt).sum() / wt.sum()) + sl[0].start,
                    "n": int((lab[sl] == i).sum()), "peak": pk, "sum": float(seg.sum()), "w": w_, "h": h,
                    "aspect": max(h, w_) / max(1.0, min(h, w_)), "fill": float((lab[sl] == i).mean())})
    out.sort(key=lambda e: -e["peak"])
    return out


def locate_in_zoom(zoom_frame: np.ndarray, zoom_pixel: float, zoom_xy: tuple[float, float],
                   survey_frame: np.ndarray, survey_pixel: float, survey_xy: tuple[float, float],
                   cand_uv: tuple[float, float], max_shift_m: float = 3e-6, min_ncc: float = 0.3) -> dict:
    """Where a candidate found in a survey frame lies in a frame taken afterwards at higher magnification.

    No atlas is needed: the survey frame itself is the reference. The zoomed frame is registered against the
    survey frame rendered at the zoom position (edge cross-correlation, which works across magnifications for
    registration even though the grey-level comparison does not). The result removes the error of the stage
    move and of the pixel scale between survey and zoom, to about half a survey pixel.

    Returns u, v (candidate position in the zoomed frame), dx_m, dy_m (stage step that centres it),
    det = (x, y) whether the pattern constrained each axis (an axis that is not keeps the nominal position),
    alias = (x, y), ncc, in_view. A registration with ncc below min_ncc is not used at all (det false on both
    axes): on real frames every wrong offset (50 to 270 pixels, all with a defocused frame in the pair) had
    ncc 0.28 or less, every correct one 0.34 or more. Verified on real frames for magnification ratios of 3
    and 10 with focused frames; go up in steps of about 3. The search range is the smaller of max_shift_m and
    300 pixels of the zoomed frame; an offset within 15 % of that border is not used either.

    Both frames must be in focus. A frame 300 um out of focus is displaced by about 1.1 um against the
    focused frame of the same stage position (measured at 500x and 1500x, both detectors), so an offset
    taken from a frame that is not focused carries that displacement.
    """
    a = as_float(zoom_frame)
    a = destreak(a, native_step(a))
    sv = as_float(survey_frame)
    tile = Tile(destreak(sv, native_step(sv)), float(survey_xy[0]), float(survey_xy[1]), float(survey_pixel), "survey")
    ratio = survey_pixel / zoom_pixel
    xf = survey_xy[0] - (cand_uv[0] - CENTRE_U) * survey_pixel          # feature coordinate of the candidate
    yf = survey_xy[1] - (cand_uv[1] - CENTRE_V) * survey_pixel
    u = CENTRE_U + (zoom_xy[0] - xf) / zoom_pixel                       # nominal position in the zoomed frame
    v = CENTRE_V + (zoom_xy[1] - yf) / zoom_pixel
    out = {"det": (False, False), "alias": (0.0, 0.0), "ncc": 0.0, "shift_px": (0.0, 0.0)}
    rr = Atlas([tile]).render(zoom_xy[0], zoom_xy[1], zoom_pixel, max_ratio=1e9, min_cover=0.5)
    if rr is not None:
        ref, _, _ = rr
        s = max(1.5, 0.6 * ratio)
        ms = min(300.0, max_shift_m / zoom_pixel)
        reg = xcorr_shift_info(_edges(ref, s), _edges(a, s), max_shift=ms, probe=max(3, int(round(1.5 * s))))
        good = reg["ncc"] >= min_ncc
        # an offset at the border of the search range means the true one may lie outside it
        det = (bool(reg["det_u"] and good and abs(reg["du"]) < 0.85 * ms),
               bool(reg["det_v"] and good and abs(reg["dv"]) < 0.85 * ms))
        du, dv = (reg["du"] if det[0] else 0.0), (reg["dv"] if det[1] else 0.0)
        u, v = u + du, v + dv
        out.update(det=det, alias=(reg["alias_u"], reg["alias_v"]), ncc=reg["ncc"], shift_px=(du, dv))
    out.update(u=float(u), v=float(v), dx_m=-(u - CENTRE_U) * zoom_pixel, dy_m=-(v - CENTRE_V) * zoom_pixel,
               in_view=bool(0 <= u < WIDTH and 0 <= v < HEIGHT))
    return out


def exclude_from_atlas(atlas: Atlas, stage_xy: tuple[float, float], pixel_m: float, level: float = 0.25,
                       grow_px: float | None = None, min_cover: float = 0.5, d_min_m: float = 3.0e-6,
                       d_max_m: float = 40e-6, scale: float = 1.0023) -> np.ndarray | None:
    """Boolean mask of the bright design features in a frame centred at ``stage_xy`` with pixel ``pixel_m``,
    for ``find_particles(..., exclude=mask)``. None when the atlas covers less than ``min_cover`` of the frame.

    Every tile that overlaps the frame is used, so a 100x survey frame can be masked from 300x tiles (the
    bright fraction is averaged down; fine for a mask, not for a grey-level comparison). A tile contributes
    the pixels above ``level`` between its background and its brightest level, the same rule and lowest
    level as the particle finder, so whatever the finder can cut out of the layout lies inside the mask.
    With several groups (seeds) a pixel is masked only if every group that covers it is bright there:
    layout is in all seeds, loose debris of the reference in one. With a single group the debris of that
    seed is masked too. Pixels the atlas does not cover are not masked. ``scale``: measured ratio between
    pixel offsets and commanded stage units. ``grow_px`` (default 2 pixels or 1.5 um, whichever is more)
    absorbs the stage error. Enclosed holes of the mask up to the area of a particle of ``d_max_m`` are
    filled: the finder fills holes too, so a design ring whose inside is dark (the hub of a gear in the
    secondary electron image) reaches it as a disc. Larger enclosed areas stay open.
    """
    x, y = stage_xy
    vv, uu = np.mgrid[:HEIGHT, :WIDTH].astype(np.float32)
    half_w, half_h = 0.5 * WIDTH * pixel_m, 0.5 * HEIGHT * pixel_m
    per_group: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for t in atlas.tiles:
        if abs(t.x - x) > half_w + 0.5 * WIDTH * t.pixel or abs(t.y - y) > half_h + 0.5 * HEIGHT * t.pixel:
            continue
        g = ndi.uniform_filter(t.img, 3, mode="nearest")
        bg = float(np.median(g))
        n_top = max(5, int(0.2 * (d_min_m / t.pixel) ** 2))
        flat = g.ravel()
        hi = max(float(np.partition(flat, flat.size - n_top)[flat.size - n_top]), float(np.percentile(g, 99.9)))
        bright = (g > bg + level * (hi - bg)).astype(np.float32) if hi - bg >= 0.08 else np.zeros_like(g)
        ratio = pixel_m / t.pixel
        if ratio > 1.5:
            bright = ndi.uniform_filter(bright, int(round(ratio)), mode="nearest")
        ut = CENTRE_U + ((uu - CENTRE_U) * pixel_m - (x - t.x) / scale) / t.pixel
        vt = CENTRE_V + ((vv - CENTRE_V) * pixel_m - (y - t.y) / scale) / t.pixel
        inside = (ut >= 0) & (ut <= WIDTH - 1) & (vt >= 0) & (vt <= HEIGHT - 1)
        if not inside.any():
            continue
        val = np.where(inside, ndi.map_coordinates(bright, [vt, ut], order=1, mode="nearest"), 0.0)
        acc, cov = per_group.get(t.group, (np.zeros((HEIGHT, WIDTH), np.float32), np.zeros((HEIGHT, WIDTH), bool)))
        per_group[t.group] = (np.maximum(acc, val), cov | inside)
    if not per_group:
        return None
    covered = np.logical_or.reduce([c for _, c in per_group.values()])
    if covered.mean() < min_cover:
        return None
    mask = covered.copy()
    for acc, cov in per_group.values():
        mask &= (acc > 0.3) | ~cov
    # specks smaller than the smallest blob the finder accepts are noise of the reference, not layout
    lab, n = ndi.label(mask, structure=np.ones((3, 3), bool))
    if n:
        size = ndi.sum(mask, lab, np.arange(1, n + 1))
        small = np.flatnonzero(size < max(6, int(0.5 * (d_min_m / pixel_m) ** 2))) + 1
        mask[np.isin(lab, small)] = False
    grow = max(2.0, 1.5e-6 / pixel_m) if grow_px is None else grow_px
    if grow >= 0.5:
        r = int(math.ceil(grow))
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        mask = ndi.binary_dilation(mask, structure=(xx * xx + yy * yy) <= grow * grow)
    holes = ndi.binary_fill_holes(mask) & ~mask
    lab, n = ndi.label(holes)
    if n:
        size = ndi.sum(holes, lab, np.arange(1, n + 1))
        fill = np.flatnonzero(size <= 1.5 * math.pi / 4.0 * (d_max_m / pixel_m) ** 2) + 1
        mask |= np.isin(lab, fill)
    return mask


def combine_diffs(diffs: list[Diff]) -> Diff:
    """Several references of the same place (different seeds): a residual counts only if it is outside
    every reference, so dust that sits in one reference does not appear, and dust of the live frame does."""
    if len(diffs) == 1:
        return diffs[0]
    big = np.float32(1e9)
    pos = np.minimum.reduce([np.where(d.valid, d.pos, big) for d in diffs])
    neg = np.minimum.reduce([np.where(d.valid, d.neg, big) for d in diffs])
    val = np.logical_or.reduce([d.valid for d in diffs])
    pos, neg = np.where(val, pos, 0.0), np.where(val, neg, 0.0)
    b = max(diffs, key=lambda d: d.corr)
    flat = np.logical_and.reduce([d.flat | ~d.valid for d in diffs]) & val if all(d.flat is not None for d in diffs) else b.flat
    return Diff(pos.astype(np.float32), neg.astype(np.float32), val, b.shift, b.corr, b.gain, b.offset,
                max(d.sigma for d in diffs), b.blur, b.resid, flat, b.noisy, b.reg)


def diff_candidates(d: Diff, pixel_m: float, sign: str = "pos", size_m: float = 1e-6, thresh: float = 4.0,
                    min_px: int = 6):
    """Blobs of the residual: list of (u, v, n_px, peak, mean) sorted by integrated residual."""
    from .core import blobs

    r = d.pos if sign == "pos" else d.neg if sign == "neg" else np.maximum(d.pos, d.neg)
    s = max(1.0, 0.25 * size_m / pixel_m)
    rs = ndi.gaussian_filter(r, s)
    mask = rs > thresh / max(1.0, s)                       # smoothing lowers isolated noise peaks
    _, bl = blobs(mask, min_px=min_px, fill_holes=False)
    out = []
    for b in bl:
        seg = r[b.sl]
        out.append({"u": b.u, "v": b.v, "n": b.n, "peak": float(seg.max()), "sum": float(seg.sum()),
                    "w": b.w, "h": b.h, "aspect": b.aspect, "fill": b.fill})
    out.sort(key=lambda e: -e["sum"])
    return out
