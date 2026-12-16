"""Metrology measurements in SI units for `measure` tasks (pitch, width, diameter)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .detection_void import VoidAndDefectDetector
from .kinematics import DEFAULT_IMAGE_WIDTH, pixel_size_m
from .metrics import to_float_grayscale


@dataclass(frozen=True)
class MetrologyResult:
    """Measured physical quantity in meters along with confidence metadata."""

    value_m: float
    kind: str
    pixel_span: float
    pixel_pitch_m: float


def _fwhm_widths_px(profile: np.ndarray) -> list[float]:
    """Compute sub-pixel full-width-half-maximum segments along a 1D scan profile."""
    lo = float(np.percentile(profile, 10.0))
    hi = float(np.percentile(profile, 90.0))
    if hi - lo < 5.0:
        return []
    thresh = 0.5 * (lo + hi)
    above = profile >= thresh
    edges: list[float] = []
    for i in range(len(profile) - 1):
        if above[i] != above[i + 1]:
            denom = float(profile[i + 1] - profile[i])
            frac = (thresh - float(profile[i])) / denom if abs(denom) > 1e-9 else 0.5
            edges.append(float(i) + max(0.0, min(1.0, frac)))
    widths: list[float] = []
    start_idx = 0 if not above[0] else 1
    for j in range(start_idx, len(edges) - 1, 2):
        w = edges[j + 1] - edges[j]
        if w >= 2.0:
            widths.append(w)
    return widths


def _subpixel_profile_span(profile: np.ndarray, center_idx: int, thresh: float) -> float | None:
    """Measure sub-pixel width between half-max threshold crossings outward from `center_idx`."""
    if center_idx <= 0 or center_idx >= len(profile) - 1:
        return None
    left_slice = profile[center_idx::-1]
    right_slice = profile[center_idx:]
    if not np.any(left_slice < thresh) or not np.any(right_slice < thresh):
        return None
    l_off = int(np.argmax(left_slice < thresh))
    r_off = int(np.argmax(right_slice < thresh))
    lx_i = center_idx - l_off + 1
    rx_i = center_idx + r_off - 1
    if lx_i <= 0 or rx_i + 1 >= len(profile) or rx_i <= lx_i:
        return None
    lx = (lx_i - 1) + (thresh - float(profile[lx_i - 1])) / max(1e-6, float(profile[lx_i] - profile[lx_i - 1]))
    rx = float(rx_i) + (float(profile[rx_i]) - thresh) / max(1e-6, float(profile[rx_i] - profile[rx_i + 1]))
    span = float(rx - lx)
    return span if span > 2.0 else None


def _measure_bright_square_side_px(clean: np.ndarray) -> float | None:
    """Measure side length [px] of a bright flat unetched square via sub-pixel 1D half-max edges."""
    h, w = clean.shape
    scale = w / float(DEFAULT_IMAGE_WIDTH)
    sm = ndimage.gaussian_filter(clean, sigma=max(1.2, 2.5 * scale))
    bg_ref = float(np.percentile(sm, 60.0))
    hi_ref = float(np.percentile(sm, 99.5))
    mad_bg = float(np.median(np.abs(sm - float(np.median(sm))))) * 1.4826
    if bg_ref <= 1e-6 or hi_ref < max(1.42 * bg_ref, bg_ref + 4.0 * max(mad_bg, 1.0)):
        return None

    thr = 0.5 * (bg_ref + hi_ref)
    it = max(1, int(round(2 * scale)))
    mask = ndimage.binary_fill_holes(ndimage.binary_opening(sm >= thr, iterations=it))
    labels, n_lbl = ndimage.label(mask)
    if n_lbl == 0:
        return None

    cy, cx = h / 2.0, w / 2.0
    min_area = max(400.0, 0.008 * float(h * w))
    best: tuple[float, int, int, int, int, float, float] | None = None
    for lbl in range(1, n_lbl + 1):
        ys, xs = np.where(labels == lbl)
        area = float(len(ys))
        if area < min_area:
            continue
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
        bw, bh = float(x1 - x0 + 1), float(y1 - y0 + 1)
        fill_r = area / max(1.0, bw * bh)
        asp = max(bw, bh) / max(1.0, min(bw, bh))
        if fill_r < 0.45 or asp > 1.75:
            continue
        mean_i = float(clean[ys, xs].mean())
        if (mean_i - bg_ref) / bg_ref < 0.35 or float(clean[ys, xs].std()) / max(1.0, mean_i) > 0.35:
            continue
        dist = float(np.hypot(ys.mean() - cy, xs.mean() - cx))
        rank = area * fill_r / (1.0 + dist * 0.05)
        if best is None or rank > best[0]:
            best = (rank, x0, x1, y0, y1, fill_r, area)

    if best is None:
        return None
    _, x0, x1, y0, y1, fill_r, area = best
    bw_i, bh_i = x1 - x0 + 1, y1 - y0 + 1
    if fill_r >= 0.78 and bw_i >= 20 and bh_i >= 20:
        ym0, ym1 = y0 + bh_i // 5, y1 - bh_i // 5
        xm0, xm1 = x0 + bw_i // 5, x1 - bw_i // 5
        prof_x = clean[ym0:ym1, :].mean(axis=0)
        prof_y = clean[:, xm0:xm1].mean(axis=1)
        pad = max(8, int(bw_i * 0.08))
        band = max(20, int(bw_i * 0.35))
        seg_x = np.concatenate([prof_x[max(0, x0 - pad - band) : max(1, x0 - pad)], prof_x[min(w - 1, x1 + pad) : min(w, x1 + pad + band)]])
        seg_y = np.concatenate([prof_y[max(0, y0 - pad - band) : max(1, y0 - pad)], prof_y[min(h - 1, y1 + pad) : min(h, y1 + pad + band)]])
        in_x, out_x = float(np.median(prof_x[xm0:xm1])), float(np.median(seg_x)) if seg_x.size else bg_ref
        in_y, out_y = float(np.median(prof_y[ym0:ym1])), float(np.median(seg_y)) if seg_y.size else bg_ref
        wx = _subpixel_profile_span(prof_x, (x0 + x1) // 2, 0.5 * (in_x + out_x))
        hy = _subpixel_profile_span(prof_y, (y0 + y1) // 2, 0.5 * (in_y + out_y))
        if wx is not None and hy is not None:
            return 0.5 * (wx + hy)
    return float(np.sqrt(area))


def measure_feature(
    frame: np.ndarray,
    mag: float,
    brief: str = "",
) -> MetrologyResult:
    """Measure pitch, line/gap width, or particle/pillar diameter in SI meters."""
    gray = to_float_grayscale(frame, crop_hud=True)
    h, w = gray.shape
    px_m = pixel_size_m(mag, image_width=w)
    text = brief.lower()

    # 1. Pitch / period measurement
    if any(k in text for k in ("pitch", "period", "spacing", "grating")):
        det = VoidAndDefectDetector(min_pitch_px=6, max_pitch_px=int(0.45 * w))
        px_pitch, sx = det.estimate_horizontal_pitch(gray)
        py_pitch, sy = det.estimate_vertical_pitch(gray)
        if px_pitch is not None and (py_pitch is None or sx >= sy):
            return MetrologyResult(
                value_m=float(px_pitch) * px_m,
                kind="pitch_horizontal",
                pixel_span=float(px_pitch),
                pixel_pitch_m=px_m,
            )
        if py_pitch is not None:
            return MetrologyResult(
                value_m=float(py_pitch) * px_m,
                kind="pitch_vertical",
                pixel_span=float(py_pitch),
                pixel_pitch_m=px_m,
            )

    # 1b. Side length of a flat unetched square (bright flat film OR equal-intensity smooth square)
    if any(k in text for k in ("unetched", "flat film", "side length", "square")):
        clean = ndimage.median_filter(gray, size=3)
        bright_side = _measure_bright_square_side_px(clean)
        if bright_side is not None:
            return MetrologyResult(
                value_m=bright_side * px_m,
                kind="square_side",
                pixel_span=bright_side,
                pixel_pitch_m=px_m,
            )
        scale = w / float(DEFAULT_IMAGE_WIDTH)
        sm = ndimage.gaussian_filter(clean, sigma=max(0.9, 1.8 * scale))
        win = max(7, int(13 * scale) | 1)
        lmean = ndimage.uniform_filter(sm, size=win)
        lsq = ndimage.uniform_filter(sm * sm, size=win)
        lvar = np.maximum(0.0, lsq - lmean * lmean)
        margin_x, margin_y = max(12, w // 20), max(12, h // 20)
        inner = lvar[margin_y : h - margin_y, margin_x : w - margin_x]
        p_lo, p_hi = float(np.percentile(inner, 10.0)), float(np.percentile(inner, 80.0))
        pil_med = float(np.percentile(inner, 65.0))
        thr_init = max(p_lo + 0.62 * max(1e-3, p_hi - p_lo), 0.72 * pil_med)
        raw_mask = ndimage.binary_closing(lvar <= thr_init, iterations=max(1, int(2 * scale)))
        raw_mask = ndimage.binary_fill_holes(raw_mask)
        mask = ndimage.binary_opening(raw_mask, iterations=max(1, int(2 * scale)))
        labels, n_lbl = ndimage.label(mask)
        if n_lbl > 0:
            cy, cx = h / 2.0, w / 2.0
            best_side = 0.0
            best_score = -1.0
            for allow_edge in (False, True):
                for lbl in range(1, n_lbl + 1):
                    ys, xs = np.where(labels == lbl)
                    area = float(len(ys))
                    if area < 400.0:
                        continue
                    touches_border = int(xs.min()) <= 2 or int(xs.max()) >= w - 3 or int(ys.min()) <= 2 or int(ys.max()) >= h - 3
                    if touches_border and not allow_edge:
                        continue
                    bw = float(xs.max() - xs.min() + 1)
                    bh = float(ys.max() - ys.min() + 1)
                    fill_ratio = area / max(1.0, bw * bh)
                    if fill_ratio < 0.55 and not allow_edge:
                        continue
                    dist = float(np.hypot(ys.mean() - cy, xs.mean() - cx))
                    score = area * fill_ratio / (1.0 + dist * 0.08)
                    if score > best_score:
                        best_score = score
                        yc, xc = int(ys.mean()), int(xs.mean())
                        r_in = max(4, int(0.25 * min(bw, bh)))
                        var_in = float(np.median(lvar[max(0, yc - r_in) : min(h, yc + r_in), max(0, xc - r_in) : min(w, xc + r_in)]))
                        ring = ndimage.binary_dilation(labels == lbl, iterations=max(6, int(14 * scale))) & (
                            ~ndimage.binary_dilation(labels == lbl, iterations=max(2, int(4 * scale)))
                        )
                        var_out = float(np.median(lvar[ring])) if np.any(ring) else p_hi
                        if var_out > var_in * 1.15:
                            ref_mask = ndimage.binary_fill_holes(lvar <= 0.5 * (var_in + var_out))
                            ref_lbl, n_ref = ndimage.label(ndimage.binary_opening(ref_mask, iterations=1))
                            if n_ref > 0 and ref_lbl[yc, xc] > 0:
                                rys, rxs = np.where(ref_lbl == ref_lbl[yc, xc])
                                r_area = float(len(rys))
                                r_bw = float(rxs.max() - rxs.min() + 1)
                                r_bh = float(rys.max() - rys.min() + 1)
                                best_side = 0.5 * (float(np.sqrt(r_area)) + 0.5 * (r_bw + r_bh))
                                continue
                        side_area = float(np.sqrt(area))
                        side_bbox = 0.5 * (bw + bh)
                        best_side = 0.5 * (side_area + side_bbox)
                if best_side > 0.0:
                    break
            if best_side > 0.0:
                return MetrologyResult(
                    value_m=best_side * px_m,
                    kind="square_side",
                    pixel_span=best_side,
                    pixel_pitch_m=px_m,
                )

    # 2. Diameter / particle / pillar area measurement
    if any(k in text for k in ("diameter", "pillar", "particle", "circle", "hole", "dot", "radius")):
        clean = ndimage.median_filter(gray, size=3)
        sm = ndimage.gaussian_filter(clean, sigma=1.4)
        bg = float(np.median(sm))
        diff = np.abs(sm - bg)
        mad = float(np.median(diff)) * 1.4826
        thr = max(8.0, 4.2 * mad, 0.28 * float(np.percentile(diff, 99.5)))
        mask = ndimage.binary_fill_holes(diff >= thr)
        mask = ndimage.binary_closing(mask, iterations=1)
        labels, n_lbl = ndimage.label(mask)
        if n_lbl > 0:
            cy, cx = h / 2.0, w / 2.0
            best_area = 0.0
            best_score = -1.0
            for lbl in range(1, n_lbl + 1):
                ys, xs = np.where(labels == lbl)
                area = float(len(ys))
                if area < 9.0:
                    continue
                dist = float(np.hypot(ys.mean() - cy, xs.mean() - cx))
                score = area / (1.0 + dist * 0.15)
                if score > best_score:
                    best_score = score
                    best_area = area
            if best_area > 0.0:
                diam_px = 2.0 * float(np.sqrt(best_area / np.pi))
                val_px = 0.5 * diam_px if "radius" in text else diam_px
                return MetrologyResult(
                    value_m=val_px * px_m,
                    kind="radius" if "radius" in text else "diameter",
                    pixel_span=val_px,
                    pixel_pitch_m=px_m,
                )

    # 3. Default line / trench / electrode width via central-band FWHM
    band = gray[h // 3 : (2 * h) // 3, :].mean(axis=0)
    widths = _fwhm_widths_px(band)
    if not widths:
        band_v = gray[:, w // 3 : (2 * w) // 3].mean(axis=1)
        widths = _fwhm_widths_px(band_v)
    span_px = float(np.median(widths)) if widths else float(w) * (10.0 / DEFAULT_IMAGE_WIDTH)
    return MetrologyResult(
        value_m=span_px * px_m,
        kind="fwhm_width",
        pixel_span=span_px,
        pixel_pitch_m=px_m,
    )
