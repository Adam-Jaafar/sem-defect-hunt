"""Metrology measurements in SI units for `measure` tasks (pitch, width, diameter)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .detector import DefectDetector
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
        det = DefectDetector(min_pitch_px=6, max_pitch_px=int(0.45 * w))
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

    # 1b. Side length of a flat unetched square (e.g., flat film region inside patterned metalens)
    if any(k in text for k in ("unetched", "flat film", "side length", "square")):
        clean = ndimage.median_filter(gray, size=3)
        scale = w / float(DEFAULT_IMAGE_WIDTH)
        sm = ndimage.gaussian_filter(clean, sigma=max(0.9, 1.8 * scale))
        win = max(7, int(13 * scale) | 1)
        lmean = ndimage.uniform_filter(sm, size=win)
        lsq = ndimage.uniform_filter(sm * sm, size=win)
        # Local variance scales linearly across the flat/pillar boundary -> 50% var threshold has zero edge bias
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
                        # Refine boundary once using actual inside-flat vs surrounding-pillar variance
                        yc, xc = int(ys.mean()), int(xs.mean())
                        r_in = max(4, int(0.25 * min(bw, bh)))
                        var_in = float(np.median(lvar[max(0, yc - r_in) : min(h, yc + r_in), max(0, xc - r_in) : min(w, xc + r_in)]))
                        ring = ndimage.binary_dilation(labels == lbl, iterations=max(6, int(14 * scale))) & (~ndimage.binary_dilation(labels == lbl, iterations=max(2, int(4 * scale))))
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
        # Segment central bright/dark object relative to substrate MAD noise floor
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
            # Prefer connected component nearest to image center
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
