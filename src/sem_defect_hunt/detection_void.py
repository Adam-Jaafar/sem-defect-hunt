"""Specialized defect detectors: dark bare-Si voids, unetched patches, pad cracks, & 1D/2D periodic anomalies."""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from .center_out_search import pixel_to_stage_delta_rotated
from .detector import AnomalyCandidate, DefectDetector, select_detector_for_brief
from .kinematics import DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH
from .line_operators import compute_line_response_map
from .metrics import to_float_grayscale


def _estimate_1d_pitch(profile: np.ndarray, min_pitch: int, max_pitch: int) -> tuple[int | None, float]:
    """Find strongest local autocorrelation peak after a trough along a 1D profile."""
    centered = profile - float(np.mean(profile))
    energy = float(np.dot(centered, centered))
    if energy <= 1e-9 or len(centered) <= min_pitch + 3:
        return None, 0.0

    ac = np.correlate(centered, centered, mode="full")[len(centered) - 1 :] / energy
    hi = min(max_pitch, len(ac) - 1)
    if hi <= min_pitch + 2:
        return None, 0.0

    best_pitch: int | None = None
    best_val = 0.0
    for lag in range(min_pitch, hi):
        val = float(ac[lag])
        if val >= 0.35 and val >= float(ac[lag - 1]) and val >= float(ac[lag + 1]):
            trough = float(np.min(ac[1:lag]))
            if val - trough >= 0.25 and val > best_val:
                best_val = val
                best_pitch = lag
    return (best_pitch, best_val) if best_pitch is not None else (None, 0.0)


def _shift_residual_1d(gray: np.ndarray, pitch: int, axis: int) -> np.ndarray:
    """Minimum of +/- pitch shifted absolute differences along the given axis."""
    resid = np.zeros_like(gray)
    if axis == 1:
        diff_r = np.abs(gray[:, pitch:] - gray[:, :-pitch])
        diff_l = np.abs(gray[:, :-pitch] - gray[:, pitch:])
        k = diff_r.shape[1]
        resid[:, pitch:] = diff_r
        resid[:, :-pitch] = np.minimum(resid[:, :-pitch], diff_l)
        n_fill = min(pitch, k)
        resid[:, :n_fill] = diff_r[:, :n_fill]
        resid[:, -n_fill:] = diff_l[:, -n_fill:]
    else:
        diff_d = np.abs(gray[pitch:, :] - gray[:-pitch, :])
        diff_u = np.abs(gray[:-pitch, :] - gray[pitch:, :])
        k = diff_d.shape[0]
        resid[pitch:, :] = diff_d
        resid[:-pitch, :] = np.minimum(resid[:-pitch, :], diff_u)
        n_fill = min(pitch, k)
        resid[:n_fill, :] = diff_d[:n_fill, :]
        resid[-n_fill:, :] = diff_u[-n_fill:, :]
    return resid


def _weighted_peak_centroid(
    valid_map: np.ndarray,
    smooth_map: np.ndarray,
    edge_margin_x: int,
    edge_margin_y: int,
) -> tuple[float, float, float, float, float]:
    """Return (cx, cy, peak, snr, approx_span_px) from the peak's connected component."""
    h, w = valid_map.shape
    ay, ax = np.unravel_index(np.argmax(valid_map), valid_map.shape)
    peak = float(valid_map[ay, ax])
    inner = smooth_map[edge_margin_y : h - edge_margin_y, edge_margin_x : w - edge_margin_x]
    median = float(np.median(inner)) if inner.size > 0 else float(np.median(smooth_map))
    snr = peak / (median + 1e-6)

    if peak <= 1e-9:
        return float(ax), float(ay), peak, snr, 0.0

    above_half = valid_map >= 0.5 * peak
    labels, _ = ndimage.label(above_half)
    peak_mask = labels == labels[ay, ax]
    weights = valid_map * peak_mask
    w_sum = float(np.sum(weights))
    if w_sum > 0.0:
        yy_idx, xx_idx = np.indices(valid_map.shape)
        cy = float(np.sum(yy_idx * weights) / w_sum)
        cx = float(np.sum(xx_idx * weights) / w_sum)
    else:
        cy, cx = float(ay), float(ax)
    span_px = float(np.sqrt(np.sum(peak_mask))) * (DEFAULT_IMAGE_WIDTH / float(w))
    return cx, cy, peak, snr, span_px


class VoidAndDefectDetector(DefectDetector):
    """Extended DefectDetector variant with etched void, smooth film, pad crack, and 2D periodic support."""

    def __init__(
        self,
        min_pitch_px: int = 4,
        max_pitch_px: int = 280,
        edge_margin_px: int = 96,
        smooth_sigma: float = 18.0,
    ) -> None:
        super().__init__(
            min_pitch_px=min_pitch_px,
            max_pitch_px=max_pitch_px,
            edge_margin_px=edge_margin_px,
            smooth_sigma=smooth_sigma,
        )

    def estimate_horizontal_pitch(self, gray: np.ndarray) -> tuple[int | None, float]:
        """Estimate dominant horizontal grating/array pitch via normalized autocorrelation."""
        w = gray.shape[1]
        margin = min(60, w // 10)
        profile = gray[:, margin : w - margin].mean(axis=0)
        return _estimate_1d_pitch(profile, self.min_pitch_px, min(self.max_pitch_px, int(0.45 * w)))

    def estimate_vertical_pitch(self, gray: np.ndarray) -> tuple[int | None, float]:
        """Estimate dominant vertical array pitch via normalized autocorrelation."""
        h = gray.shape[0]
        margin = min(45, h // 10)
        profile = gray[margin : h - margin, :].mean(axis=1)
        return _estimate_1d_pitch(profile, self.min_pitch_px, min(self.max_pitch_px, int(0.45 * h)))

    def detect_periodic_anomaly(
        self,
        frame: np.ndarray,
        mag: float,
        srot_rad: float = 0.0,
        pitch_px: int | None = None,
    ) -> tuple[AnomalyCandidate | None, np.ndarray]:
        """Detect defect breaking 1D or 2D periodic symmetry via shift residuals."""
        gray = to_float_grayscale(frame, crop_hud=True)
        if mag <= 700.0:
            gray = ndimage.gaussian_filter(gray, sigma=0.9)
        h, w = gray.shape
        scale = w / float(DEFAULT_IMAGE_WIDTH)

        if pitch_px is not None:
            px_pitch, sx = pitch_px, 1.0
            py_pitch, sy = None, 0.0
        else:
            px_pitch, sx = self.estimate_horizontal_pitch(gray)
            py_pitch, sy = self.estimate_vertical_pitch(gray)

        if px_pitch is None and py_pitch is None:
            return None, np.zeros_like(gray)

        if px_pitch is not None and py_pitch is not None:
            rx = _shift_residual_1d(gray, px_pitch, axis=1)
            ry = _shift_residual_1d(gray, py_pitch, axis=0)
            resid = np.minimum(rx, ry)
            strength = 0.5 * (sx + sy)
            used_pitch = px_pitch
            method = "periodic_2d_shift_residual"
        elif px_pitch is not None:
            resid = _shift_residual_1d(gray, px_pitch, axis=1)
            strength = sx
            used_pitch = px_pitch
            method = "periodic_shift_residual"
        else:
            assert py_pitch is not None
            resid = _shift_residual_1d(gray, py_pitch, axis=0)
            strength = sy
            used_pitch = py_pitch
            method = "periodic_shift_residual"

        sigma_scaled = max(2.0, self.smooth_sigma * scale)
        smooth = ndimage.gaussian_filter(resid, sigma=sigma_scaled)
        valid = smooth.copy()
        mx = min(max(12, int(self.edge_margin_px * scale)), w // 4)
        my = min(max(10, int(0.75 * self.edge_margin_px * scale)), h // 4)
        valid[:, :mx] = 0.0
        valid[:, w - mx :] = 0.0
        if py_pitch is not None:
            valid[:my, :] = 0.0
            valid[h - my :, :] = 0.0

        cx, cy, peak, snr, span_px = _weighted_peak_centroid(valid, smooth, mx, 0 if py_pitch is None else my)
        u_ref = cx * (DEFAULT_IMAGE_WIDTH / float(w))
        v_ref = cy * (DEFAULT_IMAGE_HEIGHT / float(h))
        dx, dy = pixel_to_stage_delta_rotated(u_ref, v_ref, mag=mag, srot_rad=srot_rad)

        cand = AnomalyCandidate(
            u=u_ref,
            v=v_ref,
            score=peak * strength,
            snr=snr,
            method=method,
            pitch_px=used_pitch,
            delta_stage_x_m=dx,
            delta_stage_y_m=dy,
            approx_span_px=span_px,
        )
        return cand, valid

    def detect_local_patch_anomaly(
        self,
        frame: np.ndarray,
        mag: float,
        srot_rad: float = 0.0,
    ) -> tuple[AnomalyCandidate, np.ndarray]:
        """Detect isolated particles/bridges on non-periodic regions via background residual."""
        gray = to_float_grayscale(frame, crop_hud=True)
        gray = ndimage.median_filter(gray, size=3)
        gray = ndimage.gaussian_filter(gray, sigma=0.9)
        h, w = gray.shape
        scale = w / float(DEFAULT_IMAGE_WIDTH)
        bg = ndimage.gaussian_filter(gray, sigma=max(10.0, min(h, w) / 9.0))
        resid = np.abs(gray - bg)
        smooth = ndimage.gaussian_filter(resid, sigma=max(1.5, 8.0 * scale))

        valid = smooth.copy()
        mx = min(40, w // 8)
        my = min(30, h // 8)
        valid[:, :mx] = 0.0
        valid[:, w - mx :] = 0.0
        valid[:my, :] = 0.0
        valid[h - my :, :] = 0.0

        cx, cy, peak, snr, span_px = _weighted_peak_centroid(valid, smooth, mx, my)
        u_ref = cx * (DEFAULT_IMAGE_WIDTH / float(w))
        v_ref = cy * (DEFAULT_IMAGE_HEIGHT / float(h))
        dx, dy = pixel_to_stage_delta_rotated(u_ref, v_ref, mag=mag, srot_rad=srot_rad)

        cand = AnomalyCandidate(
            u=u_ref,
            v=v_ref,
            score=peak,
            snr=snr,
            method="local_background_residual",
            pitch_px=None,
            delta_stage_x_m=dx,
            delta_stage_y_m=dy,
            approx_span_px=span_px,
        )
        return cand, valid

    def _build_void_candidate(
        self,
        cx: float,
        cy: float,
        w: int,
        h: int,
        area_px: float,
        score: float,
        snr: float,
        mag: float,
        srot_rad: float,
        heatmap: np.ndarray,
    ) -> tuple[AnomalyCandidate, np.ndarray]:
        u_ref = cx * (DEFAULT_IMAGE_WIDTH / float(w))
        v_ref = cy * (DEFAULT_IMAGE_HEIGHT / float(h))
        dx, dy = pixel_to_stage_delta_rotated(u_ref, v_ref, mag=mag, srot_rad=srot_rad)
        span_px = math.sqrt(max(1.0, area_px)) * (DEFAULT_IMAGE_WIDTH / float(w))
        cand = AnomalyCandidate(
            u=u_ref,
            v=v_ref,
            score=score,
            snr=snr,
            method="smooth_patch_void",
            pitch_px=None,
            delta_stage_x_m=dx,
            delta_stage_y_m=dy,
            approx_span_px=span_px,
        )
        return cand, heatmap

    def _detect_dark_void_patch(
        self,
        clean: np.ndarray,
        mag: float,
        srot_rad: float,
    ) -> tuple[AnomalyCandidate | None, np.ndarray]:
        """Detect an etched bare-substrate square (dark smooth void) inside textured pillars."""
        h, w = clean.shape
        scale = w / float(DEFAULT_IMAGE_WIDTH)
        mag_factor = max(1.0, min(2.4, math.sqrt(max(mag, 250.0) / 250.0)))
        sm_int = ndimage.gaussian_filter(clean, sigma=max(2.2, 4.0 * scale * mag_factor))

        pil_ref = float(np.percentile(sm_int, 70.0))
        if pil_ref <= 1e-6:
            return None, np.zeros_like(clean)

        bright = ndimage.binary_closing(sm_int >= (0.90 * pil_ref), iterations=max(2, int(round(6 * scale))))
        lbl_b, nb = ndimage.label(bright)
        if nb == 0:
            return None, np.zeros_like(clean)
        sizes_b = [int(np.sum(lbl_b == idx)) for idx in range(1, nb + 1)]
        main_pillars = lbl_b == (1 + int(np.argmax(sizes_b)))
        disk_filled = ndimage.binary_fill_holes(main_pillars)
        if float(np.mean(disk_filled)) < 0.15:
            return None, np.zeros_like(clean)

        dark_raw = sm_int <= (0.87 * pil_ref)
        it = max(2, int(round(2 * scale * mag_factor)))
        dark_raw = ndimage.binary_opening(dark_raw, iterations=it)
        dark_raw = ndimage.binary_closing(dark_raw, iterations=it)
        dlbl, n_d = ndimage.label(dark_raw)
        if n_d == 0:
            return None, np.zeros_like(clean)

        min_area = max(80.0, 350.0 * scale * scale * (mag_factor ** 1.5))
        edge_tol = max(10, int(round(12 * scale)))
        best: tuple[float, float, float, float, float] | None = None
        for d_idx in range(1, n_d + 1):
            ys, xs = np.where(dlbl == d_idx)
            area = float(len(ys))
            if area < min_area:
                continue
            in_disk_frac = float(np.mean(disk_filled[ys, xs]))
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            bw, bh = float(x1 - x0 + 1), float(y1 - y0 + 1)
            fill_r = area / max(1.0, bw * bh)
            asp = max(bw, bh) / max(1.0, min(bw, bh))
            n_edges = int(x0 <= edge_tol) + int(x1 >= w - 1 - edge_tol) + int(y0 <= edge_tol) + int(y1 >= h - 1 - edge_tol)
            if in_disk_frac < 0.70:
                if n_edges >= 2 or bw >= 0.78 * w or bh >= 0.78 * h or fill_r < 0.70:
                    continue
            if fill_r < 0.42 or asp > 1.85:
                continue
            drop = (pil_ref - float(clean[ys, xs].mean())) / pil_ref
            if drop < 0.10:
                continue
            cx = 0.5 * (float(xs.mean()) + 0.5 * float(x0 + x1))
            cy = 0.5 * (float(ys.mean()) + 0.5 * float(y0 + y1))
            rank = area * fill_r * drop
            if best is None or rank > best[0]:
                best = (rank, cx, cy, area, drop)

        if best is None:
            return None, np.zeros_like(clean)
        _, cx, cy, area, drop = best
        heatmap = np.maximum(0.0, pil_ref - sm_int) * disk_filled.astype(np.float64)
        return self._build_void_candidate(
            cx=cx,
            cy=cy,
            w=w,
            h=h,
            area_px=area,
            score=max(10.0, drop * 100.0),
            snr=max(4.0, drop * 40.0),
            mag=mag,
            srot_rad=srot_rad,
            heatmap=heatmap,
        )

    def _detect_bright_unetched_patch(
        self,
        clean: np.ndarray,
        mag: float,
        srot_rad: float,
    ) -> tuple[AnomalyCandidate | None, np.ndarray]:
        """Detect a bright flat unetched-film square inside a textured metalens pillar array."""
        h, w = clean.shape
        scale = w / float(DEFAULT_IMAGE_WIDTH)
        mag_factor = max(1.0, min(2.4, math.sqrt(max(mag, 250.0) / 250.0)))
        sm_int = ndimage.gaussian_filter(clean, sigma=max(2.0, 3.5 * scale * mag_factor))

        pil_ref = float(np.percentile(sm_int, 60.0))
        p995 = float(np.percentile(sm_int, 99.5))
        if pil_ref <= 1e-6:
            return None, np.zeros_like(clean)
        pil_mad = float(np.median(np.abs(sm_int - float(np.median(sm_int))))) * 1.4826
        if p995 < max(1.42 * pil_ref, pil_ref + 4.0 * max(pil_mad, 1.0)):
            return None, np.zeros_like(clean)

        thr = 0.5 * (pil_ref + p995)
        it = max(1, int(round(2 * scale * mag_factor)))
        bright_raw = ndimage.binary_opening(sm_int >= thr, iterations=it)
        bright_raw = ndimage.binary_closing(bright_raw, iterations=it)
        bright_raw = ndimage.binary_fill_holes(bright_raw)
        blbl, n_b = ndimage.label(bright_raw)
        if n_b == 0:
            return None, np.zeros_like(clean)

        min_area = max(80.0, 350.0 * scale * scale * (mag_factor ** 1.5))
        edge_tol = max(8, int(round(10 * scale)))
        best: tuple[float, float, float, float, float] | None = None
        for b_idx in range(1, n_b + 1):
            ys, xs = np.where(blbl == b_idx)
            area = float(len(ys))
            if area < min_area:
                continue
            x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
            bw, bh = float(x1 - x0 + 1), float(y1 - y0 + 1)
            fill_r = area / max(1.0, bw * bh)
            asp = max(bw, bh) / max(1.0, min(bw, bh))
            n_edges = int(x0 <= edge_tol) + int(x1 >= w - 1 - edge_tol) + int(y0 <= edge_tol) + int(y1 >= h - 1 - edge_tol)
            if n_edges >= 2 or bw >= 0.78 * w or bh >= 0.78 * h:
                continue
            if fill_r < 0.42 or asp > 1.80:
                continue
            vals = clean[ys, xs]
            mean_i = float(vals.mean())
            gain = (mean_i - pil_ref) / pil_ref
            if gain < 0.35 or float(vals.std()) / max(1.0, mean_i) > 0.35:
                continue
            cx = 0.5 * (float(xs.mean()) + 0.5 * float(x0 + x1))
            cy = 0.5 * (float(ys.mean()) + 0.5 * float(y0 + y1))
            rank = area * fill_r * gain
            if best is None or rank > best[0]:
                best = (rank, cx, cy, area, gain)

        if best is None:
            return None, np.zeros_like(clean)
        _, cx, cy, area, gain = best
        heatmap = np.maximum(0.0, sm_int - pil_ref)
        return self._build_void_candidate(
            cx=cx,
            cy=cy,
            w=w,
            h=h,
            area_px=area,
            score=max(10.0, gain * 100.0),
            snr=max(5.0, gain * 30.0),
            mag=mag,
            srot_rad=srot_rad,
            heatmap=heatmap,
        )

    def detect_smooth_patch_anomaly(
        self,
        frame: np.ndarray,
        mag: float,
        srot_rad: float = 0.0,
        brief: str = "",
    ) -> tuple[AnomalyCandidate | None, np.ndarray]:
        """Detect flat unetched/missing-pillar square patches strictly inside high-texture pillar arrays."""
        gray = to_float_grayscale(frame, crop_hud=True)
        clean = ndimage.median_filter(gray, size=3)
        h, w = gray.shape
        scale = w / float(DEFAULT_IMAGE_WIDTH)
        mag_factor = max(1.0, min(2.4, math.sqrt(max(mag, 250.0) / 250.0)))
        text_low = brief.lower()
        expect_dark_void = (
            ("both the film and" in text_low or "film and the pillars are missing" in text_low)
            and "unetched" not in text_low
            and "flat film" not in text_low
        )
        if expect_dark_void:
            return self._detect_dark_void_patch(clean, mag=mag, srot_rad=srot_rad)
        if any(k in text_low for k in ("unetched", "flat film", "no pillars")):
            bright_cand, bright_map = self._detect_bright_unetched_patch(clean, mag=mag, srot_rad=srot_rad)
            if bright_cand is not None:
                return bright_cand, bright_map

        sm = ndimage.gaussian_filter(clean, sigma=max(1.2, 2.2 * scale * mag_factor))
        win = max(7, int(round(17 * scale * mag_factor)) | 1)
        lmean = ndimage.uniform_filter(sm, size=win)
        lsq = ndimage.uniform_filter(sm * sm, size=win)
        lvar = np.maximum(0.0, lsq - lmean * lmean)

        mx = min(24, w // 12)
        my = min(20, h // 12)
        inner = lvar[my : h - my, mx : w - mx]
        high_tex = float(np.percentile(inner, 80.0)) if inner.size else float(np.percentile(lvar, 80.0))
        low_tex = float(np.percentile(inner, 10.0)) if inner.size else float(np.percentile(lvar, 10.0))
        if high_tex <= max(12.0, low_tex * 1.45):
            return None, np.zeros_like(gray)

        tex_raw = lvar >= 0.45 * high_tex
        tex_clean = ndimage.binary_opening(tex_raw, iterations=max(1, int(2 * scale)))
        tex_closed = ndimage.binary_closing(tex_clean, iterations=max(1, int(2 * scale)))
        lbl_t, n_t = ndimage.label(tex_closed)
        if n_t == 0:
            return None, np.zeros_like(gray)
        sizes = [int(np.sum(lbl_t == idx)) for idx in range(1, n_t + 1)]
        largest_lbl = 1 + int(np.argmax(sizes))
        disk_mask = ndimage.binary_fill_holes(lbl_t == largest_lbl)
        erode_px = max(8, int(22 * scale))
        disk_eroded = ndimage.binary_erosion(disk_mask, iterations=erode_px)
        if float(np.mean(tex_raw)) < 0.65:
            disk_eroded[:erode_px, :] = False
            disk_eroded[h - erode_px :, :] = False
            disk_eroded[:, :erode_px] = False
            disk_eroded[:, w - erode_px :] = False
        if int(np.sum(disk_eroded)) < 200:
            disk_eroded = disk_mask

        ys_d, xs_d = np.where(disk_mask)
        d_cx = float(np.mean(xs_d)) if xs_d.size else w / 2.0
        d_cy = float(np.mean(ys_d)) if ys_d.size else h / 2.0
        d_rad = math.sqrt(float(len(xs_d)) / math.pi) if xs_d.size else max(h, w) / 2.0
        is_overview_disk = float(np.mean(disk_mask)) < 0.72

        disk_vals_var = lvar[disk_eroded]
        pil_med_var = float(np.median(disk_vals_var)) if disk_vals_var.size else high_tex
        flat_score = np.maximum(0.0, pil_med_var - lvar) * disk_eroded.astype(np.float64)
        flat_score[:my, :] = 0.0
        flat_score[h - my :, :] = 0.0
        flat_score[:, :mx] = 0.0
        flat_score[:, w - mx :] = 0.0

        hole_mask = disk_eroded & (lvar <= 0.74 * pil_med_var) & (flat_score > 0.0)
        hole_mask = ndimage.binary_closing(hole_mask, iterations=max(2, int(round(3 * scale * mag_factor))))
        hole_mask = ndimage.binary_fill_holes(hole_mask)
        hole_mask = ndimage.binary_opening(hole_mask, iterations=max(2, int(round(2 * scale * mag_factor))))
        h_lbls, n_h = ndimage.label(hole_mask)
        best_hole: tuple[float, float, float, float, float] | None = None
        min_hole_area = max(60.0, 220.0 * scale * scale * (mag_factor ** 1.4))
        disk_vals = flat_score[disk_eroded]
        bg_med = float(np.median(disk_vals)) if disk_vals.size else 1.0
        for h_idx in range(1, n_h + 1):
            ys_h, xs_h = np.where(h_lbls == h_idx)
            area_h = float(len(ys_h))
            if area_h < min_hole_area:
                continue
            bw_h = float(xs_h.max() - xs_h.min() + 1)
            bh_h = float(ys_h.max() - ys_h.min() + 1)
            fill_ratio = area_h / max(1.0, bw_h * bh_h)
            aspect = max(bw_h, bh_h) / max(1.0, min(bw_h, bh_h))
            if fill_ratio < 0.42 or aspect > 1.85:
                continue
            cx_h = 0.5 * (float(np.mean(xs_h)) + 0.5 * float(xs_h.min() + xs_h.max()))
            cy_h = 0.5 * (float(np.mean(ys_h)) + 0.5 * float(ys_h.min() + ys_h.max()))
            if is_overview_disk and math.hypot(cx_h - d_cx, cy_h - d_cy) > 0.86 * d_rad:
                continue
            mean_flat = float(np.mean(flat_score[ys_h, xs_h]))
            score_h = area_h * fill_ratio * mean_flat
            if best_hole is None or score_h > best_hole[0]:
                best_hole = (score_h, cx_h, cy_h, mean_flat, area_h)

        smooth = ndimage.gaussian_filter(flat_score, sigma=max(2.0, 6.0 * scale))
        if best_hole is not None:
            _, cx, cy, peak, area_px = best_hole
            snr = peak / (bg_med + 1e-6)
        else:
            ay, ax = np.unravel_index(np.argmax(smooth), smooth.shape)
            peak = float(smooth[ay, ax])
            if peak <= 1e-6:
                return None, smooth
            snr = peak / (bg_med + 1e-6)
            above_half = smooth >= 0.5 * peak
            lbls, _ = ndimage.label(above_half)
            pmask = lbls == lbls[ay, ax]
            wts = smooth * pmask
            wsum = float(np.sum(wts))
            if wsum > 0.0:
                yy_i, xx_i = np.indices(smooth.shape)
                cy = float(np.sum(yy_i * wts) / wsum)
                cx = float(np.sum(xx_i * wts) / wsum)
            else:
                cx, cy = float(ax), float(ay)
            area_px = float(np.sum(pmask))

        return self._build_void_candidate(
            cx=cx,
            cy=cy,
            w=w,
            h=h,
            area_px=area_px,
            score=peak,
            snr=snr,
            mag=mag,
            srot_rad=srot_rad,
            heatmap=smooth,
        )

    def detect_pad_crack_anomaly(
        self,
        frame: np.ndarray,
        mag: float,
        srot_rad: float = 0.0,
    ) -> tuple[AnomalyCandidate | None, np.ndarray]:
        """Detect narrow dark cracks inside bright gold contact-pad interiors, ignoring pad edges."""
        gray = to_float_grayscale(frame, crop_hud=True)
        clean = ndimage.median_filter(gray, size=3)
        sm = ndimage.gaussian_filter(clean, sigma=1.0)
        h, w = gray.shape
        scale = w / float(DEFAULT_IMAGE_WIDTH)

        lo, hi = float(np.percentile(sm, 15.0)), float(np.percentile(sm, 85.0))
        if hi - lo < 8.0:
            return None, np.zeros_like(gray)
        pad_mask = ndimage.binary_fill_holes(sm >= 0.5 * (lo + hi))
        pad_mask = ndimage.binary_opening(pad_mask, iterations=max(2, int(4 * scale)))
        erode_iters = max(12, int(28 * scale))
        pad_int = ndimage.binary_erosion(pad_mask, iterations=erode_iters)
        if int(np.sum(pad_int)) < 400:
            return None, np.zeros_like(gray)

        # Dark valley combined with steerable AnalyticLineBank response inside deep pad interior.
        local_pad_bg = ndimage.gaussian_filter(sm, sigma=max(5.0, 12.0 * scale))
        dark_valley = np.maximum(0.0, local_pad_bg - clean)
        line_map = compute_line_response_map(clean)
        dark_crack = dark_valley * (0.35 + line_map) * pad_int.astype(np.float64)
        smooth = ndimage.gaussian_filter(dark_crack, sigma=max(1.2, 4.0 * scale))

        mx = min(24, w // 12)
        my = min(20, h // 12)
        smooth[:my, :] = 0.0
        smooth[h - my :, :] = 0.0
        smooth[:, :mx] = 0.0
        smooth[:, w - mx :] = 0.0
        int_vals = smooth[pad_int]
        int_med = float(np.median(int_vals)) if int_vals.size else 1.0
        ay, ax = np.unravel_index(np.argmax(smooth), smooth.shape)
        peak = float(smooth[ay, ax])
        if peak <= 1e-6:
            return None, smooth
        snr = peak / (int_med + 1e-6)
        above_half = smooth >= 0.5 * peak
        lbls, _ = ndimage.label(above_half)
        pmask = lbls == lbls[ay, ax]
        wts = smooth * pmask
        wsum = float(np.sum(wts))
        if wsum > 0.0:
            yy_i, xx_i = np.indices(smooth.shape)
            cy = float(np.sum(yy_i * wts) / wsum)
            cx = float(np.sum(xx_i * wts) / wsum)
        else:
            cx, cy = float(ax), float(ay)
        span_px = float(np.sqrt(np.sum(pmask))) * (DEFAULT_IMAGE_WIDTH / float(w))
        u_ref = cx * (DEFAULT_IMAGE_WIDTH / float(w))
        v_ref = cy * (DEFAULT_IMAGE_HEIGHT / float(h))
        dx, dy = pixel_to_stage_delta_rotated(u_ref, v_ref, mag=mag, srot_rad=srot_rad)
        cand = AnomalyCandidate(
            u=u_ref,
            v=v_ref,
            score=peak,
            snr=snr,
            method="pad_interior_crack",
            pitch_px=None,
            delta_stage_x_m=dx,
            delta_stage_y_m=dy,
            approx_span_px=span_px,
        )
        return cand, smooth

    def detect(
        self,
        frame: np.ndarray,
        mag: float,
        srot_rad: float = 0.0,
        periodic_snr_threshold: float = 3.5,
        brief: str = "",
    ) -> tuple[AnomalyCandidate, np.ndarray]:
        """Select task-aware smooth-void, pad-crack, 1D/2D periodic, or local novelty detector."""
        text = brief.lower()
        if "crack" in text and "pad" in text:
            pad_cand, pad_map = self.detect_pad_crack_anomaly(frame, mag=mag, srot_rad=srot_rad)
            if pad_cand is not None and pad_cand.snr >= 2.2:
                return pad_cand, pad_map
        if any(k in text for k in ("unetched", "flat film", "pillars are missing", "no pillars")):
            void_cand, void_map = self.detect_smooth_patch_anomaly(frame, mag=mag, srot_rad=srot_rad, brief=brief)
            if void_cand is not None and void_cand.snr >= 2.0 and void_cand.approx_span_px >= 12.0:
                return void_cand, void_map
        periodic_cand, periodic_map = self.detect_periodic_anomaly(frame, mag=mag, srot_rad=srot_rad)
        if periodic_cand is not None and periodic_cand.snr >= periodic_snr_threshold:
            return periodic_cand, periodic_map
        return self.detect_local_patch_anomaly(frame, mag=mag, srot_rad=srot_rad)


VoidDetector = VoidAndDefectDetector
__all__ = ["AnomalyCandidate", "VoidAndDefectDetector", "VoidDetector", "select_detector_for_brief"]
