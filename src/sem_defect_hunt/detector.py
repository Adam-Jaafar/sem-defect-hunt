"""Stage 3 defect detection: detector selection, 1D/2D periodic residuals, and patch novelty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .kinematics import DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH, pixel_to_stage_delta
from .metrics import to_float_grayscale


@dataclass(frozen=True)
class AnomalyCandidate:
    """Detected candidate defect location in pixel and stage-delta coordinates."""

    u: float
    v: float
    score: float
    snr: float
    method: str
    pitch_px: int | None
    delta_stage_x_m: float
    delta_stage_y_m: float
    approx_span_px: float


def select_detector_for_brief(brief: str) -> str:
    """Choose primary detector ('bse' vs 'etd') from task brief keywords."""
    text = brief.lower()
    z_contrast_keywords = ("gold", "au ", "nanocube", "metallic", "high-z", "particle under", "composition")
    if any(kw in text for kw in z_contrast_keywords):
        return "bse"
    return "etd"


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


class DefectDetector:
    """Identifies 1D/2D symmetry-breaking and local-novelty defects in SEM frames."""

    def __init__(
        self,
        min_pitch_px: int = 4,
        max_pitch_px: int = 280,
        edge_margin_px: int = 96,
        smooth_sigma: float = 18.0,
    ) -> None:
        self.min_pitch_px = min_pitch_px
        self.max_pitch_px = max_pitch_px
        self.edge_margin_px = edge_margin_px
        self.smooth_sigma = smooth_sigma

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
        dx, dy = pixel_to_stage_delta(u_ref, v_ref, mag=mag, srot_rad=srot_rad)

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
        h, w = gray.shape
        scale = w / float(DEFAULT_IMAGE_WIDTH)
        bg = ndimage.gaussian_filter(gray, sigma=max(6.0, min(h, w) / 14.0))
        resid = np.abs(gray - bg)
        smooth = ndimage.gaussian_filter(resid, sigma=max(1.5, 10.0 * scale))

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
        dx, dy = pixel_to_stage_delta(u_ref, v_ref, mag=mag, srot_rad=srot_rad)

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

    def detect(
        self,
        frame: np.ndarray,
        mag: float,
        srot_rad: float = 0.0,
        periodic_snr_threshold: float = 3.5,
    ) -> tuple[AnomalyCandidate, np.ndarray]:
        """Select 1D/2D periodic-residual anomaly if periodic structure exists; else local novelty."""
        periodic_cand, periodic_map = self.detect_periodic_anomaly(frame, mag=mag, srot_rad=srot_rad)
        if periodic_cand is not None and periodic_cand.snr >= periodic_snr_threshold:
            return periodic_cand, periodic_map
        return self.detect_local_patch_anomaly(frame, mag=mag, srot_rad=srot_rad)
