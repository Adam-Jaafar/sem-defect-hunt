"""Stage 3 defect detection: detector selection, periodic residuals, and patch novelty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .kinematics import DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_WIDTH, hfw_from_mag, pixel_to_stage_delta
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


class DefectDetector:
    """Identifies symmetry-breaking and local-novelty defects in SEM frames."""

    def __init__(
        self,
        min_pitch_px: int = 40,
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
        centered = profile - float(np.mean(profile))
        energy = float(np.dot(centered, centered))
        if energy <= 1e-9 or len(centered) <= self.min_pitch_px + 10:
            return None, 0.0

        ac = np.correlate(centered, centered, mode="full")[len(centered) - 1 :] / energy
        hi = min(self.max_pitch_px, len(ac) - 1)
        if hi <= self.min_pitch_px + 2:
            return None, 0.0

        # Require an actual local peak after an autocorrelation trough so a single
        # isolated wide feature (monotonically decaying from lag=0) is not mistaken
        # for a periodic grating.
        search_slice = ac[1 : hi + 1]
        best_pitch: int | None = None
        best_val = 0.0
        for lag in range(self.min_pitch_px, hi):
            val = float(ac[lag])
            if val >= 0.35 and val >= float(ac[lag - 1]) and val >= float(ac[lag + 1]):
                trough = float(np.min(ac[1:lag]))
                if val - trough >= 0.25 and val > best_val:
                    best_val = val
                    best_pitch = lag
        return (best_pitch, best_val) if best_pitch is not None else (None, 0.0)

    def detect_periodic_anomaly(
        self,
        frame: np.ndarray,
        mag: float,
        srot_rad: float = 0.0,
        pitch_px: int | None = None,
    ) -> tuple[AnomalyCandidate | None, np.ndarray]:
        """Detect defect breaking 1D periodic symmetry via min-neighbor shift residual."""
        gray = to_float_grayscale(frame, crop_hud=True)
        h, w = gray.shape
        if pitch_px is None:
            pitch_px, strength = self.estimate_horizontal_pitch(gray)
            if pitch_px is None:
                return None, np.zeros_like(gray)
        else:
            strength = 1.0

        diff_r = np.abs(gray[:, pitch_px:] - gray[:, :-pitch_px])
        diff_l = np.abs(gray[:, :-pitch_px] - gray[:, pitch_px:])
        resid = np.zeros_like(gray)
        resid[:, pitch_px:] = diff_r
        resid[:, :-pitch_px] = np.minimum(resid[:, :-pitch_px], diff_l)
        resid[:, :pitch_px] = diff_r[:, :pitch_px]
        resid[:, -pitch_px:] = diff_l[:, -pitch_px:]

        smooth = ndimage.gaussian_filter(resid, sigma=self.smooth_sigma)
        valid = smooth.copy()
        margin = min(self.edge_margin_px, w // 4)
        valid[:, :margin] = 0.0
        valid[:, w - margin :] = 0.0

        ay, ax = np.unravel_index(np.argmax(valid), valid.shape)
        peak = float(valid[ay, ax])
        median = float(np.median(smooth[:, margin : w - margin]))
        snr = peak / (median + 1e-6)

        # Map detected coordinate back to the 1024x768 coordinate convention.
        u_ref = float(ax) * (DEFAULT_IMAGE_WIDTH / float(w))
        v_ref = float(ay) * (DEFAULT_IMAGE_HEIGHT / float(h))
        dx, dy = pixel_to_stage_delta(u_ref, v_ref, mag=mag, srot_rad=srot_rad)

        above_half = valid >= 0.5 * peak
        span_px = float(np.sqrt(np.sum(above_half))) * (DEFAULT_IMAGE_WIDTH / float(w))
        cand = AnomalyCandidate(
            u=u_ref,
            v=v_ref,
            score=peak * strength,
            snr=snr,
            method="periodic_shift_residual",
            pitch_px=pitch_px,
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
        bg = ndimage.gaussian_filter(gray, sigma=max(12.0, min(h, w) / 16.0))
        resid = np.abs(gray - bg)
        smooth = ndimage.gaussian_filter(resid, sigma=max(4.0, self.smooth_sigma * (w / 1024.0)))

        valid = smooth.copy()
        margin = min(40, w // 8)
        valid[:, :margin] = 0.0
        valid[:, w - margin :] = 0.0
        valid[:margin, :] = 0.0
        valid[h - margin :, :] = 0.0

        ay, ax = np.unravel_index(np.argmax(valid), valid.shape)
        peak = float(valid[ay, ax])
        median = float(np.median(valid[margin : h - margin, margin : w - margin]))
        snr = peak / (median + 1e-6)

        # Use the residual-weighted centroid of the peak's connected component so hollow
        # or edge-bright defects (e.g. gold rings / ETD rim bloom) center accurately.
        above_half = valid >= 0.5 * peak
        labels, _ = ndimage.label(above_half)
        peak_mask = labels == labels[ay, ax]
        weights = valid * peak_mask
        w_sum = float(np.sum(weights))
        if w_sum > 0.0:
            yy_idx, xx_idx = np.indices(valid.shape)
            cy = float(np.sum(yy_idx * weights) / w_sum)
            cx = float(np.sum(xx_idx * weights) / w_sum)
        else:
            cy, cx = float(ay), float(ax)

        u_ref = cx * (DEFAULT_IMAGE_WIDTH / float(w))
        v_ref = cy * (DEFAULT_IMAGE_HEIGHT / float(h))
        dx, dy = pixel_to_stage_delta(u_ref, v_ref, mag=mag, srot_rad=srot_rad)
        span_px = float(np.sqrt(np.sum(peak_mask))) * (DEFAULT_IMAGE_WIDTH / float(w))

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
        periodic_snr_threshold: float = 4.0,
    ) -> tuple[AnomalyCandidate, np.ndarray]:
        """Select periodic-residual anomaly if periodic structure exists; else local novelty."""
        periodic_cand, periodic_map = self.detect_periodic_anomaly(frame, mag=mag, srot_rad=srot_rad)
        if periodic_cand is not None and periodic_cand.snr >= periodic_snr_threshold:
            return periodic_cand, periodic_map
        return self.detect_local_patch_anomaly(frame, mag=mag, srot_rad=srot_rad)
