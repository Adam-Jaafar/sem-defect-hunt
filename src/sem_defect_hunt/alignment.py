"""Stage 1/4 column alignment: compact quadratic-peak focus & axis-matched stigmation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy import ndimage

from .kinematics import safe_wd_guard
from .metrics import analyze_image_quality, compute_tenengrad, to_float_grayscale
from .session_utils import SessionCapabilities, extract_focus_wd, read_controls_and_readouts, safe_set


class SEMSession(Protocol):
    """Minimal protocol satisfied by `semtwin` sessions and offline test mocks."""

    def set(self, **controls: Any) -> Any: ...
    def wait(self, seconds: float) -> Any: ...
    def acquire(self) -> tuple[np.ndarray, dict[str, Any]]: ...


@dataclass(frozen=True)
class AlignmentResult:
    """Final column settings and measured quality gains after column alignment."""

    focus_m: float
    stig_x: float
    stig_y: float
    contrast: float
    brightness: float
    sharpness_score: float
    frames_used: int


def sharpness_objective(
    frame: np.ndarray,
    center_roi: bool = True,
    denoise_sigma: float = 0.5,
    axis: str = "both",
) -> float:
    """Center-ROI directional/isotropic Tenengrad sharpness robust to shot noise."""
    gray = to_float_grayscale(frame, crop_hud=True)
    if center_roi and min(gray.shape) >= 64:
        h, w = gray.shape
        gray = gray[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
    if denoise_sigma > 0.0:
        # 3x3 median suppresses SEM horizontal scan-line streaks and 1-px shot noise without blurring edges
        gray = ndimage.median_filter(gray, size=3)
        gray = ndimage.gaussian_filter(gray, sigma=denoise_sigma)
    if axis == "x":
        gx = ndimage.sobel(gray, axis=1)
        return float(np.mean(gx * gx))
    if axis == "y":
        gy = ndimage.sobel(gray, axis=0)
        return float(np.mean(gy * gy))
    tenengrad, _ = compute_tenengrad(gray)
    return tenengrad


def _quadratic_peak(grid: np.ndarray, scores: list[float], min_gain_vs_center: float = 1.04) -> tuple[float, float]:
    """Find best parameter via grid argmax + local 3-point parabola vertex."""
    best_idx = int(np.argmax(scores))
    center_idx = len(scores) // 2
    best_y = float(scores[best_idx])
    center_y = float(scores[center_idx])
    # Guard against flat/noisy sweeps drifting away from the anchor (e.g. stage WD or zero stig)
    if best_y < min_gain_vs_center * max(center_y, 1e-12):
        return float(grid[center_idx]), center_y

    best_x = float(grid[best_idx])
    if 0 < best_idx < len(grid) - 1:
        y_m, y_0, y_p = scores[best_idx - 1], scores[best_idx], scores[best_idx + 1]
        denom = y_m - 2.0 * y_0 + y_p
        if denom < -1e-12:
            step = float(grid[best_idx + 1] - grid[best_idx])
            offset = 0.5 * step * (y_m - y_p) / denom
            offset = max(-0.5 * step, min(0.5 * step, offset))
            best_x = float(grid[best_idx] + offset)
    return best_x, best_y


class ColumnCalibrator:
    """Replaces locked autoCB, autoFocus, and autoStig within tight action budgets."""

    def __init__(
        self,
        fast_res: str = "256x192",
        fast_dwell_s: float = 1e-6,
        focus_span_m: float = 0.45e-3,
        stig_span: float = 0.70,
        focus_points: int = 7,
        stig_points: int = 5,
        golden_iters: int | None = None,
    ) -> None:
        self.fast_res = fast_res
        self.fast_dwell_s = fast_dwell_s
        self.focus_span_m = focus_span_m
        self.stig_span = stig_span
        self.focus_points = focus_points if golden_iters is None else max(5, int(golden_iters))
        self.stig_points = stig_points

    def _sweep_parabola(
        self,
        session: SEMSession,
        caps: SessionCapabilities,
        param_name: str,
        lo: float,
        hi: float,
        n_points: int,
        denoise_sigma: float,
        axis: str,
    ) -> tuple[float, float, int]:
        grid = np.linspace(lo, hi, max(3, n_points))
        scores: list[float] = []
        frames = 0
        for val in grid:
            safe_set(session, caps, **{param_name: float(val)})
            frame, _ = session.acquire()
            frames += 1
            scores.append(sharpness_objective(frame, denoise_sigma=denoise_sigma, axis=axis))
        best_val, best_score = _quadratic_peak(grid, scores)
        safe_set(session, caps, **{param_name: best_val})
        return best_val, best_score, frames

    def calibrate_contrast_brightness(
        self,
        session: SEMSession,
        caps: SessionCapabilities | None = None,
        contrast: float = 50.0,
        brightness: float = 0.0,
        steps: int = 2,
    ) -> tuple[float, float, int]:
        """Nudge contrast/brightness so p1..p99 uses dynamic range without saturation."""
        caps = caps or SessionCapabilities.from_session(session)
        frames = 0
        c, b = float(contrast), float(brightness)
        for _ in range(steps):
            safe_set(session, caps, contrast=c, brightness=b)
            frame, _ = session.acquire()
            frames += 1
            rep = analyze_image_quality(frame)
            max_dn = 65535.0 if np.asarray(frame).dtype == np.uint16 else 255.0
            p1_n = rep.p1 / max_dn
            p50_n = rep.p50 / max_dn
            p99_n = rep.p99 / max_dn

            if rep.saturated_pct < 2.0 and rep.zero_pct < 2.0 and 0.25 <= p50_n <= 0.70 and (p99_n - p1_n) >= 0.40:
                break
            b = max(-50.0, min(50.0, b + (0.45 - p50_n) * 38.0))
            span = max(0.05, p99_n - p1_n)
            if rep.saturated_pct > 4.0:
                c = max(10.0, c * 0.82)
            elif span < 0.35:
                c = min(95.0, c * 1.18)
        return c, b, frames

    def align_column(
        self,
        session: SEMSession,
        init_readouts: dict[str, Any] | None = None,
        caps: SessionCapabilities | None = None,
        compact: bool = True,
    ) -> AlignmentResult:
        """Run C/B -> bracketed focus -> axis-matched stigX/stigY -> fine focus."""
        caps = caps or SessionCapabilities.from_session(session)
        controls, ro = read_controls_and_readouts(session, cached_ro=init_readouts)
        frames = 0

        # Use fast 256x192 full scan (0.08s/frame) and keep reduced=False to avoid box-border artifacts in center_roi.
        if caps.can_set("reduced"):
            safe_set(session, caps, res=self.fast_res, dwell=self.fast_dwell_s, reduced=False)
        else:
            safe_set(session, caps, res=self.fast_res, dwell=self.fast_dwell_s)

        orig_det = str(ro.get("detector", controls.get("detector", "etd")))
        low_vac = bool(ro.get("lowVac", controls.get("lowVac", False)))
        if not low_vac and caps.can_set("detector"):
            safe_set(session, caps, detector="etd")

        # Anchor focus search around stage WD (eucentric plane) rather than misaligned focus.
        stage_info = ro.get("stage", {}) if isinstance(ro.get("stage"), dict) else {}
        wd_anchor = stage_info.get("wd")
        focus_anchor = safe_wd_guard(float(wd_anchor)) if wd_anchor is not None else extract_focus_wd(controls, ro)
        contrast0 = float(controls.get("contrast", ro.get("contrast", 50.0)))
        brightness0 = float(controls.get("brightness", ro.get("brightness", 0.0)))
        sx0 = float(controls.get("stigX", ro.get("stigX", 0.0)))
        sy0 = float(controls.get("stigY", ro.get("stigY", 0.0)))

        contrast, brightness, cb_frames = self.calibrate_contrast_brightness(
            session, caps=caps, contrast=contrast0, brightness=brightness0, steps=2
        )
        frames += cb_frames

        f_lo = safe_wd_guard(focus_anchor - self.focus_span_m)
        f_hi = safe_wd_guard(focus_anchor + self.focus_span_m)
        best_focus, _, f_frames = self._sweep_parabola(
            session, caps, "focus", f_lo, f_hi, self.focus_points, denoise_sigma=0.8, axis="both"
        )
        frames += f_frames

        # Fine focus refinement (5 points over +/-80 um) + stigmation at 512x384
        safe_set(session, caps, res="512x384", dwell=1.5e-6)
        sx_span = self.stig_span if compact else 1.0
        best_sx, _, sx_frames = self._sweep_parabola(
            session,
            caps,
            "stigX",
            max(-1.0, sx0 - sx_span),
            min(1.0, sx0 + sx_span),
            self.stig_points,
            denoise_sigma=0.8,
            axis="x",
        )
        frames += sx_frames

        best_sy, _, sy_frames = self._sweep_parabola(
            session,
            caps,
            "stigY",
            max(-1.0, sy0 - sx_span),
            min(1.0, sy0 + sx_span),
            self.stig_points,
            denoise_sigma=0.8,
            axis="y",
        )
        frames += sy_frames

        f2_lo = safe_wd_guard(best_focus - 0.08e-3)
        f2_hi = safe_wd_guard(best_focus + 0.08e-3)
        best_focus, best_score, f2_frames = self._sweep_parabola(
            session, caps, "focus", f2_lo, f2_hi, min(5, self.focus_points), denoise_sigma=0.7, axis="both"
        )
        frames += f2_frames

        if caps.can_set("reduced"):
            safe_set(session, caps, reduced=False)
        if not low_vac and orig_det != "etd":
            safe_set(session, caps, detector=orig_det)

        return AlignmentResult(
            focus_m=best_focus,
            stig_x=best_sx,
            stig_y=best_sy,
            contrast=contrast,
            brightness=brightness,
            sharpness_score=best_score,
            frames_used=frames,
        )
