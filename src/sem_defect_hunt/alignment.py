"""Stage 1/4 column alignment: contrast/brightness, denoised center-ROI focus & stigmation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy import ndimage

from .kinematics import safe_wd_guard
from .metrics import analyze_image_quality, compute_hf_fft_fraction, compute_tenengrad, to_float_grayscale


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
        gray = ndimage.gaussian_filter(gray, sigma=denoise_sigma)
    if axis == "x":
        gx = ndimage.sobel(gray, axis=1)
        return float(np.mean(gx * gx))
    if axis == "y":
        gy = ndimage.sobel(gray, axis=0)
        return float(np.mean(gy * gy))
    tenengrad, _ = compute_tenengrad(gray)
    return tenengrad


class ColumnCalibrator:
    """Replaces locked autoCB, autoFocus, and autoStig via physics-based sweeps."""

    def __init__(
        self,
        fast_res: str = "256x192",
        fast_dwell_s: float = 1e-6,
        focus_span_m: float = 0.45e-3,
        stig_span: float = 1.0,
        golden_iters: int = 5,
    ) -> None:
        self.fast_res = fast_res
        self.fast_dwell_s = fast_dwell_s
        self.focus_span_m = focus_span_m
        self.stig_span = stig_span
        self.golden_iters = golden_iters

    def _acquire_fast(self, session: SEMSession) -> tuple[np.ndarray, dict[str, Any]]:
        return session.acquire()

    def calibrate_contrast_brightness(
        self,
        session: SEMSession,
        contrast: float = 50.0,
        brightness: float = 0.0,
        steps: int = 3,
    ) -> tuple[float, float, int]:
        """Nudge contrast/brightness so p1..p99 uses dynamic range without saturation."""
        frames = 0
        c, b = float(contrast), float(brightness)
        for _ in range(steps):
            session.set(contrast=c, brightness=b)
            frame, _ = self._acquire_fast(session)
            frames += 1
            rep = analyze_image_quality(frame)
            max_dn = 65535.0 if np.asarray(frame).dtype == np.uint16 else 255.0
            p1_n = rep.p1 / max_dn
            p50_n = rep.p50 / max_dn
            p99_n = rep.p99 / max_dn

            if rep.saturated_pct < 2.0 and rep.zero_pct < 2.0 and 0.25 <= p50_n <= 0.70 and (p99_n - p1_n) >= 0.40:
                break
            b = max(-50.0, min(50.0, b + (0.45 - p50_n) * 40.0))
            span = max(0.05, p99_n - p1_n)
            if rep.saturated_pct > 4.0:
                c = max(10.0, c * 0.82)
            elif span < 0.35:
                c = min(95.0, c * 1.20)
        return c, b, frames

    def _bracket_and_golden(
        self,
        session: SEMSession,
        param_name: str,
        lo: float,
        hi: float,
        n_bracket: int,
        golden_iters: int,
        denoise_sigma: float = 0.5,
        axis: str = "both",
    ) -> tuple[float, float, int]:
        """Coarse grid bracket to avoid flat tails, followed by Golden-Section refinement."""
        grid = np.linspace(lo, hi, max(3, n_bracket))
        scores = []
        frames = 0
        for val in grid:
            session.set(**{param_name: float(val)})
            frame, _ = self._acquire_fast(session)
            frames += 1
            scores.append(sharpness_objective(frame, denoise_sigma=denoise_sigma, axis=axis))

        best_idx = int(np.argmax(scores))
        b_lo = float(grid[max(0, best_idx - 1)])
        b_hi = float(grid[min(len(grid) - 1, best_idx + 1)])
        if b_hi <= b_lo:
            best_val = float(grid[best_idx])
            session.set(**{param_name: best_val})
            return best_val, float(scores[best_idx]), frames

        phi = (5.0 ** 0.5 - 1.0) / 2.0
        c_val = b_hi - phi * (b_hi - b_lo)
        d_val = b_lo + phi * (b_hi - b_lo)
        session.set(**{param_name: c_val})
        fc = sharpness_objective(self._acquire_fast(session)[0], denoise_sigma=denoise_sigma, axis=axis)
        session.set(**{param_name: d_val})
        fd = sharpness_objective(self._acquire_fast(session)[0], denoise_sigma=denoise_sigma, axis=axis)
        frames += 2

        for _ in range(golden_iters):
            if fc < fd:
                b_lo = c_val
                c_val, fc = d_val, fd
                d_val = b_lo + phi * (b_hi - b_lo)
                session.set(**{param_name: d_val})
                fd = sharpness_objective(self._acquire_fast(session)[0], denoise_sigma=denoise_sigma, axis=axis)
            else:
                b_hi = d_val
                d_val, fd = c_val, fc
                c_val = b_hi - phi * (b_hi - b_lo)
                session.set(**{param_name: c_val})
                fc = sharpness_objective(self._acquire_fast(session)[0], denoise_sigma=denoise_sigma, axis=axis)
            frames += 1

        best_val = 0.5 * (b_lo + b_hi)
        best_score = max(fc, fd, float(scores[best_idx]))
        session.set(**{param_name: best_val})
        return best_val, best_score, frames

    def align_column(
        self,
        session: SEMSession,
        init_readouts: dict[str, Any] | None = None,
    ) -> AlignmentResult:
        """Run C/B -> bracketed focus -> stigX -> stigY -> fine focus (using low-noise ETD)."""
        frames = 0
        if init_readouts is None:
            session.set(res=self.fast_res, dwell=self.fast_dwell_s)
            _, init_readouts = self._acquire_fast(session)
            frames += 1

        orig_det = str(init_readouts.get("detector", "etd"))
        session.set(res=self.fast_res, dwell=self.fast_dwell_s, detector="etd")

        focus0 = safe_wd_guard(float(init_readouts.get("focus", 0.010)))
        contrast0 = float(init_readouts.get("contrast", 50.0))
        brightness0 = float(init_readouts.get("brightness", 0.0))

        contrast, brightness, cb_frames = self.calibrate_contrast_brightness(
            session, contrast=contrast0, brightness=brightness0
        )
        frames += cb_frames

        f_lo = safe_wd_guard(focus0 - self.focus_span_m)
        f_hi = safe_wd_guard(focus0 + self.focus_span_m)
        best_focus, _, f_frames = self._bracket_and_golden(
            session, "focus", f_lo, f_hi, n_bracket=7, golden_iters=self.golden_iters, denoise_sigma=0.55, axis="both"
        )
        frames += f_frames

        # Axis-matched Sobel energy (Gx^2 for stigX, Gy^2 for stigY) at 512x384 isolates each stigmator axis.
        session.set(res="512x384", dwell=2.0e-6)
        best_sx, _, sx_frames = self._bracket_and_golden(
            session, "stigX", -self.stig_span, self.stig_span, n_bracket=7, golden_iters=4, denoise_sigma=0.4, axis="x"
        )
        frames += sx_frames

        best_sy, _, sy_frames = self._bracket_and_golden(
            session, "stigY", -self.stig_span, self.stig_span, n_bracket=7, golden_iters=4, denoise_sigma=0.4, axis="y"
        )
        frames += sy_frames

        # Fine focus pass at 512x384 after astigmatism correction
        f2_lo = safe_wd_guard(best_focus - 0.12 * self.focus_span_m)
        f2_hi = safe_wd_guard(best_focus + 0.12 * self.focus_span_m)
        best_focus, best_score, f2_frames = self._bracket_and_golden(
            session, "focus", f2_lo, f2_hi, n_bracket=3, golden_iters=4, denoise_sigma=0.4, axis="both"
        )
        frames += f2_frames

        if orig_det != "etd":
            session.set(detector=orig_det)

        return AlignmentResult(
            focus_m=best_focus,
            stig_x=best_sx,
            stig_y=best_sy,
            contrast=contrast,
            brightness=brightness,
            sharpness_score=best_score,
            frames_used=frames,
        )
