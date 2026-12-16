"""Frozen provider baseline: Stage 1 column alignment from commit 9c8d839.

This is a verbatim copy of `alignment.py` at 9c8d839 (the provider's
`ColumnCalibrator` and `sharpness_objective`), apart from this docstring. Benchmarks
import the baseline from here so that their reference stays fixed even if the
shared `alignment.py` changes later. Do not edit; add new controllers in new files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .kinematics import safe_wd_guard
from .metrics import analyze_image_quality, compute_hf_fft_fraction, compute_tenengrad, to_float_grayscale


class SEMSession(Protocol):
    """Minimal protocol satisfied by `semtwin` sessions and offline test mocks."""

    def set(self, **controls: Any) -> Any: ...
    def wait(self, seconds: float) -> Any: ...
    def acquire(self) -> tuple[np.ndarray, dict[str, Any]]: ...


@dataclass(frozen=True)
class AlignmentResult:
    """Final column settings and measured quality gains after Stage 1 alignment."""

    focus_m: float
    stig_x: float
    stig_y: float
    contrast: float
    brightness: float
    sharpness_score: float
    frames_used: int


def sharpness_objective(frame: np.ndarray) -> float:
    """Combined Tenengrad + mid/high-band 2D FFT score resilient to SEM shot noise."""
    gray = to_float_grayscale(frame, crop_hud=True)
    tenengrad, _ = compute_tenengrad(gray)
    hf_frac = compute_hf_fft_fraction(gray)
    return tenengrad * (1.0 + 5.0 * hf_frac)


class ColumnCalibrator:
    """Replaces locked autoCB, autoFocus, and autoStig via physics-based sweeps."""

    def __init__(
        self,
        fast_res: str = "256x192",
        fast_dwell_s: float = 1e-6,
        focus_span_m: float = 0.4e-3,
        stig_span: float = 0.8,
        golden_iters: int = 7,
    ) -> None:
        self.fast_res = fast_res
        self.fast_dwell_s = fast_dwell_s
        self.focus_span_m = focus_span_m
        self.stig_span = stig_span
        self.golden_iters = golden_iters

    def _acquire_fast(self, session: SEMSession) -> tuple[np.ndarray, dict[str, Any]]:
        frame, ro = session.acquire()
        return frame, ro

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

    def _golden_maximize(
        self,
        session: SEMSession,
        param_name: str,
        lo: float,
        hi: float,
        iters: int,
    ) -> tuple[float, float, int]:
        phi = (5.0 ** 0.5 - 1.0) / 2.0
        c_val = hi - phi * (hi - lo)
        d_val = lo + phi * (hi - lo)

        session.set(**{param_name: c_val})
        fc = sharpness_objective(self._acquire_fast(session)[0])
        session.set(**{param_name: d_val})
        fd = sharpness_objective(self._acquire_fast(session)[0])
        frames = 2

        for _ in range(iters):
            if fc < fd:
                lo = c_val
                c_val, fc = d_val, fd
                d_val = lo + phi * (hi - lo)
                session.set(**{param_name: d_val})
                fd = sharpness_objective(self._acquire_fast(session)[0])
            else:
                hi = d_val
                d_val, fd = c_val, fc
                c_val = hi - phi * (hi - lo)
                session.set(**{param_name: c_val})
                fc = sharpness_objective(self._acquire_fast(session)[0])
            frames += 1

        best_val = 0.5 * (lo + hi)
        best_score = max(fc, fd)
        session.set(**{param_name: best_val})
        return best_val, best_score, frames

    def align_column(
        self,
        session: SEMSession,
        init_readouts: dict[str, Any] | None = None,
    ) -> AlignmentResult:
        """Run fast C/B -> focus sweep -> stigX -> stigY -> fine focus on fast scan."""
        frames = 0
        session.set(res=self.fast_res, dwell=self.fast_dwell_s)
        if init_readouts is None:
            _, init_readouts = self._acquire_fast(session)
            frames += 1

        focus0 = safe_wd_guard(float(init_readouts.get("focus", 0.010)))
        contrast0 = float(init_readouts.get("contrast", 50.0))
        brightness0 = float(init_readouts.get("brightness", 0.0))
        stig_x0 = float(init_readouts.get("stigX", 0.0))
        stig_y0 = float(init_readouts.get("stigY", 0.0))

        contrast, brightness, cb_frames = self.calibrate_contrast_brightness(
            session, contrast=contrast0, brightness=brightness0
        )
        frames += cb_frames

        f_lo = safe_wd_guard(focus0 - self.focus_span_m)
        f_hi = safe_wd_guard(focus0 + self.focus_span_m)
        best_focus, _, f_frames = self._golden_maximize(session, "focus", f_lo, f_hi, self.golden_iters)
        frames += f_frames

        best_sx, _, sx_frames = self._golden_maximize(
            session,
            "stigX",
            max(-1.0, stig_x0 - self.stig_span),
            min(1.0, stig_x0 + self.stig_span),
            max(4, self.golden_iters - 2),
        )
        frames += sx_frames

        best_sy, best_score, sy_frames = self._golden_maximize(
            session,
            "stigY",
            max(-1.0, stig_y0 - self.stig_span),
            min(1.0, stig_y0 + self.stig_span),
            max(4, self.golden_iters - 2),
        )
        frames += sy_frames

        # Fine focus pass after stigmation correction
        f2_lo = safe_wd_guard(best_focus - 0.15 * self.focus_span_m)
        f2_hi = safe_wd_guard(best_focus + 0.15 * self.focus_span_m)
        best_focus, best_score, f2_frames = self._golden_maximize(session, "focus", f2_lo, f2_hi, 4)
        frames += f2_frames

        return AlignmentResult(
            focus_m=best_focus,
            stig_x=best_sx,
            stig_y=best_sy,
            contrast=contrast,
            brightness=brightness,
            sharpness_score=best_score,
            frames_used=frames,
        )
