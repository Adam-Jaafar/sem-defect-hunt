"""Stage 1 column alignment: contrast/brightness, autofocus, and stigmation.

`ColumnCalibrator` is the provider baseline and is kept unchanged as the reference.
`DirectionalSplitCalibrator` is the team's v2 controller with the same interface.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol

import numpy as np
from scipy import ndimage

from .image_control import Frame, Observation, Result, Settings, _expose, _peak, quality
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


# ---------------------------------------------------------------------------
# v2: directional line-focus split (team controller, offline-validated only)
# ---------------------------------------------------------------------------

_FOCUS_MIN_M = 0.00305
_FOCUS_MAX_M = 0.040
_SESSION_KEYS = {
    "focus_m": "focus",
    "brightness": "brightness",
    "contrast": "contrast",
    "stig_x": "stigX",
    "stig_y": "stigY",
}


def directional_energy(image: np.ndarray) -> np.ndarray:
    """Mean squared gradient along 0, 45, 90 and 135 degrees after sigma = 1 smoothing.

    Intensities are scaled to 0..1 by the integer dtype range, as in `image_control.quality`.
    Angle 0 is the gradient along image columns (x); 90 is along rows (y).
    """
    a = np.asarray(image)
    if a.dtype.kind != "u" or a.dtype.itemsize not in (1, 2):
        raise ValueError("Expected uint8 or uint16 intensity values, without auto-stretch.")
    scale = np.iinfo(a.dtype).max
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    smooth = ndimage.gaussian_filter(a.astype(float) / scale, 1.0)
    dx = ndimage.sobel(smooth, 1) / 8
    dy = ndimage.sobel(smooth, 0) / 8
    xx, yy, xy = (dx * dx).mean(), (dy * dy).mean(), (dx * dy).mean()
    return np.array([xx, 0.5 * (xx + yy) + xy, yy, 0.5 * (xx + yy) - xy])


def select_alignment_roi(image: np.ndarray, size: int = 64, stride: int = 16) -> tuple[int, int] | None:
    """Return the (row, col) corner of the window whose weakest directional energy is largest.

    Same criterion as the provider's 05_align_column.py example (weaker of the
    directional gradient energies), extended to the two diagonals. Selection runs on
    the first frame, before exposure correction; filtering clipped windows at that
    point was tested and increased failures, so it is not done.
    """
    h, w = np.asarray(image).shape[:2]
    if h < size or w < size:
        return None
    best, box = -1.0, None
    for y in range(0, h - size + 1, stride):
        for x in range(0, w - size + 1, stride):
            e = float(directional_energy(image[y:y + size, x:x + size]).min())
            if e > best:
                best, box = e, (y, x)
    return box


def _reciprocal_vertex(xs: list[float], ys: list[float] | np.ndarray, clip: float) -> float | None:
    """Least-squares parabola through -1/y; returns the vertex clipped to the span +- clip."""
    x = np.asarray(xs, float)
    y = np.asarray(ys, float)
    if len(x) < 3 or y.min() <= 0:
        return None
    center = x.mean()
    span = float(np.ptp(x)) or 1.0
    t = (x - center) / span
    c2, c1, _ = np.polyfit(t, -1.0 / y, 2)
    if c2 >= 0:
        return None
    vertex = center + span * (-c1 / (2 * c2))
    return float(np.clip(vertex, x.min() - clip, x.max() + clip))


def align_directional(
    capture: Callable[[Settings], Frame],
    initial: Settings,
    *,
    max_frames: int = 12,
    coarse_step_m: float = 150e-6,
    refine_step_m: float = 50e-6,
    stig_gain_prior_m: float = 400e-6,
    roi_size: int = 64,
    roi_trigger: float = 0.12,
    score_clip: float = 0.10,
) -> Result:
    """Focus and both stigmators from one shared focus sweep (v2 controller).

    With astigmatism, edges whose gradient points along angle phi are sharpest at
    f*(phi) = f0 - k (sx cos 2phi + sy sin 2phi). The mean of the four directional
    peaks is the focus of least confusion; the 0/90 and 45/135 splits are
    proportional to the stigX and stigY residuals. The split-per-unit gain depends
    on the specimen, so the first correction uses `stig_gain_prior_m` and the second
    uses a secant gain measured from the two splits.

    `capture` has the same contract as in `image_control.optimize_sem`: apply the
    requested settings, return one fresh frame with confirmed readbacks and a
    strictly increasing index. The last returned frame is always at the reported
    final settings.
    """
    if not isinstance(max_frames, int) or max_frames < 8:
        raise ValueError("Need at least 8 frames.")
    if not (0 < refine_step_m < coarse_step_m <= 0.001 and stig_gain_prior_m > 0
            and 0 < score_clip < 0.5 and roi_size >= 32):
        raise ValueError("Check step sizes, stigmator gain, clip limit and ROI size.")

    trace: list[Observation] = []
    frames: list[Frame] = []
    energy: dict[int, np.ndarray] = {}
    roi: tuple[int, int] | None = None

    def crop(image: np.ndarray) -> np.ndarray:
        if roi is None:
            return image
        y, x = roi
        return image[y:y + roi_size, x:x + roi_size]

    def take(s: Settings, phase: str) -> Observation:
        if len(trace) >= max_frames:
            raise RuntimeError("Frame budget exhausted")
        frame = capture(s)
        if frames and (frame.index <= frames[-1].index
                       or frame.image.shape != frames[-1].image.shape
                       or frame.image.dtype != frames[-1].image.dtype):
            raise ValueError("Stale frame or changed image geometry/format")
        for key, value in vars(s).items():
            tol = 1e-8 if key == "focus_m" else 1e-4
            if abs(getattr(frame.actual, key) - value) > tol:
                raise ValueError(f"Unconfirmed setting: {key}")
        img = crop(frame.image)
        obs = Observation(phase, frame.index, frame.actual, quality(img))
        energy[frame.index] = directional_energy(img)
        trace.append(obs)
        frames.append(frame)
        return obs

    def remaining() -> int:
        return max_frames - len(trace)

    def same(a: Settings, b: Settings) -> bool:
        return all(abs(getattr(a, k) - getattr(b, k)) <= (1e-8 if k == "focus_m" else 1e-4)
                   for k in vars(a))

    def settle(s: Settings, phase: str) -> None:
        """Make sure the last frame was taken at `s`."""
        if not same(trace[-1].actual, s) and remaining() >= 1:
            take(s, phase)

    def done(status: str, stig: str) -> Result:
        return Result(status, stig, frames[-1], tuple(trace))

    def clip_focus(f: float) -> float:
        return float(np.clip(f, _FOCUS_MIN_M, _FOCUS_MAX_M))

    # 1) First frame. Pick a two-direction ROI when the full field lacks directions.
    base = take(initial, "initial")
    if base.quality.direction_ratio < roi_trigger:
        roi = select_alignment_roi(frames[-1].image, roi_size)
        if roi is not None:
            img = crop(frames[-1].image)
            base = Observation("initial", base.index, base.actual, quality(img))
            trace[-1] = base
            energy[base.index] = directional_energy(img)

    # 2) Exposure, identical to optimize_sem. Gain stays fixed afterwards.
    for _ in range(2):
        q = base.quality
        if q.p99 == q.p01 and q.tenengrad < 1e-12:
            return done("hold_no_signal", "skipped")
        if q.usable_exposure and 0.28 <= q.median <= 0.68 and q.p99 - q.p01 >= 0.20:
            break
        candidate = _expose(base.actual, q)
        if candidate == base.actual:
            break
        base = take(candidate, "exposure")
    if not base.quality.usable_exposure:
        return done("hold_exposure", "skipped")
    if base.quality.texture_ratio < 1.1:
        return done("hold_low_texture", "skipped")

    balanced = base.quality.direction_ratio >= 0.075

    def score(o: Observation) -> float:
        # Sharper edges brighten and may clip slightly. Only reject heavy clipping,
        # otherwise the sharpest frames of a sweep are discarded.
        q = o.quality
        if (max(q.low_clip, q.high_clip) > score_clip or q.p99 - q.p01 < 0.12
                or q.texture_ratio < 1.1):
            return 0.0
        return q.balanced_energy if balanced else q.tenengrad

    # 3) Coarse bracket: three points, walk outward while the peak is on an edge.
    start = base.actual
    sweep: dict[float, Observation] = {start.focus_m: base}

    def sample(f: float, phase: str) -> None:
        f = clip_focus(f)
        if f not in sweep:
            sweep[f] = take(replace(start, focus_m=f), phase)

    for f in (start.focus_m - coarse_step_m, start.focus_m + coarse_step_m):
        sample(f, "coarse")
    for _ in range(3):
        xs = sorted(sweep)
        k = int(np.argmax([score(sweep[x]) for x in xs]))
        if 0 < k < len(xs) - 1 or remaining() < 6:
            break
        f = xs[k] + (coarse_step_m if k else -coarse_step_m)
        if not _FOCUS_MIN_M <= f <= _FOCUS_MAX_M:
            break
        sample(f, "extend")
    xs = sorted(sweep)
    ys = [score(sweep[x]) for x in xs]
    if len(xs) < 3 or max(ys) <= 1.06 * min(ys):
        settle(start, "restore")
        return done("hold_flat_curve", "skipped")
    k = int(np.argmax(ys))
    fc = _peak(xs, ys) if 0 < k < len(xs) - 1 else None
    fc = xs[k] if fc is None else fc

    # 4) Directional peaks from the three sweep points nearest the combined peak.
    near = sorted(sorted(sweep, key=lambda x: abs(x - fc))[:3])
    e = np.array([energy[sweep[x].index] for x in near])
    peaks = [_reciprocal_vertex(near, e[:, d], coarse_step_m) for d in range(4)]
    proposal: dict[str, float] = {"focus_m": clip_focus(fc)}
    split1: tuple[float, float] | None = None
    stig = "insufficient_directions"
    if all(p is not None for p in peaks) and e.min() > 0.02 * e.max():
        p = np.array(peaks, float)
        split1 = (float(p[2] - p[0]), float(p[3] - p[1]))
        proposal = {
            "focus_m": clip_focus(float(p.mean())),
            "stig_x": float(np.clip(start.stig_x - split1[0] / stig_gain_prior_m, -1, 1)),
            "stig_y": float(np.clip(start.stig_y - split1[1] / stig_gain_prior_m, -1, 1)),
        }
        stig = "estimated"
    else:
        v = _reciprocal_vertex(near, [score(sweep[x]) for x in near], 0.4 * coarse_step_m)
        if v is not None:
            proposal["focus_m"] = clip_focus(v)

    # 5) Apply focus and both stigmators in one move. Revert if it is not better.
    best = max(sweep.values(), key=score)
    if remaining() < 1:
        return done("hold_budget", stig)
    current = take(replace(start, **proposal), "joint")
    if score(current) < score(best):
        if stig == "estimated":
            stig = "reverted"
        if remaining() < 1:
            return done("hold_budget", stig)
        current = take(best.actual, "restore")
    elif stig == "estimated":
        stig = "accepted"

    # 6) Refine focus at +-refine_step; reuse the same frames for a secant stig update.
    if remaining() >= 3:
        c = current.actual
        pts: dict[float, Observation] = {c.focus_m: current}
        for f in (c.focus_m - refine_step_m, c.focus_m + refine_step_m):
            f = clip_focus(f)
            if f not in pts:
                pts[f] = take(replace(c, focus_m=f), "refine")
        rx = sorted(pts)
        ry = [score(pts[x]) for x in rx]
        update: dict[str, float] = {}
        v = _reciprocal_vertex(rx, ry, 0.5 * refine_step_m)
        if v is not None:
            update["focus_m"] = clip_focus(v)
        if stig == "accepted" and split1 is not None and len(rx) >= 3:
            re = np.array([energy[pts[x].index] for x in rx])
            rpk = [_reciprocal_vertex(rx, re[:, d], refine_step_m) for d in range(4)]
            if all(p is not None for p in rpk):
                split2 = (float(rpk[2] - rpk[0]), float(rpk[3] - rpk[1]))
                for i, axis in enumerate(("stig_x", "stig_y")):
                    gain = stig_gain_prior_m
                    moved = getattr(start, axis) - getattr(c, axis)
                    if abs(moved) > 0.02:
                        measured = (split1[i] - split2[i]) / moved
                        if 0.25 * stig_gain_prior_m <= measured <= 4 * stig_gain_prior_m:
                            gain = measured
                    update[axis] = float(np.clip(getattr(c, axis) - split2[i] / gain, -1, 1))
        best_refine = pts[rx[int(np.argmax(ry))]]
        if update and remaining() >= 1:
            final = take(replace(c, **update), "final")
            if score(final) < 0.97 * max(ry) and remaining() >= 1:
                take(best_refine.actual, "restore")
        else:
            settle(best_refine.actual, "restore")

    # 7) If edges now clip, lower the gain once so the detector gets a usable frame.
    last = trace[-1]
    if not last.quality.usable_exposure and remaining() >= 1:
        candidate = _expose(last.actual, last.quality)
        if candidate != last.actual:
            take(candidate, "final_exposure")

    return done("ready" if stig in ("accepted", "reverted") else "focus_only", stig)


class DirectionalSplitCalibrator:
    """v2 alignment with the `ColumnCalibrator.align_column(session)` interface.

    Wraps `align_directional` around a session exposing `set(**controls)` and
    `acquire() -> (image, readouts)`. Readouts are read with the keys focus,
    brightness, contrast, stigX and stigY; a missing key falls back to the
    requested value and therefore cannot be confirmed. Each `acquire` must return
    a new, complete frame. The full trace and status of the last run are kept in
    `last_result`. Validated offline only; see docs/alignment/v2_improvement_report.md.
    """

    def __init__(
        self,
        fast_res: str = "256x192",
        fast_dwell_s: float = 1e-6,
        max_frames: int = 12,
        **options: Any,
    ) -> None:
        self.fast_res = fast_res
        self.fast_dwell_s = fast_dwell_s
        self.max_frames = max_frames
        self.options = options
        self.last_result: Result | None = None

    def align_column(
        self,
        session: SEMSession,
        init_readouts: dict[str, Any] | None = None,
    ) -> AlignmentResult:
        extra_frames = 0
        session.set(res=self.fast_res, dwell=self.fast_dwell_s)
        if init_readouts is None:
            _, init_readouts = session.acquire()
            extra_frames = 1
        initial = Settings(
            focus_m=safe_wd_guard(float(init_readouts.get("focus", 0.010))),
            brightness=float(init_readouts.get("brightness", 0.0)),
            contrast=float(init_readouts.get("contrast", 50.0)),
            stig_x=float(init_readouts.get("stigX", 0.0)),
            stig_y=float(init_readouts.get("stigY", 0.0)),
        )
        state: dict[str, Any] = {"count": 0, "current": None}

        def capture(s: Settings) -> Frame:
            current = state["current"]
            changes = {_SESSION_KEYS[k]: v for k, v in vars(s).items()
                       if current is None or getattr(current, k) != v}
            if changes:
                session.set(**changes)
            image, readouts = session.acquire()
            state["count"] += 1
            state["current"] = s
            actual = Settings(**{k: float(readouts.get(name, getattr(s, k)))
                                 for k, name in _SESSION_KEYS.items()})
            return Frame(state["count"], actual, np.asarray(image))

        result = align_directional(capture, initial, max_frames=self.max_frames, **self.options)
        self.last_result = result
        final = result.frame.actual
        return AlignmentResult(
            focus_m=final.focus_m,
            stig_x=final.stig_x,
            stig_y=final.stig_y,
            contrast=final.contrast,
            brightness=final.brightness,
            sharpness_score=float(result.trace[-1].quality.tenengrad),
            frames_used=result.frames_used + extra_frames,
        )
