"""Mengkun's image-only SEM alignment. No network, session, stage or answer calls.

The caller supplies fresh, indexed frames with confirmed settings. Magnification,
field, detector, dwell, scan resolution and orientation must stay fixed.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable

import numpy as np
from scipy import fft, ndimage as ndi


@dataclass(frozen=True)
class Settings:
    focus_m: float
    brightness: float = 0.0
    contrast: float = 50.0
    stig_x: float = 0.0
    stig_y: float = 0.0

    def __post_init__(self):
        if not (0.00305 <= self.focus_m <= 0.040 and -50 <= self.brightness <= 50
                and 0 < self.contrast <= 100 and -1 <= self.stig_x <= 1
                and -1 <= self.stig_y <= 1):
            raise ValueError("Settings outside the supported range. Focus must be in meters.")


@dataclass(frozen=True)
class Frame:
    index: int
    actual: Settings
    image: np.ndarray


@dataclass(frozen=True)
class Quality:
    p01: float
    median: float
    p99: float
    low_clip: float
    high_clip: float
    tenengrad: float
    fft_fraction: float
    texture_ratio: float
    direction_ratio: float

    @property
    def balanced_energy(self) -> float:
        """Twice the geometric mean of the two structure tensor eigenvalues."""
        r = self.direction_ratio
        return float(self.tenengrad * 2 * np.sqrt(r) / (1 + r))

    @property
    def usable_exposure(self) -> bool:
        return (max(self.low_clip, self.high_clip) <= 0.025
                and 0.20 <= self.median <= 0.80 and self.p99 - self.p01 >= 0.12)


@dataclass(frozen=True)
class Observation:
    phase: str
    index: int
    actual: Settings
    quality: Quality


@dataclass(frozen=True)
class Result:
    status: str
    stigmation: str
    frame: Frame
    trace: tuple[Observation, ...]

    @property
    def frames_used(self) -> int:
        return len(self.trace)


@lru_cache(maxsize=4)
def _spectrum_masks(shape):
    h, w = shape
    window = np.outer(np.hanning(h), np.hanning(w))
    radius = np.hypot(fft.fftfreq(h)[:, None], fft.fftfreq(w)[None, :])
    return window, (radius >= 0.02) & (radius <= 0.35), (radius >= 0.10) & (radius <= 0.35)


def quality(image: np.ndarray) -> Quality:
    """Evaluate a fixed ROI. Intensities and clipping fractions use a 0–1 scale."""
    a = np.asarray(image)
    if a.dtype.kind != 'u' or a.dtype.itemsize not in (1, 2):
        raise ValueError("Expected uint8 or uint16 intensity values, without auto-stretch.")
    scale = np.iinfo(a.dtype).max
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = a[..., :3].mean(axis=-1)
    if a.ndim != 2 or min(a.shape) < 32:
        raise ValueError("Use a grayscale or RGB(A) ROI of at least 32 by 32.")
    a = a.astype(float) / scale
    lo, mid, hi = map(float, np.percentile(a, (1, 50, 99)))
    # A mixed second difference estimates high-frequency noise on smooth areas.
    residual = np.diff(np.diff(a, axis=0), axis=1)
    noise = np.median(np.abs(residual)) / 1.349
    smooth = ndi.gaussian_filter(a, 1.0)
    texture = float(smooth.std() / max(noise, 1 / 255))
    dx = ndi.sobel(smooth, 1) / 8
    dy = ndi.sobel(smooth, 0) / 8
    xx, yy, xy = (dx * dx).mean(), (dy * dy).mean(), (dx * dy).mean()
    energy = xx + yy
    gap = np.hypot(xx - yy, 2 * xy)
    # Do not interpret the specimen's dominant direction as an optical error.
    directions = float(max(0.0, energy - gap) / max(energy + gap, 1e-16))
    window, total, band = _spectrum_masks(a.shape)
    power = np.abs(fft.fft2((a - a.mean()) * window)) ** 2
    fraction = float(power[band].sum() / max(power[total].sum(), 1e-16))
    return Quality(lo, mid, hi, float((a <= .01).mean()), float((a >= .99).mean()),
                   float(energy), fraction, texture, directions)


def _expose(s: Settings, q: Quality) -> Settings:
    """Conservative feedback. Never change gain during the optical sweeps."""
    factor = 1.0
    if max(q.low_clip, q.high_clip) > .025:
        factor = .75
    elif q.p99 - q.p01 < .20:
        factor = 1.35
    delta = np.clip((.45 - q.median) * 95, -24, 24)
    if abs(.45 - q.median) < .07:
        delta = 0
    return replace(s, brightness=float(np.clip(s.brightness + delta, -50, 50)),
                   contrast=float(np.clip(s.contrast * factor, 1, 100)))


def _peak(xs, ys):
    """Use a quadratic vertex only between the neighbors of an interior peak."""
    k = int(np.argmax(ys))
    if k == 0 or k == len(xs) - 1:
        return None
    if min(ys[k-1:k+2]) <= 0:
        return None
    # Fit reciprocal sharpness locally. Always check the proposed vertex.
    left, center, right = (-1 / v for v in ys[k-1:k+2])
    curvature = left - 2 * center + right
    if curvature >= 0:
        return None
    shift = np.clip(0.5 * (left - right) / curvature, -.5, .5)
    return float(xs[k] + shift * (xs[k+1] - xs[k]))


def optimize_sem(capture: Callable[[Settings], Frame], initial: Settings, *,
                 max_frames: int = 13, focus_step_m: float = 0.00015,
                 stig_step: float = .15, correct_stig: bool = True,
                 min_stig_gain: float = .04) -> Result:
    """Run a bounded alignment on a fixed, textured field.

    capture(settings) applies the requested controls and returns one new frame.
    Each call consumes one frame, not necessarily one server action. A stale or
    inconsistent observation aborts immediately without issuing another command.
    """
    if not isinstance(max_frames, int) or max_frames < 7:
        raise ValueError("Need at least 7 frames including verification.")
    if not (0 < focus_step_m <= .001 and 0 < stig_step <= 1 and 0 <= min_stig_gain <= 1):
        raise ValueError("Check focus and stigmator step sizes and minimum gain.")
    trace: list[Observation] = []
    last = None
    stig = "skipped"

    def take(s: Settings, phase: str) -> Observation:
        nonlocal last
        if len(trace) >= max_frames:
            raise RuntimeError("Frame budget exhausted")
        frame = capture(s)
        if last is not None and (frame.index <= last.index or
                                frame.image.shape != last.image.shape or
                                frame.image.dtype != last.image.dtype):
            raise ValueError("Stale frame or changed image geometry/format")
        for key, value in vars(s).items():
            tol = 1e-8 if key == "focus_m" else 1e-4
            if abs(getattr(frame.actual, key) - value) > tol:
                raise ValueError(f"Unconfirmed setting: {key}")
        obs = Observation(phase, frame.index, frame.actual, quality(frame.image))
        trace.append(obs)
        last = frame
        return obs

    def done(status):
        return Result(status, stig, last, tuple(trace))

    base = take(initial, "initial")
    for _ in range(2):
        q = base.quality
        if q.p99 == q.p01 and q.tenengrad < 1e-12:
            return done("hold_no_signal")
        # Leave headroom for edges that brighten as the focus improves.
        if q.usable_exposure and .28 <= q.median <= .68 and q.p99 - q.p01 >= .20:
            break
        candidate = _expose(base.actual, q)
        if candidate == base.actual:
            break
        base = take(candidate, "exposure")
    if not base.quality.usable_exposure:
        return done("hold_exposure")
    if base.quality.texture_ratio < 1.1:
        return done("hold_low_texture")
    if max_frames - len(trace) < 5:
        return done("hold_budget")

    # Choose the objective once. Changing it during the sweep biases the comparison.
    balanced = base.quality.direction_ratio >= .075

    def score(o):
        # Ignore overexposed or textureless samples when selecting the best setting.
        q = o.quality
        if not q.usable_exposure or q.texture_ratio < 1.1:
            return 0.
        return q.balanced_energy if balanced else q.tenengrad

    s = base.actual
    points = [base]
    for i in (-2, -1, 1, 2):
        f = s.focus_m + i * focus_step_m
        if .00305 <= f <= .040:
            points.append(take(replace(s, focus_m=f), "focus"))
    points.sort(key=lambda o: o.actual.focus_m)
    # Extend an unbracketed peak by one step, keeping a verification frame.
    best = max(points, key=score)
    if best in (points[0], points[-1]) and len(trace) + 2 <= max_frames:
        side = -1 if best == points[0] else 1
        f = best.actual.focus_m + side * focus_step_m
        if .00305 <= f <= .040:
            points.append(take(replace(s, focus_m=f), "extend"))
            points.sort(key=lambda o: o.actual.focus_m)
    xs = [p.actual.focus_m for p in points]
    ys = [score(p) for p in points]
    best = max(points, key=score)
    if max(ys) <= 1.06 * min(ys) or sum(v > 0 for v in ys) < 3:
        take(base.actual, "restore")
        return done("hold_flat_curve")
    f = _peak(xs, ys)
    if f is None:
        take(best.actual, "verify_edge")
        return done("hold_focus_at_limit" if best in (points[0], points[-1])
                    else "hold_unreliable_neighbors")
    if abs(f - best.actual.focus_m) > 0.06 * focus_step_m and len(trace) + 2 <= max_frames:
        refined = take(replace(s, focus_m=f), "fine_focus")
        if score(refined) > 1.015 * score(best):
            best = refined

    # Four one-axis trials share one fixed focus and gain. Allow one fresh
    # verification of the joint choice and one rollback if the gain disappears.
    reference = best
    if not correct_stig:
        stig = "disabled"
    elif not balanced or best.quality.direction_ratio < .075:
        stig = "insufficient_directions"
    elif max_frames - len(trace) < 6:
        stig = "insufficient_budget"
    else:
        updates = {}
        for axis in ("stig_x", "stig_y"):
            start = getattr(reference.actual, axis)
            probes = [reference]
            for direction in (-1, 1):
                value = float(np.clip(start + direction * stig_step, -1, 1))
                if value != start:
                    probes.append(take(replace(reference.actual, **{axis: value}), axis))
            probes.sort(key=lambda o: getattr(o.actual, axis))
            positions = [getattr(o.actual, axis) for o in probes]
            values = [score(o) for o in probes]
            winner = int(np.argmax(values))
            if values[winner] > score(reference) * (1 + min_stig_gain):
                updates[axis] = positions[winner]
            elif len(probes) == 3 and abs(positions[0] + positions[2] - 2 * start) < 1e-6:
                vertex = _peak(positions, values)
                if vertex is not None and abs(vertex - start) >= .20 * stig_step:
                    updates[axis] = vertex
        stig = "no_gain"
        if updates:
            trial = take(replace(reference.actual, **updates), "verify_stig")
            if score(trial) > score(reference) * (1 + min_stig_gain):
                stig = "accepted"
                return done("ready")
            stig = "reverted"
    final = take(reference.actual, "verify_focus")
    if score(final) < .90 * score(reference):
        return done("hold_not_repeatable")
    if stig in ("insufficient_directions", "insufficient_budget", "disabled"):
        return done("focus_only")
    return done("ready")
