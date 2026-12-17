"""v2.1 column alignment: coarse-to-fine focus search, per-axis stigmation (sandbox-validated).

Why this exists: in the live sandbox the v2 directional controller held on most starts
(its texture gate was calibrated on offline noise). Live focus stacks (256 x 192, 3 us,
scripts/sandbox_focus_stack.py) showed that at 10,000x the sharpness curve is a narrow
peak (FWHM 20-80 um) that stands above a flat floor only within about +-110 um of focus;
a search that starts further out has no slope to follow. So:

1. Exposure at the target magnification (same feedback as `optimize_sem`).
2. Probe the focus at +-0.6 W around the start (W = expected curve width at the target
   magnification). A clear peak among the three frames means the start is in range.
3. Otherwise probe the same way around the stage working distance minus a specimen offset
   (sandbox: best focus 80-105 um below the stage WD; idea from the team's V6 module).
4. Otherwise zoom out by `coarse_ratio`, correct the exposure there (with the 10,000x
   exposure the 2,000x field was >50 % saturated on cpu), find the broader peak with an
   expanding (doubling) search, refine it, restore the exposure and zoom back in.
5. Fine focus at the target magnification. A bracket counts only when frames on both sides
   are clearly below the best; refinement by parabolic interpolation in log(sharpness).
   The result is "ready" only if the peak is clearly above some target-magnification
   frame; otherwise "hold_focus_unverified".
6. Stigmators one axis at a time in a bounded window, accepted only on a real gain, then a
   short focus touch-up (stigmator changes shift the best focus); a second round only
   after a window-edge correction.

Sharpness is the provider baseline's `sharpness_objective` (Tenengrad x (1 + 5 x FFT
band fraction)): on the live stacks it had the highest peak-to-floor ratio (3.7-13), 1-3 %
repeat noise and the most symmetric floor of the metrics tried. The noise-aware
`edge_score` (adapted from the team's V6 `optical_score`, yyang3025 branch) is kept as
`metric="edge"`; live its floor varied with exposure and was asymmetric in focus on cpu.
Margins are relative for the provider metric, which has no fixed scale.

`CoarseToFineCalibrator` has the same `align_column(session)` interface as the provider's
`ColumnCalibrator`; the session must also accept `mag` in `set`.

References:
    Brent, R. P. (1973). Algorithms for Minimization without Derivatives, ch. 5
        (parabolic interpolation with golden-section fallback). Prentice-Hall.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

import numpy as np

from .alignment import AlignmentResult, SEMSession
from .image_control import Frame, Observation, Result, Settings, _expose, quality
from .kinematics import safe_wd_guard
from .provider_baseline import sharpness_objective

_FOCUS_MIN_M = 0.00305
_FOCUS_MAX_M = 0.040
_SESSION_KEYS = {"focus_m": "focus", "brightness": "brightness", "contrast": "contrast",
                 "stig_x": "stigX", "stig_y": "stigY"}
_GOLDEN = 0.381966


def curve_width_m(mag: float) -> float:
    """Expected FWHM of the focus-sharpness curve at 256 x 192 (live sandbox, cpu specimen).

    Measured: ~50 um at 10,000x and ~400-490 um at 2,000x; other specimens were up to
    2.5x wider. Only used to size the first steps; the search adapts from there.
    """
    return 50e-6 * (10000.0 / max(float(mag), 50.0)) ** 1.3


def edge_score(image: np.ndarray) -> tuple[float, float]:
    """Noise-aware edge score and a noise proxy for a uint8/uint16 frame (>= 48 x 64 px).

    Adapted from the team's V6 `optical_score`: smooth (sigma 1.1), squared gradient in
    6 x 8 tiles, and per tile the 95th/99th percentiles minus 4.5/7 times the median (for
    pure Gaussian noise the gradient power is about exponential: q95 = 4.32 x median,
    q99 = 6.64 x median). The score is the mean of the best tiles' sqrt(signal), on an
    8-bit intensity scale. Returns (score, noise proxy).
    """
    from scipy.ndimage import gaussian_filter

    a = np.asarray(image, dtype=np.float64)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    a = a * (255.0 / np.iinfo(image.dtype).max) if np.asarray(image).dtype.kind == "u" else a
    im = gaussian_filter(a, 1.1)
    dy, dx = np.gradient(im)
    p = (dx * dx + dy * dy)[4:-4, 4:-4]
    h, w = p.shape[0] // 6, p.shape[1] // 8
    blocks = p[: 6 * h, : 8 * w].reshape(6, h, 8, w).transpose(0, 2, 1, 3).reshape(48, h * w)
    q50, q95, q99 = np.percentile(blocks, [50, 95, 99], axis=1)
    signal = np.maximum(0, q95 - 4.5 * q50) + np.maximum(0, q99 - 7 * q50)
    return float(np.mean(np.sort(np.sqrt(signal))[-12:-1])), float(np.sqrt(np.median(q50)))


def _log_parabola_vertex(xs: list[float], ys: list[float]) -> float | None:
    """Vertex of the parabola through (x, log y) for three points; None if not a maximum."""
    x = np.asarray(xs, float)
    y = np.log(np.maximum(np.asarray(ys, float), 1e-300))
    if len(x) != 3 or np.ptp(x) <= 0:
        return None
    c2, c1, _ = np.polyfit(x - x.mean(), y, 2)
    if not np.isfinite(c2) or c2 >= 0:
        return None
    return float(x.mean() - c1 / (2 * c2))


def adaptive_align(
    capture: Callable[[Settings], Frame],
    initial: Settings,
    *,
    mag: float,
    set_mag: Callable[[float], None] | None = None,
    focus_prior_m: float | None = None,
    max_frames: int = 36,
    coarse_ratio: float = 5.0,
    min_coarse_mag: float = 400.0,
    coarse_frames: int = 9,
    fine_frames: int = 9,
    stig_frames: int = 4,
    flat_tol: float = 0.25,
    score_floor: float = 0.6,
    gain_tol: float = 0.06,
    gain_floor: float = 0.3,
    stig_step: float = 0.15,
    stig_window: float = 0.45,
    stig_tol: float = 0.08,
    score_clip: float = 0.50,
    metric: str = "provider",
    prior_offset_m: float = -90e-6,
    log: list | None = None,
    before_stig: Callable[[Settings, Observation], Settings | None] | None = None,
    stig_fresh: bool = False,
    stig_revisit: bool = False,
    focus_min_m: float = _FOCUS_MIN_M,
    focus_max_m: float = _FOCUS_MAX_M,
) -> Result:
    """Coarse-to-fine focus and per-axis stigmation (v2.1).

    `capture` follows the `optimize_sem` contract: apply the settings, return one fresh
    frame with confirmed readbacks. `set_mag(m)` changes the magnification (used for the
    coarse stage; without it the coarse search runs at the target magnification). The
    last returned frame is always at the reported final settings and target magnification.

    v2.2 options (off in v2.1): `focus_min_m` / `focus_max_m` bound every focus search (default the
    lens range, 3.05 to 40 mm); `stig_fresh` starts each stigmator axis with a fresh frame at the
    current settings and judges the gain against it, not against an older best frame (on a
    charging specimen the score wanders by +-4 % within seconds at fixed settings, which blocked
    real corrections). `stig_revisit` searches an uncorrected axis again after the other axis was
    corrected (coordinate descent: the first search of that axis ran while the other error
    dominated).
    """
    if max_frames < 10:
        raise ValueError("Need at least 10 frames.")
    trace: list[Observation] = []
    frames: list[Frame] = []
    state = {"mag": float(mag)}
    if metric == "provider":
        # Relative margins only: this metric has no fixed scale (it follows the exposure gain).
        score_fn: Callable[[np.ndarray], tuple[float, float]] = lambda im: (sharpness_objective(im), 0.0)  # noqa: E731
        floor_scale = 0.0
    elif metric == "edge":
        score_fn, floor_scale = edge_score, 1.0
    else:
        raise ValueError(f"Unknown metric {metric!r}")

    def take(s: Settings, phase: str) -> Observation:
        if len(trace) >= max_frames:
            raise RuntimeError("Frame budget exhausted")
        frame = capture(s)
        if frames and frame.index <= frames[-1].index:
            raise ValueError("Stale frame")
        for key, value in vars(s).items():
            if abs(getattr(frame.actual, key) - value) > (1e-8 if key == "focus_m" else 1e-4):
                raise ValueError(f"Unconfirmed setting: {key}")
        obs = Observation(f"{phase}@{state['mag']:.0f}x", frame.index, frame.actual, quality(frame.image))
        edge[obs.index] = score_fn(frame.image)
        trace.append(obs)
        if log is not None:
            log.append(dict(phase=obs.phase, focus_m=s.focus_m, stig_x=s.stig_x, stig_y=s.stig_y,
                            edge=round(edge[obs.index][0], 3), noise=round(edge[obs.index][1], 3)))
        frames.append(frame)
        return obs

    def left() -> int:
        return max_frames - len(trace)

    edge: dict[int, tuple[float, float]] = {}

    def score(o: Observation) -> float:
        q = o.quality
        # Clipping alone does not hide focus structure; only a mostly saturated frame does.
        if max(q.low_clip, q.high_clip) > score_clip or q.p99 - q.p01 < 0.05:
            return 0.0
        return edge[o.index][0]

    def noise(o: Observation) -> float:
        return edge[o.index][1]

    def distinct(hi: Observation, lo: Observation, strong: bool = False, tol: float | None = None) -> bool:
        """`hi` beats `lo` by more than the noise margin (relative; plus an absolute floor for
        the edge score, whose noise-only frames score about 0.8 +- 0.2 in the simulator).
        `strong` is used to decide that a peak is really there.
        """
        a, b = score(hi), score(lo)
        rel, floor = (0.5, 1.0) if strong else (flat_tol if tol is None else tol, score_floor)
        return a > (1 + rel) * b + floor * floor_scale

    def zoom(m: float) -> None:
        if set_mag is not None and m != state["mag"]:
            set_mag(m)
            state["mag"] = m

    def done(status: str, stig: str) -> Result:
        return Result(status, stig, frames[-1], tuple(trace))

    def search(start: Settings, key: str, step: float, min_step: float, lo: float, hi: float,
               budget: int, known: Observation | None = None,
               tol: float | None = None) -> tuple[Settings, Observation, bool, list]:
        """1-D maximisation of the edge score along `key` with at most `budget` new frames.

        Expand (doubling) while the curve is flat or the best point is at an edge, then
        refine the bracket by parabolic interpolation in log(score), golden step as fallback.
        Returns (best settings, its observation, bracketed?, all observations).
        """
        pts: dict[float, Observation] = {}
        stop = len(trace) + budget
        x0 = float(np.clip(getattr(start, key), lo, hi))
        if known is not None and abs(getattr(known.actual, key) - x0) < 1e-12 and known.actual == start:
            pts[x0] = known

        def ev(x: float) -> bool:
            x = float(np.clip(x, lo, hi))
            if any(abs(x - q) <= 0.25 * min_step for q in pts) or len(trace) >= min(stop, max_frames):
                return False
            pts[x] = take(replace(start, **{key: x}), key)
            return True

        ev(x0)
        ev(x0 - step)
        ev(x0 + step)
        d, bracketed = step, False
        while len(trace) < min(stop, max_frames):
            xs = sorted(pts)
            ys = [score(pts[x]) for x in xs]
            k = int(np.argmax(ys))
            # Plateau: points not clearly below the best. A bracket needs clearly lower points on
            # both sides; one noisy low point next to a near-noise best is not a bracket.
            plateau = [i for i, x in enumerate(xs) if not distinct(pts[xs[k]], pts[x], tol=tol)]
            left_open, right_open = plateau[0] == 0, plateau[-1] == len(xs) - 1
            if left_open and right_open:  # flat: widen both ways, doubling
                d *= 2
                if xs[0] <= lo and xs[-1] >= hi:
                    break
                if not (ev(xs[0] - d) | ev(xs[-1] + d)):
                    break
                continue
            if left_open:  # the plateau reaches the left end: walk left, doubling
                if xs[0] <= lo or not ev(xs[0] - 2 * max(xs[1] - xs[0], step)):
                    break
                continue
            if right_open:
                if xs[-1] >= hi or not ev(xs[-1] + 2 * max(xs[-1] - xs[-2], step)):
                    break
                continue
            bracketed = True
            break
        while bracketed and len(trace) < min(stop, max_frames):
            xs = sorted(pts)
            ys = [score(pts[x]) for x in xs]
            k = int(np.argmax(ys))
            if k in (0, len(xs) - 1):
                break
            a, b, c = xs[k - 1], xs[k], xs[k + 1]
            if c - a <= 2 * min_step:
                break
            v = _log_parabola_vertex([a, b, c], [ys[k - 1], ys[k], ys[k + 1]])
            if v is None or not a < v < c or min(abs(v - q) for q in pts) < 0.5 * min_step:
                v = b + _GOLDEN * ((c - b) if (c - b) > (b - a) else (a - b))
            if not ev(v):
                break
        best = max(pts, key=lambda x: score(pts[x]))
        return replace(start, **{key: best}), pts[best], bracketed, list(pts.values())

    # 1) Exposure at the target magnification.
    base = take(initial, "initial")
    # Up to four steps: with the autoCB exposure from a slow scan, the 3 us fast scan was fully
    # saturated on some sandbox specimens (insect, tpp, metalens).
    for _ in range(4):
        q = base.quality
        if q.usable_exposure and 0.28 <= q.median <= 0.68 and q.p99 - q.p01 >= 0.20:
            break
        candidate = _expose(base.actual, q)
        if candidate == base.actual:
            break
        base = take(candidate, "exposure")
    q = base.quality
    if q.p99 == q.p01 and q.tenengrad < 1e-12:  # still uniform after the exposure steps
        return done("hold_no_signal", "skipped")
    # A badly defocused frame has a small dynamic range; that alone is not a reason to stop.
    if max(q.low_clip, q.high_clip) > 0.25 or not 0.05 <= q.median <= 0.95:
        return done("hold_exposure", "skipped")

    w = curve_width_m(mag)
    cur = base.actual

    def probe_at(center: Settings, label: str, first: Observation | None) -> tuple[Observation, bool, list]:
        """Frames at the centre and +-0.6 W; is there a clear peak among them?"""
        obs = [first if first is not None else take(center, label)]
        for sgn in (-1, 1):
            f = float(np.clip(center.focus_m + sgn * 0.6 * w, focus_min_m, focus_max_m))
            obs.append(take(replace(center, focus_m=f), label))
        top = max(obs, key=score)
        return top, any(distinct(top, o, strong=True) for o in obs if o is not top), obs

    # 2) Is the peak already visible at the start focus?
    top, visible, fine_obs = probe_at(cur, "probe", base)
    # 3) If not, try the stage working distance (minus the usual specimen offset) at the
    #    target magnification: in the sandbox the best focus sat 80-105 um below it.
    prior_f = None
    if focus_prior_m is not None:
        prior_f = float(np.clip(focus_prior_m + prior_offset_m, focus_min_m, focus_max_m))
    if not visible and prior_f is not None and abs(prior_f - cur.focus_m) > 0.6 * w:
        top, visible, more = probe_at(replace(cur, focus_m=prior_f), "prior", None)
        fine_obs += more
    if visible:
        s_fine, o_fine, ok, obs = search(top.actual, "focus_m", 0.3 * w, 0.1 * w, focus_min_m, focus_max_m,
                                         budget=fine_frames, known=top)
        fine_obs += obs
    else:
        # 4) Coarse stage at a lower magnification, with its own exposure: the field there
        #    can be much brighter (live: >50 % saturated with the 10,000x exposure).
        coarse_mag = max(mag / coarse_ratio, min_coarse_mag) if set_mag else mag
        wc = curve_width_m(coarse_mag)
        zoom(coarse_mag)
        o_c = take(cur if prior_f is None else replace(cur, focus_m=prior_f), "coarse_start")
        for _ in range(3):
            if o_c.quality.usable_exposure:
                break
            candidate = _expose(o_c.actual, o_c.quality)
            if candidate == o_c.actual:
                break
            o_c = take(candidate, "coarse_exposure")
        # The fine stage refines anyway, so the coarse bracket only needs to shrink to ~0.3 wc.
        s_c, _, ok_c, _ = search(o_c.actual, "focus_m", 0.5 * wc, 0.15 * wc, focus_min_m, focus_max_m,
                                 budget=coarse_frames, known=o_c)
        zoom(float(mag))
        if not ok_c:
            take(base.actual, "restore")
            return done("hold_flat_curve", "skipped")
        s_c = replace(s_c, brightness=base.actual.brightness, contrast=base.actual.contrast)
        s_fine, o_fine, ok, obs = search(s_c, "focus_m", 0.6 * w, 0.1 * w, focus_min_m, focus_max_m,
                                         budget=fine_frames)
        fine_obs += obs
    cur, best_obs = s_fine, o_fine
    # The peak counts as found only if some frame at the target magnification is clearly worse.
    verified = ok and any(distinct(best_obs, o, strong=True) for o in fine_obs if o.index != best_obs.index)

    # v2.2 hook (None in v2.1): e.g. a line-focus astigmatism jump; its own frames go through
    # `capture` but are not counted here. A changed result gets a frame and a short focus search.
    if before_stig is not None and verified and stig_frames > 0 and left() >= 10:
        s_new = before_stig(cur, best_obs)
        if s_new is not None and s_new != cur:
            cur, best_obs = s_new, take(s_new, "line_focus")
            s_t, o_t, _, _ = search(cur, "focus_m", 0.3 * w, 0.08 * w, focus_min_m, focus_max_m,
                                    budget=4, known=best_obs)
            if score(o_t) > score(best_obs):
                cur, best_obs = s_t, o_t

    # 4) Stigmators, one axis at a time, at the target magnification, then a focus touch-up.
    # Up to two rounds: with focus at an astigmatic line focus the first round can overshoot.
    stig_mode = "skipped"
    axes: tuple[str, ...] = ("stig_x", "stig_y")
    for _round in range(2):
        changed = overshoot = False
        corrected: set[str] = set()
        for axis in axes:
            if not verified or stig_frames <= 0 or max_frames - len(trace) < 5:  # stig_frames=0: skip (v2.2)
                break
            c0 = getattr(cur, axis)
            ref = best_obs
            if stig_fresh:  # compare within the same few seconds (charging drift)
                ref = take(cur, axis)
                cur = ref.actual
            # A bounded window: far from focus, large stig can bring one line focus into the frame.
            s_new, o_new, ok_s, _ = search(cur, axis, stig_step, 0.03, max(-1.0, c0 - stig_window),
                                           min(1.0, c0 + stig_window), budget=stig_frames, known=ref,
                                           tol=stig_tol)
            # A bracketed stig curve shows real structure, so a smaller gain is trusted there;
            # an unbracketed one (best at the window edge) must win clearly.
            gain = score(o_new) > (1 + gain_tol) * score(ref) + gain_floor * floor_scale
            if (ok_s and gain) or distinct(o_new, ref, strong=True):
                cur, best_obs = s_new, o_new
                stig_mode, changed, overshoot = "corrected", True, overshoot or not ok_s
                corrected.add(axis)
            else:
                best_obs = ref  # same settings; with stig_fresh the newer frame
                if stig_mode == "skipped":
                    stig_mode = "checked"
        if not changed:
            break
        if max_frames - len(trace) >= 4:
            s_t, o_t, _, _ = search(cur, "focus_m", 0.3 * w, 0.08 * w, focus_min_m, focus_max_m,
                                    budget=min(4, max_frames - len(trace) - 2), known=best_obs)
            if score(o_t) > (1 + gain_tol) * score(best_obs) + gain_floor * floor_scale:
                cur, best_obs = s_t, o_t
        if overshoot:  # an unbracketed (window-edge) correction: both axes again
            axes = ("stig_x", "stig_y")
        elif stig_revisit and len(corrected) < len(axes):  # the other axis changed the landscape
            axes = tuple(a for a in axes if a not in corrected)
        else:
            break
    # Sharper edges can clip: lower the gain once so the detector gets a usable frame.
    if not best_obs.quality.usable_exposure and max_frames - len(trace) >= 2:
        candidate = _expose(cur, best_obs.quality)
        if candidate != cur:
            take(candidate, "final_exposure")
            cur = candidate
    # Make sure the last frame is at the final settings.
    if trace[-1].actual != cur:
        if max_frames - len(trace) >= 1:
            take(cur, "final")
        else:
            cur = trace[-1].actual
    if not verified:
        return done("hold_focus_unverified", stig_mode)
    return done("ready", stig_mode)


class CoarseToFineCalibrator:
    """v2.1 alignment with the `ColumnCalibrator.align_column(session)` interface.

    The session must accept `set(mag=...)` for the coarse stage. Read-outs must contain
    `mag` (or pass `init_readouts` with it). Full trace and status: `last_result`.
    """

    def __init__(self, fast_res: str = "256x192", fast_dwell_s: float = 3e-6, max_frames: int = 36,
                 use_wd_prior: bool = True, **options: Any) -> None:
        self.use_wd_prior = use_wd_prior
        self.fast_res = fast_res
        self.fast_dwell_s = fast_dwell_s
        self.max_frames = max_frames
        self.options = options
        self.last_result: Result | None = None
        self.last_log: list[dict] = []

    def align_column(self, session: SEMSession, init_readouts: dict[str, Any] | None = None) -> AlignmentResult:
        extra = 0
        self.last_log = []
        session.set(res=self.fast_res, dwell=self.fast_dwell_s)
        if init_readouts is None:
            _, init_readouts = session.acquire()
            extra = 1
        mag = float(init_readouts.get("mag", 0) or 0)
        if mag <= 0:
            getter = getattr(session, "get", None)
            mag = float(getter().get("mag", 10000.0)) if getter else 10000.0
        initial = Settings(focus_m=safe_wd_guard(float(init_readouts.get("focus", 0.010))),
                           brightness=float(init_readouts.get("brightness", 0.0)),
                           contrast=float(init_readouts.get("contrast", 50.0)),
                           stig_x=float(init_readouts.get("stigX", 0.0)),
                           stig_y=float(init_readouts.get("stigY", 0.0)))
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
            actual = Settings(**{k: float(readouts.get(name, getattr(s, k))) for k, name in _SESSION_KEYS.items()})
            return Frame(state["count"], actual, np.asarray(image))

        stage = init_readouts.get("stage") if isinstance(init_readouts.get("stage"), dict) else {}
        prior = stage.get("wd") if self.use_wd_prior else None
        result = adaptive_align(capture, initial, mag=mag, set_mag=lambda m: session.set(mag=m),
                                focus_prior_m=float(prior) if prior else None,
                                max_frames=self.max_frames, log=self.last_log, **self.options)
        self.last_result = result
        final = result.frame.actual
        return AlignmentResult(focus_m=final.focus_m, stig_x=final.stig_x, stig_y=final.stig_y,
                               contrast=final.contrast, brightness=final.brightness,
                               sharpness_score=float(result.trace[-1].quality.tenengrad),
                               frames_used=result.frames_used + extra)
