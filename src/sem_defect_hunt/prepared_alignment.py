"""v2.2 column alignment: specimen preparation, an isotropic alignment patch, line-focus astigmatism.

Why (live sandbox, report/alignment/sandbox/README.md and docs/alignment/v2_2_improvement_report.md):
v2.1 failed in four ways that no tuning of its focus search can fix.

1. Charging. 11 of 12 specimens report charging at 10,000x. On insect, tpp and asic the fast
   scan is fully white, on pic the image drifts and whitens. A gold coat removed all of it.
   -> `specimen_prep.charging_guard`: coat when the field stays saturated after exposure
   correction (or drifts); if coating is locked (cone-angle task), low vacuum.
2. No structure at the field centre (optics, resist, soimems), or a single straight edge (mems:
   a stigmator error changes its sharpness by 8-35 % against 80-87 % on isotropic texture).
   -> `specimen_prep.find_structure`: a 500x survey picks the nearest block textured in all
   directions and centres it with the stage. Focus and the stigmator optimum were the same
   within 11 um and 0.003 over +-200 um of stage travel, so the result transfers back.
3. The astigmatic line-focus trap. With a stigmator error of 0.24-0.29, v2.1 ended at a line
   focus (cpu: +43.7 / -40.6 um, the line foci are at +-150 um x |A|) and the stigmator search
   there found no gain. With the error 0.3 the sharpness at the circle of least confusion is only
   0.6-0.9 of a line-focus peak. -> `line_foci` / `stig_from_line_foci`: at a line focus the
   blur runs along one direction (structure-tensor direction ratio 0.24-0.46 against 0.8-0.98 at
   the midpoint), and the two line foci have perpendicular orientations. Their midpoint is the
   focus, half their distance over k = 150 um per unit is |A| (colleague's page model, confirmed
   live on cpu), and the orientation of the lower line focus gives the direction of the error.
   Default (`_line_focus_walk`): from one line-focus frame, walk the stigmators along that
   direction and the focus with them (k um per unit), so the image stays on the line focus of the
   remaining error and is sharpest at the correction; no second line focus needed. Alternative
   (`lfa_method="probe"`, `_line_focus_jump`): find the second line focus and jump to the
   midpoint. v2.1 then refines from a small residual (where it worked: start errors <= 0.16
   ended at 0.01-0.06). Calibrated live on cpu (2 seeds, scan rotation) and dielectric:
   `LfaModel`.
4. At 2000x the stigmators do not matter (optical quality 1.0 with the error 0.22 left), so the
   stigmator stage is skipped below `stig_min_mag`.

Not adopted (tested live, report section 7): a 3x3 spike filter (no gain), a direction-balanced
focus metric (it peaks at a line focus too), final-lens alignment (+0.8 % sharpness).

`PreparedCalibrator.align_column(live)` needs a `LiveAlignmentSession`-like object (set / acquire /
get / wait and `.session` for actions), because it moves the stage and may coat.

References:
    Ong, K. H., Phang, J. C. H., & Thong, J. T. L. (1997). A robust focusing and astigmatism
        correction method for the scanning electron microscope. Scanning, 19(8), 553-563.
        https://doi.org/10.1002/sca.4950190805 - the same family of method: astigmatism read from
        the anisotropy of under- and over-focused images (there in the Fourier domain; here with
        the structure tensor of the two line-focus frames).
    The midpoint rule and k = 150 um per unit come from a colleague's cone-angle procedure (branch
        nj/integration-v1, lab/policies/nj_cone.py) and were confirmed on the live cpu specimen.
    Brent, R. P. (1973). Algorithms for Minimization without Derivatives. Prentice-Hall (v2.1 search).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable

import numpy as np
from scipy import ndimage as ndi

from .alignment import AlignmentResult
from .coarse_to_fine_alignment import _SESSION_KEYS, adaptive_align, curve_width_m
from .image_control import Frame, Result, Settings
from .kinematics import safe_wd_guard
from .provider_baseline import sharpness_objective
from .specimen_prep import (PrepLog, _req, align_aperture, align_gun, apply_remedy, charging_guard, find_structure,
                            streak_check)

K_UM_PER_UNIT = 150.0      # line-focus half distance per unit of stigmator error (cpu, 10,000x and 5000x)
LINE_FOCUS_RATIO = 0.65    # direction ratio below this: blur along one direction
FLIP_DEG = 60.0            # orientations further apart than this belong to different line foci
STIG_MIN_MAG = 5000.0


def blur_orientation(img: np.ndarray) -> tuple[float, float]:
    """(Dominant gradient direction in degrees, -90..90 in image axes; direction ratio, 1 = isotropic)."""
    a = ndi.gaussian_filter(np.asarray(img, float), 1.0)
    gx, gy = ndi.sobel(a, 1), ndi.sobel(a, 0)
    xx, yy, xy = float((gx * gx).mean()), float((gy * gy).mean()), float((gx * gy).mean())
    gap = np.hypot(xx - yy, 2 * xy)
    return float(np.degrees(0.5 * np.arctan2(2 * xy, xx - yy))), float(max(xx + yy - gap, 0) / max(xx + yy + gap, 1e-30))


def _angdiff(a: float, b: float) -> float:
    """Smallest difference of two orientations (mod 180 degrees)."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


@dataclass(frozen=True)
class Sample:
    focus_m: float
    theta: float
    ratio: float
    score: float


@dataclass(frozen=True)
class LineFoci:
    low_m: float      # line focus at the smaller focus value
    high_m: float
    theta_low: float  # orientation (degrees) of the sharp edges at the lower line focus

    @property
    def mid_m(self) -> float:
        return 0.5 * (self.low_m + self.high_m)

    def amplitude(self, k_um: float = K_UM_PER_UNIT) -> float:
        return 0.5 * (self.high_m - self.low_m) * 1e6 / k_um


@dataclass(frozen=True)
class LfaModel:
    """Line-focus model: |A| = half the line-focus distance / k_um, and the lower line focus has its
    sharp edges at theta = offset_deg + sign * phi / 2 (phi = direction of the stigmator error).

    `srot_coupling` is how far the line-focus orientation turns in the image per unit of scan
    rotation (theta + srot_coupling * srot is what the model sees). A column-fixed astigmatism turns
    with the scan (1); the sandbox applies it in the scan frame (0, measured below).

    Sandbox default (live, scripts/sandbox_concerns_probe.py lfa; cpu seeds 11 and 23, cpu with
    srot 0.5 rad, dielectric; 44 errors of 0.15 to 0.45): theta = 90 - phi / 2, median orientation
    error 1 to 4 deg. With srot 0.5 rad the specimen turned by 28.6 deg in the image but the
    line-focus orientations moved by at most 8 deg, so the coupling is 0. The line-focus midpoint is
    the focus within -6 / +2 um. The peak-refined k is 133 to 136 um at |A| = 0.3 (113 at 0.15, 148
    at 0.45); k = 150 is kept (validated live with it): the 10 % difference is 0.03 at |A| = 0.3,
    below the 15 um frame step (0.05 at k 150), and the amplitude search after the jump absorbs it. The offline simulator of scripts/benchmark_alignment.py: k 4 x depth,
    theta = phi / 2.
    """
    k_um: float = K_UM_PER_UNIT
    offset_deg: float = 90.0
    sign: float = -1.0
    srot_coupling: float = 0.0


def line_foci(samples: list[Sample]) -> LineFoci | None:
    """Both line foci from frames at one stigmator setting, or None.

    Frames with a low direction ratio are blurred along one direction. The lowest-ratio frame sets
    one orientation; frames within 90 - FLIP_DEG of it form its group, frames more than FLIP_DEG
    away the other group (the perpendicular line focus). Each line focus is the sharpest frame of
    its group: far from focus the blur can stay anisotropic (offline simulator), so the lowest
    ratio alone does not locate it, while the sharpness peaks at each line focus (live cpu:
    peaks at -45 / +45 um for a stigmator error of 0.3, where the ratio is also lowest).
    """
    low = [s for s in samples if s.ratio < LINE_FOCUS_RATIO and s.score > 0]
    if len(low) < 2:
        return None
    seed = min(low, key=lambda s: s.ratio)
    group = [s for s in low if _angdiff(s.theta, seed.theta) <= 90.0 - FLIP_DEG]
    other = [s for s in low if _angdiff(s.theta, seed.theta) > FLIP_DEG]
    if not other:
        return None
    first, second = max(group, key=lambda s: s.score), max(other, key=lambda s: s.score)
    a, b = sorted((first, second), key=lambda s: s.focus_m)
    if b.focus_m - a.focus_m < 10e-6:
        return None
    return LineFoci(a.focus_m, b.focus_m, a.theta)


def stig_from_line_foci(lf: LineFoci, model: LfaModel = LfaModel(), srot_rad: float = 0.0) -> tuple[float, float]:
    """Stigmator error vector (to subtract) from the line foci.

    `srot_rad` enters through `model.srot_coupling` (0 in the sandbox: the astigmatism is applied
    in the scan frame, so the scan rotation does not change the estimate).
    """
    theta = lf.theta_low + model.srot_coupling * np.degrees(srot_rad)
    phi = np.radians(2.0 * model.sign * (theta - model.offset_deg))
    amp = lf.amplitude(model.k_um)
    return amp * float(np.cos(phi)), amp * float(np.sin(phi))


@dataclass
class V22Result:
    status: str
    stigmation: str
    prep: list[dict]
    focus_stage: Result | None = None
    line_foci: dict | None = None
    frames: int = 0
    moved_um: tuple[float, float] = (0.0, 0.0)
    log: list[dict] = field(default_factory=list)


class PreparedCalibrator:
    """v2.2 alignment with the `align_column(session)` interface (session: LiveAlignmentSession).

    Steps: gun alignment (if the transmission is low; watched on every frame after that) -> charging guard -> v2.1 focus search -> line-focus walk (or probe and jump) if the focus
    sits on a line focus (`adaptive_align(before_stig=...)`) -> v2.1 stigmator stage (skipped below
    `stig_min_mag`); only after a hold or on a one-direction field: survey, isotropic patch, align
    again there -> back to the start position. Full record in `last_result`.
    """

    def __init__(self, fast_res: str = "256x192", fast_dwell_s: float = 3e-6, max_frames: int = 36,
                 coat: str = "auto", remedy: str = "coat", find_patch: bool = True, survey_mag: float = 500.0,
                 stig_min_mag: float = STIG_MIN_MAG, line_focus: bool = True, return_to_start: bool = True,
                 use_wd_prior: bool = True, lfa_frames: int = 10, lfa_model: LfaModel = LfaModel(),
                 lfa_method: str = "walk", gun: bool = True, gun_watch_t: float = 0.9, gun_watch_max: int = 3,
                 focus_window_m: float | None = 1e-3, aperture: bool = False, aperture_max_mag: float = 5000.0,
                 streak_gate: bool = True, retry_remedy: bool = True, **options: Any) -> None:
        if coat not in ("auto", "never"):
            raise ValueError("coat must be 'auto' or 'never'")
        if lfa_method not in ("walk", "probe"):
            raise ValueError("lfa_method must be 'walk' or 'probe'")
        self.lfa_method, self.gun = lfa_method, gun
        self.gun_watch_t, self.gun_watch_max = gun_watch_t, gun_watch_max
        # Focus searches stay within the stage WD +- focus_window_m. Practice cone-angle (metalens,
        # charging streaks): the 400x coarse search ran to the lens limit (WD - 7.7 mm, later +29 mm).
        # The sandbox best focus is WD - 90 um; a 28 deg tilt adds about +-130 um over a survey move.
        self.focus_window_m = focus_window_m
        # Objective-aperture alignment on a focus wobble (off by default until validated live): at or
        # below `aperture_max_mag`, wobble 0.35 x the focus-curve width (about 140 um at 2000x).
        self.aperture, self.aperture_max_mag = aperture, aperture_max_mag
        # v2.2.1. Streak gate: a pass that ends "ready" on frames spoiled by charging streaks becomes
        # `hold_charging_streaks` (practice cone-angle re-test: "ready" at 2000x on pure streaks).
        # Remedy retry: when the first pass holds and the instrument reports charging on an uncoated
        # specimen that the guard left alone, apply the remedy and align once more (sandbox: uncoated
        # insect from 1.4 to 1.9 mm, clipped 15 % / 2 %, streaks 3 % / 2 %: no coat, both trials failed).
        self.streak_gate, self.retry_remedy = streak_gate, retry_remedy
        self.fast_res, self.fast_dwell_s, self.max_frames = fast_res, fast_dwell_s, max_frames
        if remedy not in ("coat", "lowvac"):
            raise ValueError("remedy must be 'coat' or 'lowvac' (coating locked, e.g. cone-angle)")
        self.coat, self.remedy, self.find_patch, self.survey_mag = coat, remedy, find_patch, survey_mag
        self.stig_min_mag, self.line_focus, self.return_to_start = stig_min_mag, line_focus, return_to_start
        # Revisit an uncorrected stigmator axis after the other one was corrected. Live cpu (charging):
        # an early frame scored high and blocked a 0.09 stigX correction; the revisit compares against
        # the frame just taken. Offline (36 starts): error < 0.06 in 34 against 31, +3.2 frames.
        # `stig_fresh` (a new reference frame per axis) cost 2 frames for no offline gain: off.
        options = {"stig_revisit": True, **options}
        self.use_wd_prior, self.lfa_frames, self.lfa_model, self.options = use_wd_prior, lfa_frames, lfa_model, options
        self.last_result: V22Result | None = None

    # ------------------------------------------------------------------------------------------
    def align_column(self, live, init_readouts: dict[str, Any] | None = None) -> AlignmentResult:
        prep = PrepLog()
        c0 = live.get()
        mag = float(c0["mag"])
        sx0, sy0 = float(c0.get("stageX", 0.0)), float(c0.get("stageY", 0.0))
        live.set(res=self.fast_res, dwell=self.fast_dwell_s)
        counter = {"frames": 0, "gun_realigned": 0}
        acquire = live.acquire

        def counted_acquire():
            counter["frames"] += 1
            img, ro = acquire()
            # Gun watchdog: the transmission comes with every frame's read-outs (no extra request).
            # Practice run: the gun controls were rewritten during the alignment (T 1.000 -> 0.059,
            # 32.7 -> 1.9 pA, frames of noise) by something other than our writes; re-align at once
            # and take the frame again, at most `gun_watch_max` times per alignment.
            t = ro.get("gunTransmission") if isinstance(ro, dict) else None
            if (self.gun and t is not None and float(t) < self.gun_watch_t
                    and counter["gun_realigned"] < self.gun_watch_max):
                counter["gun_realigned"] += 1
                prep.add(**align_gun(live), trigger=f"watchdog at frame {counter['frames']} (T {float(t):.3f})")
                counter["frames"] += 1
                img, ro = acquire()
            return img, ro

        live.acquire = counted_acquire  # count the preparation frames too
        try:
            return self._run(live, prep, mag, sx0, sy0, counter, init_readouts)
        finally:
            live.acquire = acquire

    def _run(self, live, prep: PrepLog, mag: float, sx0: float, sy0: float, counter: dict,
             init_readouts: dict[str, Any] | None) -> AlignmentResult:
        res = V22Result("started", "skipped", prep.steps)
        self.last_result = res
        # 0) Gun: the practice runs start with the source misaligned (transmission 0.036, noise only).
        if self.gun:
            align_gun(live, log=prep)
        # 1) Charging.
        if self.coat == "auto":
            charging_guard(live, remedy=self.remedy, log=prep)
        live.set(res=self.fast_res, dwell=self.fast_dwell_s)
        # 1b) Aperture: a misaligned aperture moves the field with focus (practice cone-angle).
        if self.aperture and mag <= self.aperture_max_mag:
            align_aperture(live, wobble_m=0.35 * curve_width_m(mag), log=prep)

        state: dict[str, Any] = {"count": 0, "current": None, "mag": mag}
        store: list[tuple[float, Settings, np.ndarray]] = []

        def capture(s: Settings) -> Frame:
            current = state["current"]
            changes = {_SESSION_KEYS[k]: v for k, v in vars(s).items() if current is None or getattr(current, k) != v}
            if changes:
                live.set(**changes)
            image, readouts = live.acquire()
            state["count"] += 1
            state["current"] = s
            actual = Settings(**{k: float(readouts.get(n, getattr(s, k))) for k, n in _SESSION_KEYS.items()})
            store.append((state["mag"], actual, np.asarray(image)))
            return Frame(state["count"], actual, np.asarray(image))

        def set_mag(m: float) -> None:
            live.set(mag=m)
            state["mag"] = m

        c = live.get()
        initial = Settings(focus_m=safe_wd_guard(float(c["focus"])), brightness=float(c["brightness"]),
                           contrast=float(c["contrast"]), stig_x=float(c["stigX"]), stig_y=float(c["stigY"]))
        stage = _req(live, live.session.readouts).get("stage") if hasattr(live, "session") else None
        prior = (stage or {}).get("wd") if self.use_wd_prior else None
        stig_on = mag >= self.stig_min_mag
        opts = dict(mag=mag, set_mag=set_mag, max_frames=self.max_frames, **self.options,
                    **({} if stig_on else {"stig_frames": 0}))
        if prior and self.focus_window_m:
            opts.update(focus_min_m=max(0.00305, float(prior) - self.focus_window_m),
                        focus_max_m=min(0.040, float(prior) + self.focus_window_m))
            initial = replace(initial, focus_m=float(np.clip(initial.focus_m, opts["focus_min_m"], opts["focus_max_m"])))

        def align(start: Settings, focus_prior: float | None) -> Result:
            """2)-4) One v2.1 pass: focus search; at the target magnification, before the
            stigmator stage, the line-focus hook; stigmators skipped below stig_min_mag."""
            hook = None
            if stig_on and self.line_focus:
                jump = self._line_focus_walk if self.lfa_method == "walk" else self._line_focus_jump
                hook = lambda cur, obs: jump(capture, cur, state["mag"], store, res, live)  # noqa: E731
            return adaptive_align(capture, start, focus_prior_m=focus_prior, log=res.log, before_stig=hook, **opts)

        r = self._gate(live, align(initial, float(prior) if prior else None), prep, "first pass")
        # 4b) Remedy retry (v2.2.1): the first pass failed on an uncoated, charging specimen.
        if r.status != "ready" and self.coat == "auto" and self.retry_remedy:
            rd = _req(live, live.session.readouts)
            if rd.get("charging") and rd.get("coat") in (None, "none") and not rd.get("lowVac"):
                done = apply_remedy(live, self.remedy, log=prep)
                prep.add(step="remedy_retry", remedy=done, first_status=r.status)
                if done != "failed":
                    live.set(res=self.fast_res, dwell=self.fast_dwell_s)
                    state["current"] = None
                    store.clear()
                    res.line_foci = None
                    c = live.get()
                    start = replace(initial, brightness=float(c["brightness"]), contrast=float(c["contrast"]))
                    r = self._gate(live, align(start, float(prior) if prior else None), prep, "after remedy")
        # 5) Only when this field cannot be aligned (a hold), or its structure runs in one direction
        #    (a line focus without a perpendicular one: no stigmator signal), survey at low
        #    magnification, move to a patch with texture in all directions and align there. Focus
        #    and stigmators transfer back (C5). On demand only: the survey costs 2 to 6 frames.
        single_direction = (stig_on and (res.line_foci or {}).get("decision") in ("second line focus not found",
                                                                                    "single direction")
                            and not r.stigmation.startswith("corrected"))
        if self.find_patch and (r.status != "ready" or single_direction):
            move = find_structure(live, survey_mag=self.survey_mag, target_mag=mag, log=prep)
            live.set(res=self.fast_res, dwell=self.fast_dwell_s)
            state["current"] = None  # the survey changed the exposure: send every setting again
            if move["dx_um"] or move["dy_um"]:
                res.moved_um = (move["dx_um"], move["dy_um"])
                store.clear()  # frames of the old field must not mix with the new field's line foci
                first = res.line_foci
                res.line_foci = None
                c = live.get()
                base = r.frame.actual if r.status == "ready" else initial
                start2 = replace(base, brightness=float(c["brightness"]), contrast=float(c["contrast"]))
                r2 = self._gate(live, align(start2, None if r.status == "ready" else (float(prior) if prior else None)),
                                prep, "patch")
                prep.add(step="patch_alignment", status=r2.status, stigmation=r2.stigmation,
                         first_status=r.status, first_stigmation=r.stigmation, first_line_foci=first)
                if r2.status == "ready" or r.status != "ready":
                    r = r2
        res.focus_stage = r
        final, status, stig_mode = r.frame.actual, r.status, r.stigmation
        if str((res.line_foci or {}).get("decision", "")).startswith(("jump (", "walk (")):
            stig_mode = f"line_focus+{stig_mode}"
        # 6) Back to the start field.
        if self.return_to_start and (res.moved_um[0] or res.moved_um[1]):
            live.set(stageX=sx0, stageY=sy0)
            capture(final)
        elif store and store[-1][1] != final:
            capture(final)
        res.status, res.stigmation, res.frames = status, stig_mode, counter["frames"]
        img = store[-1][2] if store else live.acquire()[0]
        return AlignmentResult(focus_m=final.focus_m, stig_x=final.stig_x, stig_y=final.stig_y,
                               contrast=final.contrast, brightness=final.brightness,
                               sharpness_score=float(sharpness_objective(img)), frames_used=counter["frames"])

    # ------------------------------------------------------------------------------------------
    def _gate(self, live, r: Result, prep: PrepLog, where: str) -> Result:
        """v2.2.1: no "ready" on frames spoiled by charging streaks (one extra frame, only when more
        than 10 % of the final frame's rows are bright lines)."""
        if not self.streak_gate or r.status != "ready":
            return r
        chk = streak_check(live, r.frame.image)
        if chk["streaky"]:
            prep.add(step="streak_gate", where=where, **chk)
            return replace(r, status="hold_charging_streaks")
        if chk.get("frames"):
            prep.add(step="streak_gate", where=where, **chk)
        return r

    def _line_focus_jump(self, capture: Callable[[Settings], Frame], cur: Settings, mag: float,
                         store: list, res: V22Result, live) -> Settings:
        """If the focus sits on a line focus: find the other one, jump focus to the midpoint and the
        stigmators by the estimated error; keep the jump only if the midpoint frame improves clearly."""

        def sample(entry) -> Sample:
            _, s, img = entry
            th, r = blur_orientation(img)
            return Sample(s.focus_m, th, r, float(sharpness_objective(img)))

        # orientation and direction ratio do not depend on the exposure, so all frames at this
        # magnification and stigmator setting count
        same = [e for e in store if e[0] == mag and abs(e[1].stig_x - cur.stig_x) < 1e-6
                and abs(e[1].stig_y - cur.stig_y) < 1e-6]
        samples = [sample(e) for e in same]
        best = next((s for s in reversed(samples) if abs(s.focus_m - cur.focus_m) < 1e-9), None)
        info: dict[str, Any] = {"best_ratio": None if best is None else best.ratio}
        res.line_foci = info
        if best is None or best.ratio >= LINE_FOCUS_RATIO:
            info["decision"] = "not at a line focus"
            return cur
        step = 15e-6
        lf = line_foci(samples)
        offsets = [j * step * sgn for j in range(1, 7) for sgn in (1, -1)]
        used = 0
        for off in offsets:
            if lf is not None or used >= self.lfa_frames:
                break
            f = cur.focus_m + off
            if any(abs(s.focus_m - f) < 0.3 * step for s in samples):
                continue
            capture(replace(cur, focus_m=float(np.clip(f, 0.00305, 0.040))))
            samples.append(sample(store[-1]))
            used += 1
            lf = line_foci(samples)
        # Confirm each line focus as a sharpness peak: frames one step either side (two rounds).
        for _ in range(2):
            if lf is None:
                break
            for f in (lf.low_m - step, lf.low_m + step, lf.high_m - step, lf.high_m + step):
                if used >= self.lfa_frames + 4 or any(abs(s.focus_m - f) < 0.3 * step for s in samples):
                    continue
                capture(replace(cur, focus_m=float(np.clip(f, 0.00305, 0.040))))
                samples.append(sample(store[-1]))
                used += 1
            new = line_foci(samples)
            if new == lf:
                break
            lf = new
        info["probe_frames"] = used
        if lf is None:
            info["decision"] = "second line focus not found"
            return cur
        srot = float(live.get().get("srot", 0.0))
        ex, ey = stig_from_line_foci(lf, self.lfa_model, srot)
        info.update(low_um=lf.low_m * 1e6, high_um=lf.high_m * 1e6, amplitude=lf.amplitude(self.lfa_model.k_um),
                    theta_low=lf.theta_low, error=(ex, ey))
        mid = float(np.clip(lf.mid_m, 0.00305, 0.040))
        before = capture(replace(cur, focus_m=mid))
        s0 = float(sharpness_objective(before.image))
        amp = float(np.hypot(ex, ey))
        ux, uy = (ex / amp, ey / amp) if amp > 0 else (1.0, 0.0)
        pts: dict[float, tuple[float, Settings]] = {}

        def ev(t: float, sign: float) -> float:
            cand = replace(cur, focus_m=mid, stig_x=float(np.clip(cur.stig_x - sign * t * ux, -1, 1)),
                           stig_y=float(np.clip(cur.stig_y - sign * t * uy, -1, 1)))
            fr = capture(cand)
            pts[t] = (float(sharpness_objective(fr.image)), fr.actual)
            return pts[t][0]

        sign = 0.0
        for sg in (1.0, -1.0):  # -1: the other branch of the orientation ambiguity
            pts.clear()
            gain = ev(amp, sg) / max(s0, 1e-30)
            info.setdefault("trials", []).append({"sign": sg, "score_gain": gain})
            if gain > 1.3:
                sign = sg
                break
        if not sign:
            info["decision"] = "jump rejected"
            return before.actual
        # The size from the line-focus distance is coarse (15 um steps; offline it read 0.6-0.8 of
        # the true size): a short 1-D search along the estimated direction, at the midpoint, where
        # the sharpness rises steeply as the remaining error shrinks.
        t = amp
        for _ in range(3):  # expand while the score still rises
            nxt = t * 1.5
            if nxt > 1.2 or ev(nxt, sign) <= pts[t][0]:
                break
            t = nxt
        if t == amp:
            ev(0.6 * amp, sign)
        ts = sorted(pts)
        k = int(np.argmax([pts[x][0] for x in ts]))
        if 0 < k < len(ts) - 1:
            a, b, c = ts[k - 1], ts[k], ts[k + 1]
            ya, yb, yc = (np.log(max(pts[x][0], 1e-300)) for x in (a, b, c))
            den = (b - a) * (yb - yc) - (b - c) * (yb - ya)
            if den != 0:
                v = b - 0.5 * ((b - a) ** 2 * (yb - yc) - (b - c) ** 2 * (yb - ya)) / den
                if a < v < c and min(abs(v - x) for x in ts) > 0.05 * amp:
                    ev(float(v), sign)
        t_best = max(pts, key=lambda x: pts[x][0])
        info.update(decision=f"jump (sign {sign:+.0f})", amplitude_search=sorted((round(x, 3), round(y[0] / s0, 2))
                                                                                  for x, y in pts.items()),
                    amplitude_used=t_best)
        return pts[t_best][1]

    # ------------------------------------------------------------------------------------------
    def _line_focus_walk(self, capture: Callable[[Settings], Frame], cur: Settings, mag: float,
                         store: list, res: V22Result, live) -> Settings:
        """Walk along the line focus to the stigmated focus (default; no search for the second line focus).

        A frame at a line focus is either the lower line focus of an error A u (u from its
        orientation, `LfaModel`) or the upper line focus of the error -A u. Moving the stigmators by
        -t u and the focus by +k t keeps the image on the line focus of the remaining error, whose
        length is |A - t| (first case) or |A + t| (second case). So the sharpness along t peaks at
        the correction, t = +A or -A, sharply on both sides: one frame at t = +0.1 picks the sign,
        an expanding ladder brackets the peak, a parabola in log(score) refines it (4 to 6 frames).
        The best frame of the walk, t = 0 included, is returned; v2.1's focus touch-up and
        stigmator stage follow.
        """
        same = [e for e in store if e[0] == mag and abs(e[1].stig_x - cur.stig_x) < 1e-6
                and abs(e[1].stig_y - cur.stig_y) < 1e-6]
        oris = [(e[1].focus_m, *blur_orientation(e[2])) for e in same]
        here = next((o for o in reversed(oris) if abs(o[0] - cur.focus_m) < 1e-9), None)
        info: dict[str, Any] = {"method": "walk", "best_ratio": None if here is None else here[2]}
        res.line_foci = info
        if here is None or here[2] >= LINE_FOCUS_RATIO:
            info["decision"] = "not at a line focus"
            return cur
        # Directional blur at every focus = structure in one direction (an edge), not astigmatism:
        # the orientation says nothing about the stigmators there.
        info["max_ratio"] = max(o[2] for o in oris)
        if info["max_ratio"] < LINE_FOCUS_RATIO:
            info["decision"] = "single direction"
            return cur
        m = self.lfa_model
        srot = float(live.get().get("srot", 0.0))
        phi = np.radians(2.0 * m.sign * (here[1] + m.srot_coupling * np.degrees(srot) - m.offset_deg))
        ux, uy, k = float(np.cos(phi)), float(np.sin(phi)), m.k_um * 1e-6
        info.update(theta=here[1], direction_deg=float(np.degrees(phi)) % 360.0)
        s0 = float(sharpness_objective(next(e[2] for e in reversed(same) if abs(e[1].focus_m - cur.focus_m) < 1e-9)))
        pts: dict[float, tuple[float, Settings]] = {0.0: (s0, cur)}

        def ev(t: float) -> float:
            t = round(float(t), 4)
            if t not in pts:
                fr = capture(replace(cur, focus_m=float(np.clip(cur.focus_m + k * t, 0.00305, 0.040)),
                                     stig_x=float(np.clip(cur.stig_x - t * ux, -1, 1)),
                                     stig_y=float(np.clip(cur.stig_y - t * uy, -1, 1))))
                pts[t] = (float(sharpness_objective(fr.image)), fr.actual)
            return pts[t][0]

        ladder = (0.1, 0.2, 0.35, 0.55, 0.85)
        sign = 1.0 if ev(ladder[0]) > 1.08 * s0 else (-1.0 if ev(-ladder[0]) > 1.08 * s0 else 0.0)
        if sign:
            prev = pts[round(sign * ladder[0], 4)][0]
            for t in ladder[1:]:
                y = ev(sign * t)
                if y <= prev:
                    break
                prev = y
            ts = sorted(pts)
            j = int(np.argmax([pts[x][0] for x in ts]))
            if 0 < j < len(ts) - 1:
                a, b, c = ts[j - 1], ts[j], ts[j + 1]
                ya, yb, yc = (np.log(max(pts[x][0], 1e-300)) for x in (a, b, c))
                den = (b - a) * (yb - yc) - (b - c) * (yb - ya)
                if den != 0:
                    v = b - 0.5 * ((b - a) ** 2 * (yb - yc) - (b - c) ** 2 * (yb - ya)) / den
                    if a < v < c and min(abs(v - x) for x in ts) > 0.03:
                        ev(v)
        t_best = max(pts, key=lambda x: pts[x][0])
        info.update(walk=sorted((x, round(y[0] / s0, 3)) for x, y in pts.items()), frames=len(pts) - 1,
                    t_best=t_best, decision=(f"walk (t {t_best:+.3f})" if t_best else "walk: no gain"))
        if t_best:
            info["error"] = (t_best * ux, t_best * uy)
        return pts[t_best][1]
