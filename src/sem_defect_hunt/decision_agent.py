"""Runs the decision module with anybody's calibrator, search order and detector (owner: Jie).

It never submits. The result is a proposal that a person or a separate script may send:

    agent = DecisionAgent(calibrator=DirectionalSplitCalibrator(), detector=VoidAndDefectDetector())
    found = agent.find(session, CoarseExplorer().generate_spiral_waypoints(mag=2000), 2000, 4000, brief=challenge["brief"])
    if found.ready:                       # status == "verified"
        print(found.x_m, found.y_m)

Every part only needs the interface that is already in the shared files:
    calibrator.align_column(session, init_readouts) -> object with focus_m, stig_x, stig_y
    detector.detect(frame, mag=, srot_rad=[, brief=]) -> (candidate, map); the candidate has snr, approx_span_px,
        delta_stage_x_m and delta_stage_y_m
    tiles: Waypoint objects or (x, y) pairs [m] in visiting order

Two things are kept apart: `chance` says how likely the candidate is the target, `status` says whether the answer may be sent.
"""

from __future__ import annotations

import inspect
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from .agent import _image_rotation
from .alignment import ColumnCalibrator
from .decision import Policy
from .decision_checks import (
    ASTIGMATISM,
    CHANGED,
    CHARGING,
    DEFOCUS,
    EXPOSURE,
    NO_SIGNAL,
    SHARP,
    UNKNOWN,
    Optics,
    charge_drift_um,
    charged,
    diagnose,
    edge_energy,
    edge_strength,
    exposed,
    focus_proven,
    focus_shift,
    optics_error,
    pattern_angle,
    peak_verdict,
    signal,
    trial_stig,
)
from .decision_profiles import ALIGN_MAG, zoom_for
from .detector import DefectDetector
from .kinematics import clamp_stage, hfw_from_mag, safe_wd_guard

VERIFIED = "verified"                       # seen again in a fresh, centred, focused picture
UNCERTAIN = "uncertain"                     # a candidate, but at least one check failed: see Found.checks
REJECTED = "rejected"                       # every candidate was refuted by a closer look
NOT_FOUND = "not_found"                     # no candidate at all
UNRESOLVED = "unresolved"                   # nothing found, or every candidate refuted, in pictures too blurred to rule a defect out
BUDGET_EXHAUSTED = "budget_exhausted"       # time or actions ended before the last checks

SPAN_REF_PX = 1024                          # detectors report spans in pixels of a 1024 px wide frame


class BudgetExhausted(Exception):
    """Raised INSTEAD of sending a command that the budget does not cover."""


@dataclass
class Found:
    """A proposal and why it can or cannot be trusted."""

    status: str
    x_m: float | None
    y_m: float | None
    chance: float                           # confidence in the candidate, not permission to send it
    seconds: float
    actions: int
    checks: dict = field(default_factory=dict)
    trace: list = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return self.status == VERIFIED

    @property
    def sure(self) -> bool:
        return self.ready


class BudgetedSession:
    """Passes everything on and refuses set() and act() once the budget is used.

    The server counts control changes as actions. Its own count is read by used(); in between, changes are counted here, so a
    calibrator that is handed this object cannot overrun either.
    """

    def __init__(self, session: Any, seconds: float, actions: int) -> None:
        self._s, self.seconds, self.actions = session, seconds, actions
        self.hold = (0.0, 0)                # (seconds, actions) that may not be touched now
        self._n, self._t, self._t0 = 0, 0.0, time.monotonic()
        self.used()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._s, name)

    def used(self) -> tuple[float, int]:
        """(seconds, actions) as the server counts them, else our own count."""
        state = getattr(self._s, "state", None)
        run = ((state() or {}).get("run") if callable(state) else None) or {}
        here = time.monotonic()
        self._t = self._t + here - self._t0 if run.get("time_used") is None else float(run["time_used"])
        self._t0 = here
        if run.get("actions_used") is not None:
            self._n = int(run["actions_used"])
        return self._t, self._n

    def room(self, seconds: float, actions: int) -> bool:
        t, n = self.used()
        return t + seconds <= self.seconds and n + actions <= self.actions

    def _pay(self) -> None:
        if self._n + 1 > self.actions - self.hold[1] or self._t + time.monotonic() - self._t0 > self.seconds - self.hold[0]:
            self.used()                     # the server decides: waiting on our side need not count there
        if self._n + 1 > self.actions - self.hold[1]:
            raise BudgetExhausted(f"{self._n} of {self.actions} actions used")
        if self._t + time.monotonic() - self._t0 > self.seconds - self.hold[0]:
            raise BudgetExhausted(f"{self._t:.0f} of {self.seconds:.0f} s used")
        self._n += 1

    def set(self, **controls: Any) -> Any:
        self._pay()
        return self._s.set(**controls)

    def act(self, *a: Any, **k: Any) -> Any:
        self._pay()
        return self._s.act(*a, **k)

    def submit(self, *a: Any, **k: Any) -> Any:
        raise PermissionError("DecisionAgent only proposes. Submit outside of it.")


def native(frame: Any, res: str) -> Any:
    """The server always sends 1024 x 768 pixels. At a lower scan resolution each value fills a block; here it becomes one pixel again."""
    a = np.asarray(frame)
    k = a.shape[1] // int(res.split("x")[0])
    if k < 2:
        return a
    h, w = a.shape[0] // k, a.shape[1] // k
    return np.rint(a[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3))).astype(a.dtype)


# These calibrators talk to the server through live_adapter.LiveAlignmentSession (read-outs, settling after a change, native resolution).
LIVE_CALIBRATORS = ("PreparedCalibrator", "CoarseToFineCalibrator")


# The setting of our own practice pictures of the chip: not charged and rich in contrast without a coating, at 2000x and 4000x.
CHIP_BEAM = {"detector": "bse", "hv": 5000.0, "spot": 5.0}


def charging_recovery(remedy: str = "coat", first: Iterable[dict] = (), after: Iterable[dict] = ({"detector": "bse"}, {"hv": 20000.0}, {"hv": 30000.0}),
                      locked: Iterable[str] = ()) -> Callable[[Any], str]:
    """DecisionAgent(on_charging=charging_recovery()): what to do about charging, with specimen_prep.charging_guard in the middle.

    first: settings to try before anything else, they cost less than a coating. Then the guard: coat, or low vacuum (remedy="lowvac").
    after: if the picture is then dark or featureless, settings to try one by one, each on top of the state after the guard. Not yet tested on
    the server. What does not help is taken back. Controls in `locked` are never touched, and the voltage is not raised without a coating,
    because that could bring the charging back. Every command goes through the budget; DecisionAgent checks the optics again afterwards.
    procedure.log has the result, the actions and the instrument time of every step."""
    locked = set(locked)

    def procedure(session: Any) -> str:
        from .live_adapter import LiveAlignmentSession
        from .specimen_prep import charging_guard, coat, expose, low_vacuum
        live = LiveAlignmentSession(session)

        def left() -> int:
            return session.actions - session.hold[1] - session.used()[1]

        def attempt(step: dict) -> tuple[bool, str] | None:
            """None: not allowed, refused or already set."""
            now = session.get()
            if locked & set(step) or all(now.get(k) == v for k, v in step.items()):
                return None
            try:
                live.set(**step)
                return judge(expose(live)[0])
            except (RuntimeError, ValueError) as e:
                return False, f"refused: {e}"

        def judge(frame: Any) -> tuple[bool, str]:
            ro = session.readouts()
            if charged(frame, ro):
                return False, "still charged"
            if charge_drift_um(ro) > procedure.max_drift_um:
                return False, f"still shifted by charge, {charge_drift_um(ro):.2f} um"
            return signal(frame)

        def text(step: dict) -> str:
            return ", ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in step.items())

        said, log, loose = [], [], False
        procedure.log = log

        def note(what: str, result: str, since: tuple[int, float]) -> None:
            n, t = session.used()[1], float(session.readouts().get("t", 0.0))
            said.append(f"{what}: {result}")
            log.append(dict(step=what, result=result, actions=n - since[0], instrument_s=round(t - since[1], 2)))

        def since() -> tuple[int, float]:
            return session.used()[1], float(session.readouts().get("t", 0.0))

        def finish() -> str:
            if loose:
                live.acquire()                                   # settle after taking a setting back, or the next picture has old rows
            return "; ".join(said)

        def keep(steps: Iterable[dict]) -> bool:
            nonlocal loose
            for step in steps:
                now, begin = session.get(), since()
                before = {k: now[k] for k in (*step, "brightness", "contrast") if k in now}
                if left() < 7:                                   # to try it, to set the exposure and to take it back
                    said.append("no budget for more")
                    return False
                got = attempt(step)
                if got is None:
                    continue
                loose = not got[0]
                if loose:
                    live.set(**before)
                note(text(step), got[1], begin)
                if got[0]:
                    return True
            return False

        if keep(first):
            return finish()
        if left() < 16:                                          # never stop half way, with the chamber open or the beam off
            said.append("no budget for a coating")
            return finish()
        begin, loose = since(), False
        how = "lowvac" if "coat" in locked else remedy
        done = charging_guard(live, remedy=how)
        good, why = judge(live.acquire()[0])
        if done == "not_needed" and "shifted" in why and session.readouts().get("coat") in (None, "none"):
            # The guard looks for white pictures. A good one can still be shifted as a whole; a coating was seen to stop that.
            try:
                coat(live) if how == "coat" else low_vacuum(live)
                done = "coated" if how == "coat" else "low_vacuum"
                good, why = judge(expose(live)[0])
            except (RuntimeError, ValueError) as e:
                why += f"; refused: {e}"
        note(done, why, begin)
        if not good:                                             # it may have been coated before: what counts is the coating, not who made it
            coated = session.readouts().get("coat") not in (None, "none")
            keep(s for s in after if coated or "hv" not in s)
        return finish()

    procedure.settles = True                # its last picture is taken after the detector has settled
    procedure.max_drift_um = math.inf       # DecisionAgent puts the limit of the task here
    return procedure


def recovery_for(challenge: dict) -> Callable[[Any], str]:
    """The recovery for one task, from challenge["locked"], ["specimen"] and the brief."""
    locked = set(challenge.get("locked") or ())
    if "sidewall" in str(challenge.get("brief", "")).lower():
        locked |= {"hv", "spot"}            # the measurement of the angle is calibrated at one voltage and probe size
    return charging_recovery(first=(CHIP_BEAM,) if challenge.get("specimen") == "asic" else (), locked=locked)


def as_tiles(tiles: Iterable[Any]) -> list[tuple[float, float]]:
    """Waypoint objects (x_m, y_m) or pairs, as unique pairs in the same order."""
    out: list[tuple[float, float]] = []
    for t in tiles:
        x, y = (t.x_m, t.y_m) if hasattr(t, "x_m") else t
        p = clamp_stage(float(x), float(y))
        if not (math.isfinite(p[0]) and math.isfinite(p[1])):
            raise ValueError(f"tile without a position: {t!r}")
        if p not in out:
            out.append(p)
    return out


@dataclass
class _View:
    x: float
    y: float
    snr: float
    span_px: float
    frame: Any
    holds: bool                             # focus and height are those of the last check of the optics
    fault: str                              # why this picture is no evidence, "" when it is: see DecisionAgent._fault
    drift_um: float                         # shift of the whole picture by charge, as the server reports it
    stage: tuple[float, float] | None       # where the server says the stage is

    @property
    def usable(self) -> bool:
        """A shifted picture can still be looked at, the others cannot."""
        return self.fault in ("", "drift")


class DecisionAgent:
    FINAL_N = 10                            # actions kept for the last checks: at most 1 look, 6 trial settings, 1 last look, 2 spare
    CHECK_N = 9                             # one check of the optics
    FINAL_S = 20.0

    def __init__(
        self,
        calibrator: Any = None,
        detector: Any = None,
        confirm_snr: float = 8.0,
        typical_snr: float = 15.0,
        align_at: Any = None,
        min_span_px: float = 15.0,
        max_span_px: float = 400.0,
        centre_tol_m: float = 0.3e-6,
        depth_of_focus: float = 24.3e-3,
        same_pattern: bool = False,
        focus_tol: float = 3.5,
        stig_tol: float = 0.05,
        max_blur_um: float = 0.18,
        align_mag: float | None = None,
        check_mag: float = 5000.0,
        check_first: bool = True,
        trusted: bool = True,
        focus_from_wd: float = 150e-6,
        align_step: tuple[float, float] = (0.0, 0.0),
        stig_trial: float = 0.12,
        drift_tol_m: float = 12e-6,
        local_check: bool = True,
        on_charging: Callable[[Any], Any] | None = None,
        recovery_actions: int = 40,
        max_drift_m: float | None = None,
        local_step: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        self.calibrator = calibrator or ColumnCalibrator()
        if getattr(self.calibrator, "coat", "never") == "auto":
            raise ValueError('only one may treat charging: PreparedCalibrator(coat="never") with on_charging=charging_recovery()')
        self.detector = detector or DefectDetector()
        self.confirm_snr = confirm_snr      # both depend on the detector's scale and have to be set with practice runs
        self.typical_snr = typical_snr
        # One place (x, y) or several, best first, with edges in BOTH directions. Never the defect: scanning darkens it. The next one is
        # taken when a place turns out to be useless.
        first = list(align_at) if align_at is not None else []
        self.places = [tuple(align_at)] if first and not hasattr(first[0], "__len__") else [tuple(q) for q in first]
        self.min_span_px = min_span_px      # the server wants at least 15 px
        self.max_span_px = max_span_px      # from this size on, a second look at half the magnification decides: see _sized_look
        self.centre_tol_m = centre_tol_m
        self.depth_of_focus = depth_of_focus  # depth of focus [m] times magnification (panel: 12 um at 2000x)
        # Largest error that still counts as sharp. The last check tries twice this distance on both sides: one side only wins when
        # the error is larger than the tolerance. 3.5 depths of focus are 21 um at 4000x, a blur radius of 0.11 um.
        self.focus_tol = focus_tol
        self.stig_tol = stig_tol            # in stigmator units; their strength on the server has not been measured
        self.max_blur_um = max_blur_um      # largest blur radius that counts as sharp; what the server accepts is not known
        # Each calibrator works at its own magnification, see decision_profiles.ALIGN_MAG. Unknown ones get search_mag.
        self.align_mag = align_mag or ALIGN_MAG.get(type(self.calibrator).__name__)
        self.check_mag = check_mag
        self.check_first = check_first      # ask whether the picture is already sharp before calibrating
        self.trusted = trusted              # False: this detector cannot tell this defect from a sound sample, so nothing is verified
        # Way [m] from one picture of the check to the next, along the pattern and longer than a field (25 x 19 um at 5000x). On insulators
        # every further picture of the same field is charged more. (0, 0): always the same field.
        self.align_step = tuple(align_step)
        self.first_trial = stig_trial       # the sandbox moved the line foci by about 150 um per unit; adapted when it tells nothing
        self.drift_tol_m = drift_tol_m      # change of focus or height that makes the check invalid, 0.065 um of blur
        # on_charging(session): the recovery procedure (lower voltage, low vacuum, ...). Here it is only decided when to call it, at most once
        # in a hunt. It gets the session with the budget and cannot submit. Without it the hunt ends as unresolved, diagnosis "charging".
        self.on_charging, self.recovery_actions = on_charging, recovery_actions
        # Largest charge drift for an answer, half the allowed error of the task: Plan.max_drift_m.
        self.max_drift_m = 1.5 * centre_tol_m if max_drift_m is None else max_drift_m
        # Way [m] from one picture of the focus measurement at the target to the next, along the pattern. (0, 0): on the target itself. Other
        # fields are not charged yet. Then the last picture of the target has to be as sharp as the one beside it: see _as_sharp.
        self.local_step = tuple(local_step)
        self.local_check = local_check      # measure the focus at the target and before "nothing there": 4 actions, 1.5 s
        self.all_places = list(self.places)
        self.column: tuple[Any, dict, dict] | None = None        # (session, voltage and probe, stigmators) that were proven sharp
        self._reset()
        self.focus_from_wd = focus_from_wd  # tasks start 300 to 500 um out of focus; the surface lies within about 120 um of the stage
        self.same_pattern = same_pattern    # True when all tiles show the same pattern, so that their sharpness can be compared
        p = inspect.signature(self.detector.detect).parameters
        self._takes_brief = "brief" in p or any(q.kind is q.VAR_KEYWORD for q in p.values())

    def _reset(self) -> None:
        """Nothing that was learnt in one hunt is valid in the next."""
        self.optics = self.reference = None
        self.recovered, self.fault, self._before = False, "", None
        self.beside = None                  # sharpness of the pattern beside the target
        self.settings = {}                  # the stigmators of the last check
        self.places, self.walked, self.stig_trial = list(self.all_places), 0, self.first_trial

    # ------------------------------------------------------------ microscope
    def _check_optics(self, s: BudgetedSession) -> str:
        """Six to eight small pictures at align_at, as many actions. Nothing is changed for good. self.optics says how much blur is left.

        The stage is level, so the result also holds at the target as long as _holds() finds the same settings and height. This saves
        the trials there, and it is better: align_at has edges in both directions, the target often has not."""
        self.optics = self.reference = None
        if not self.places or not s.room(self.FINAL_S, self.CHECK_N + self.FINAL_N):
            return "optics not checked"
        now = s.get()
        step = 35.0
        base = {k: float(now[k]) for k in ("focus", "stigX", "stigY") if k in now}
        turn = {"srot": 0.0} if float(now.get("srot", 0.0)) else {}
        if abs(safe_wd_guard(base["focus"] - step * 1e-6) - (base["focus"] - step * 1e-6)) > 1e-9:
            return "optics not checked: too close to the stage"
        shots, state, matched, flag = [], None, True, False

        def shot(**k: float) -> Any:
            """The next picture, on a fresh field when align_step is given."""
            nonlocal state, matched, flag
            x, y = (q + self.walked * d for q, d in zip(self.places[0], self.align_step))
            self.walked += 1
            want = {"stageX": x, "stageY": y, "mag": self.check_mag, **turn, **base, **k}
            s.set(**want, res="512x384", dwell=1e-6, reduced=False)
            frame, ro = s.acquire()
            frame = native(frame, "512x384")
            fault = self._fault(frame, ro, want, math.inf)
            matched &= fault not in ("frozen", "stage", "settings")
            at = ro.get("stage") or {}
            matched &= "x" not in at or math.hypot(at["x"] - x, at["y"] - y) < self.centre_tol_m
            state = self._state(ro) if not k else state
            flag |= bool(ro.get("charging")) or charged(frame, ro)
            bad.append(charged(frame, ro))
            return frame

        def trials(size: float) -> list | None:
            """Both stigmator trials around the setting in use, or None when a control is too close to its limit."""
            dx, dy = trial_stig(angle, size)
            if max(abs(base.get("stigX", 0.0)) + abs(dx), abs(base["stigY"]) + abs(dy)) > 1.0:
                return None
            return [shot(stigX=base.get("stigX", 0.0) + q * dx, stigY=base["stigY"] + q * dy) for q in (-1, 1)]

        bad: list[bool] = []
        shots = [shot()]
        if bad[0] or not exposed(shots[0]):                      # no optical check makes sense on such a picture
            s.set(**base, **({"srot": float(now["srot"])} if turn else {}))
            self.optics = Optics(directions=0, why=CHARGING if bad[0] else EXPOSURE)
            return self._diagnosis()
        shots += [shot(focus=base["focus"] - step * 1e-6), shot(focus=base["focus"] + step * 1e-6)]
        angle, limit = pattern_angle(shots), False
        near = max(sum(edge_energy(q, 4.5)[:2]) for q in shots[1:]) <= 1.5 * sum(edge_energy(shots[0], 4.5)[:2])
        if near and "stigY" in base:                             # far from focus there is no need to look at the stigmators
            pair = trials(self.stig_trial)
            limit = pair is None
            shots += pair or []
        again = shot()
        pixel = hfw_from_mag(self.check_mag) / again.shape[1] * 1e6
        o = optics_error(shots, again, step, angle, pixel_um=pixel)
        if o.retry != 1.0 and s.room(self.FINAL_S, 3 + self.FINAL_N):
            size = min(0.9, self.stig_trial * o.retry)
            pair = trials(size)
            limit = pair is None
            if pair:
                o, self.stig_trial = optics_error(shots[:3] + pair, again, step, angle, pixel_um=pixel), size
        s.set(**base, **({"srot": float(now["srot"])} if turn else {}))
        if limit and not math.isinf(o.blur_um):
            o = Optics(directions=1, why=UNKNOWN)                # at the end of a control its effect cannot be tried on both sides
        self.optics = o if matched else Optics(directions=0, why=CHANGED)
        self.angle = angle
        if any(bad) or (self.optics.directions == 0 and self.optics.why in (CHANGED, EXPOSURE) and flag):
            self.optics = Optics(directions=0, why=CHARGING)
        if self._sharp():
            self.column = (getattr(self, "session", None), self._beam(s), {k: base[k] for k in ("stigX", "stigY") if k in base})
        self.reference, self.settings = state, {k: v for k, v in base.items() if k != "focus"}
        return f"{self._diagnosis()}, blur radius {self.optics.blur_um:.2f} um"

    def _fault(self, frame: Any, ro: dict, want: dict, drift_m: float) -> str:
        """Why this picture is no evidence, neither for nor against anything. "" when it is.

        charged, exposure: nothing to be seen. frozen: an old picture. stage, settings: not what was asked for. drift: shifted too far."""
        before, self._before = self._before, (want, frame)
        if charged(frame, ro):
            return "charged"
        if not exposed(frame):
            return "exposure"
        if (ro.get("scan") or {}).get("frozen") or (before and before[0] != want and np.array_equal(before[1], frame)):
            return "frozen"
        at = ro.get("stage") or {}
        if "x" in at and math.hypot(at["x"] - want["stageX"], at["y"] - want["stageY"]) > max(self.centre_tol_m, 0.02 * hfw_from_mag(want["mag"])):
            return "stage"
        if abs(float(ro.get("mag") or want["mag"]) / want["mag"] - 1) > 0.02:
            return "settings"
        if "focus" in want and ro.get("focus") is not None and abs(float(ro["focus"]) - want["focus"]) > 2e-6:
            return "settings"
        return "drift" if charge_drift_um(ro) * 1e-6 > drift_m else ""

    CONDITIONS = ("hv", "lowVac", "coat", "spot", "detector")

    @classmethod
    def _state(cls, ro: dict) -> dict:
        """What has to stay the same for the check to remain valid, as far as the server reports it: the focus relative to the stage
        height, voltage, vacuum, coating, probe size and detector. Each of them moves the focus, the stigmators or the brightness."""
        out = {k: ro[k] for k in cls.CONDITIONS if ro.get(k) is not None}
        if ro.get("lowVac") and ro.get("pressure"):
            out["pressure"] = float(ro["pressure"])
        wd, f = (ro.get("stage") or {}).get("wd"), ro.get("focus")
        if wd is not None and f is not None:
            out["height"] = float(wd) - float(f)
        return out

    def _holds(self, ro: dict) -> bool:
        """Does the check at the reference place still hold for this picture?"""
        now, was = self._state(ro), self.reference or {}
        near = {"height": self.drift_tol_m, "pressure": 0.1 * was.get("pressure", 0.0)}
        return all(k in now and (abs(now[k] - v) <= near[k] if k in near else now[k] == v) for k, v in was.items())

    def _recover(self, s: BudgetedSession, why: str) -> str:
        """Hand over to the recovery procedure. "" when there is none, when it already ran, or when no budget is left for it."""
        if self.on_charging is None or self.recovered or not s.room(self.FINAL_S, self.recovery_actions + self.CHECK_N + self.FINAL_N):
            return ""
        self.recovered = True
        _, n = s.used()
        s.hold = (self.FINAL_S, max(self.CHECK_N + self.FINAL_N, s.actions - n - self.recovery_actions))
        detector = s.readouts().get("detector")
        if hasattr(self.on_charging, "max_drift_um"):
            self.on_charging.max_drift_um = self.max_drift_m * 1e6
        try:
            if self.places:                                      # there are edges for certain, so a featureless picture means something
                # At the magnification of the trouble: charging grows with it, and at a lower one the procedure would see nothing to do.
                high = max(self.check_mag, float(s.get()["mag"]))
                s.set(stageX=self.places[0][0], stageY=self.places[0][1], mag=high, res="1024x768", dwell=1e-6, reduced=False)
            said = self.on_charging(s)
            if s.readouts().get("detector") != detector and not getattr(self.on_charging, "settles", False):
                s.acquire()                                      # the first picture after a change of the detector has old rows
        except (BudgetExhausted, RuntimeError, ValueError) as e:     # for example a control that is locked in this task
            said = f"stopped: {e}"
        finally:
            s.hold = (0.0, 0)
        self.optics, self.reference, self.settings = None, None, {}  # whatever it changed, the old check is void
        return f"charging recovery ({why}): {said}"

    def _diagnosis(self) -> str:
        return diagnose(self.optics, self.max_blur_um)

    def _sharp(self) -> bool:
        return self._diagnosis() == SHARP

    def _refocus(self, s: BudgetedSession) -> list[str]:
        """Plain defocus: move the focus by what was measured and check again. No calibration."""
        said = []
        for _ in range(2):
            if self._diagnosis() != DEFOCUS or not s.room(self.FINAL_S, 1 + self.CHECK_N + self.FINAL_N):
                break
            move = self.optics.focus_um if math.isfinite(self.optics.focus_um) else 70.0 * self.optics.side
            s.set(focus=safe_wd_guard(float(s.get()["focus"]) + move * 1e-6))
            said += [f"focus moved {move:+.0f} um", self._check_optics(s)]
        return said

    @staticmethod
    def _beam(s: BudgetedSession) -> dict:
        now = s.get()
        return {k: now.get(k) for k in ("hv", "spot")}

    def _reuse(self, s: BudgetedSession) -> bool:
        """Stigmators that were right earlier in this run, at this voltage and probe size, are right everywhere on the sample: sandbox
        measurements found them the same within 0.003 over 200 um. Set them again instead of a whole calibration, if they were changed."""
        if not self.column or self.column[1] != self._beam(s) or not s.room(self.FINAL_S, 1 + self.CHECK_N + self.FINAL_N):
            return False
        now = s.get()
        if all(abs(float(now[k]) - v) < 0.02 for k, v in self.column[2].items()):
            return False
        s.set(**self.column[2])
        return True

    def _prepare(self, s: BudgetedSession, mag: float, align_actions: int) -> str:
        """Find out what is wrong and do the cheapest thing that helps: nothing, move the focus, or calibrate."""
        said = []
        if self.check_first and self.places:
            said = [self._check_optics(s)]
            while len(self.places) > 1 and self._diagnosis() in (NO_SIGNAL, UNKNOWN, CHANGED) and s.room(self.FINAL_S, self.CHECK_N + self.FINAL_N):
                self.walked = 0
                self.places.pop(0)                               # this place cannot tell defocus from astigmatism
                said += ["next place", self._check_optics(s)]
            if self._diagnosis() == CHARGING:
                freed = self._recover(s, "seen at the reference place")
                if not freed:
                    return "; ".join([*said, "needs the charging recovery"])
                said += [freed, self._check_optics(s)]
            if self._diagnosis() == ASTIGMATISM and self._reuse(s):
                said += ["stigmators of before", self._check_optics(s)]
            said += self._refocus(s)
        if self._diagnosis() == CHARGING:                        # calibrating on a charged picture is useless
            return "; ".join(said)
        if not self._sharp():
            old, state, was = self.optics, (self.reference, self.settings), {k: v for k, v in s.get().items() if k in ("focus", "stigX", "stigY", "contrast", "brightness")}
            said += [self._align(s, self.align_mag or mag, align_actions), self._check_optics(s)]
            said += self._refocus(s)
            if old is not None and self.optics is not None and old.blur_um < self.optics.blur_um:
                s.set(**was)                                     # the calibrator made it worse
                self.optics, (self.reference, self.settings) = old, state
                said.append("kept the settings from before")
            if self._diagnosis() in (CHARGING, EXPOSURE):        # contrast and brightness did not help
                freed = self._recover(s, "still unusable after the calibration")
                if freed:
                    said += [freed, self._check_optics(s)]
                    said += self._refocus(s)
        return "; ".join(said)

    def _for_calibrator(self, s: BudgetedSession) -> Any:
        """The session as this calibrator needs it. The adapter is put around the budget, so its commands are counted and limited too."""
        if type(self.calibrator).__name__ not in LIVE_CALIBRATORS:
            return s
        from .live_adapter import LiveAlignmentSession
        return LiveAlignmentSession(s)

    def _align(self, s: BudgetedSession, mag: float, align_actions: int) -> str:
        """Align within the budget. If it fails or runs out, the controls from before come back."""
        if not s.room(self.FINAL_S, min(align_actions, 8) + self.FINAL_N + 1):
            return "skipped: no budget"
        before, here = s.get(), s.readouts()["stage"]
        keep = {k: before[k] for k in ("focus", "stigX", "stigY", "contrast", "brightness") if k in before}
        back = dict(stageX=here["x"], stageY=here["y"]) if self.places else {}
        _, n = s.used()
        s.hold = (self.FINAL_S, max(self.FINAL_N + 1, s.actions - n - align_actions))
        try:
            place = dict(stageX=self.places[0][0], stageY=self.places[0][1]) if self.places else {}
            s.set(mag=mag, **place)
            got = float(s.get()["mag"])
            if abs(got / mag - 1) > 0.02:                        # refused or limited: the calibrator would work with wrong steps
                raise ValueError(f"magnification is {got:.0f}, not {mag:.0f}")
            # The server's readouts() has no contrast, brightness or stigmators; without them a calibrator starts from defaults.
            r = self.calibrator.align_column(self._for_calibrator(s), init_readouts={**s.readouts(), **s.get()})
            good, why = dict(focus=safe_wd_guard(r.focus_m), stigX=r.stig_x, stigY=r.stig_y), "done"
            last = getattr(getattr(self.calibrator, "last_result", None), "status", "")
            if str(last).startswith("hold"):
                good, why = keep, f"held: {last}"
        except BudgetExhausted as e:
            good, why = keep, f"stopped: {e}"
        except Exception as e:                                   # whatever goes wrong in a calibrator must not end a scored run
            good, why = keep, f"failed: {type(e).__name__}: {e}"
        finally:
            s.hold = (0.0, 0)
        s.set(**good, **back)
        return why

    def _look(self, s: BudgetedSession, x: float, y: float, mag: float, brief: str, survey: bool = False, **more: float) -> _View:
        """One picture and what the detector says. An old picture or one of the wrong place is taken once more."""
        for attempt in (0, 1):
            want = {"stageX": x, "stageY": y, "mag": mag, **more}
            s.set(**want, res="1024x768", dwell=1e-6, reduced=False)
            frame, ro = s.acquire()
            fault = self._fault(frame, ro, want, 0.1 * hfw_from_mag(mag) if survey else self.max_drift_m)
            if fault not in ("frozen", "stage", "settings") or not s.room(self.FINAL_S / 2, 3):
                break
        extra = {"brief": brief} if self._takes_brief else {}
        c, _ = self.detector.detect(frame, mag=mag, srot_rad=_image_rotation(s, ro), **extra)
        at = ro.get("stage") or {}
        return _View(*clamp_stage(x + c.delta_stage_x_m, y + c.delta_stage_y_m), float(c.snr),
                     float(getattr(c, "approx_span_px", math.nan)), frame, self._holds(ro),
                     fault, charge_drift_um(ro), (at["x"], at["y"]) if "x" in at and "y" in at else None)

    def _near(self, v: _View, x: float, y: float, mag: float) -> bool:
        return math.hypot(v.x - x, v.y - y) < max(1.5e-6, 0.1 * hfw_from_mag(mag))

    def _local(self, v: _View) -> bool:
        return not v.span_px > self.max_span_px

    def _sized_look(self, s: BudgetedSession, x: float, y: float, mag: float, brief: str, survey: bool = False) -> tuple[_View, float]:
        """Look, and tell a large defect from no defect. Returns the view and the magnification it was taken at.

        On the blurred wires of practice track-crack the detectors returned the middle of the frame, 800 px large. Such a position is
        always centred and always found again, so it must never count. A real defect can be large too, for example a 20 um square at
        2500x. At half the magnification a real one is half as large; a picture without a defect gives about 800 px again."""
        v = self._look(s, x, y, mag, brief, survey)
        if v.fault or self._local(v) or v.snr < 0.5 * self.confirm_snr:
            return v, mag
        w = self._look(s, x, y, mag / 2, brief, survey)
        if w.fault or self._local(w) and w.span_px < 0.75 * v.span_px:
            return w, mag / 2
        return v, mag

    def _verdict(self, v: _View, x: float, y: float, mag: float) -> str:
        if v.fault:
            return "unclear"                                     # such a picture proves nothing and refutes nothing
        if not self._near(v, x, y, mag) or v.snr < 0.5 * self.confirm_snr or not self._local(v):
            return "no"
        return "yes" if v.snr >= self.confirm_snr and v.span_px >= self.min_span_px else "unclear"

    def _settings_hold(self, s: BudgetedSession) -> bool:
        """Stigmators are not in the read-outs of the server, so they are asked for once, at the end."""
        now = s.get()
        return all(abs(float(now[k]) - v) < 0.02 for k, v in self.settings.items() if k in now)

    def _local_focus(self, s: BudgetedSession, x: float, y: float, beside: bool = True) -> tuple[str, float]:
        """Is the specimen here as high as at align_at? The server need not report a local difference, so it is measured.

        Three small pictures, four actions. A difference is corrected with the focus and measured again.
        ("same" | "moved" | "unstable" | "invalid" | "not testable" | "skipped", correction in um). invalid: self.fault says what was wrong
        with a picture. Where all regions show the same pattern there are always edges, so "not testable" cannot be true and is invalid too."""
        step, total, first, k = 35.0, 0.0, None, 0
        way = self.local_step if beside else (0.0, 0.0)          # beside: on fresh fields next to it, when local_step is given
        self.fault, self.beside = "", None
        start, height = float(s.get()["focus"]), self.reference.get("height")

        def undo(said: str) -> tuple[str, float]:
            """A correction that did not prove itself is taken back."""
            s.set(focus=start)
            if height is not None:
                self.reference["height"] = height
            return said, 0.0

        for _ in range(3):
            f = float(s.get()["focus"])
            if not s.room(self.FINAL_S / 2, 4 + 3) or abs(safe_wd_guard(f - step * 1e-6) - (f - step * 1e-6)) > 1e-9:
                return undo("unstable") if total else ("skipped", 0.0)
            shots = []
            for d in (0.0, -step, step):
                k += any(way)
                want = {"stageX": x + k * way[0], "stageY": y + k * way[1], "mag": self.check_mag, "focus": f + d * 1e-6}
                s.set(**want, res="512x384", dwell=1e-6, reduced=False)
                frame, ro = s.acquire()
                frame = native(frame, "512x384")
                shots.append(frame)
                self.fault = self._fault(frame, ro, want, 0.1 * hfw_from_mag(self.check_mag))
                if self.fault:
                    return undo("invalid")
                if not d and not self._holds(ro):
                    return undo("unstable")
            pixel = hfw_from_mag(self.check_mag) / shots[0].shape[1] * 1e6
            found = focus_shift(shots, step, self.angle, self.optics, pixel)
            if found is None:
                self.fault = "no edges" if self.same_pattern else ""
                return undo("unstable" if total else "invalid" if self.same_pattern else "not testable")
            shift, energy, bend, z = found
            first = first or (energy, bend, z)
            if abs(shift) <= self.drift_tol_m * 1e6:
                if total and not focus_proven(first[0], energy, first[1], first[2], total):
                    return undo("unstable")
                s.set(focus=f)
                if any(way):
                    self.beside = edge_strength(shots[0], self.angle, pixel)
                return ("moved" if total else "same"), total
            s.set(focus=safe_wd_guard(f + shift * 1e-6))
            total += shift
            if height is not None:
                self.reference["height"] -= shift * 1e-6
        return undo("unstable")

    def _as_sharp(self, frame: Any, mag: float) -> float | None:
        """Sharpness of this picture of the target compared with the same pattern beside it, None without one.

        It notices what the measurement beside the target cannot: a target that is higher than its neighbourhood, or charged. In the
        simulation sharp pictures gave 1.04, 0.16 um more blur 0.80 and 0.20 um 0.73."""
        if self.beside is None:
            return None
        k = int(np.argmax(self.beside))
        return float(edge_strength(frame, self.angle, hfw_from_mag(mag) / frame.shape[1] * 1e6)[k] / max(self.beside[k], 1e-30))

    def _quick_final(self, s: BudgetedSession, x: float, y: float, mag: float, brief: str) -> tuple[dict, float, float]:
        """The optics were proven at align_at and not changed since: only the target has to be seen again, centred."""
        for attempt in (0, 1):
            v = self._look(s, x, y, mag, brief)
            if self._verdict(v, x, y, mag) == "no":
                return dict(seen=False, refuted=True), x, y
            off = math.hypot(v.x - x, v.y - y)
            if v.fault or off <= self.centre_tol_m or attempt:   # never follow a shifted or useless picture
                break
            x, y = v.x, v.y
        arrived = v.stage is None or math.hypot(v.stage[0] - x, v.stage[1] - y) < self.centre_tol_m
        return dict(
            seen=v.snr >= self.confirm_snr and self._local(v) and v.usable, refuted=False, large_enough=v.span_px >= self.min_span_px,
            usable=v.usable, fault=v.fault, charge_drift_um=round(v.drift_um, 2), steady=v.drift_um * 1e-6 <= self.max_drift_m,
            as_sharp_as_beside=self._as_sharp(v.frame, mag), holds=v.holds and self._settings_hold(s), centred=off <= self.centre_tol_m and arrived, focus="sharp",
            blur_um=round(self.optics.blur_um, 3),               # measured at align_at; local_focus says whether it was confirmed here
            snr=round(v.snr, 1),
            span_px=round(v.span_px, 1), offset_um=round(off * 1e6, 3),
        ), x, y

    def _final(self, s: BudgetedSession, x: float, y: float, mag: float, brief: str) -> tuple[dict, float, float]:
        """Fresh pictures of the answer. Ends with the stage on the target and the focus that was judged."""
        v = self._look(s, x, y, mag, brief)
        if self._verdict(v, x, y, mag) == "no":
            return dict(seen=False, refuted=True), x, y
        x, y = v.x, v.y
        now = s.get()
        now = {k: float(now[k]) for k in ("focus", "stigX", "stigY") if k in now}
        side, faults = {}, []
        for key, step in (("focus", 2 * self.focus_tol * self.depth_of_focus / mag), ("stigX", 2 * self.stig_tol),
                          ("stigY", 2 * self.stig_tol)):
            if key in now:
                for d in (-step, step):
                    value = safe_wd_guard(now[key] + d) if key == "focus" else max(-1.0, min(1.0, now[key] + d))
                    want = {"stageX": x, "stageY": y, "mag": mag, **now, key: value}
                    s.set(**want)
                    frame, ro = s.acquire()
                    faults += [q for q in [self._fault(frame, ro, want, self.max_drift_m)] if q]
                    side.setdefault(key, []).append(frame)
        v = self._look(s, x, y, mag, brief, **now)               # this is the picture that the checks are about
        said = {key: peak_verdict(q[0], v.frame, q[1]) for key, q in side.items()}
        focus, directions = said.get("focus", ("flat", 0))
        blurred = [key for key, q in said.items() if q[0] == "blurred"]
        off = math.hypot(v.x - x, v.y - y)
        arrived = v.stage is None or math.hypot(v.stage[0] - x, v.stage[1] - y) < self.centre_tol_m
        return dict(
            seen=self._near(v, x, y, mag) and v.snr >= self.confirm_snr and self._local(v) and v.usable, refuted=False,
            large_enough=v.span_px >= self.min_span_px, centred=off <= self.centre_tol_m and arrived,
            focus="not proven" if faults else "blurred" if blurred else focus,
            usable=v.usable, fault=v.fault or ", ".join(sorted(set(faults))), charge_drift_um=round(v.drift_um, 2),
            steady=v.drift_um * 1e-6 <= self.max_drift_m,
            edge_directions=directions, snr=round(v.snr, 1), span_px=round(v.span_px, 1), offset_um=round(off * 1e6, 3),
            better_with_other=blurred,
        ), x, y

    @staticmethod
    def _level(s: BudgetedSession) -> str:
        """All tasks start with a tilted stage and a shifted beam. Both would make every position wrong."""
        def skewed() -> dict:
            now, tilt = s.get(), (s.readouts().get("stage") or {}).get("tilt")
            return {**({"tilt": 0.0} if abs(float(tilt or 0.0)) > 1e-4 else {}),
                    **{k: 0.0 for k in ("bsX", "bsY") if abs(float(now.get(k) or 0.0)) > 1e-9}}

        wrong = skewed()
        if not wrong:
            return ""
        s.set(**wrong)
        left = skewed()
        return f"still not zero: {', '.join(left)}" if left else f"set to zero: {', '.join(wrong)}"

    # ------------------------------------------------------------- the hunt
    def find(self, session: Any, tiles: Iterable[Any], search_mag: float, zoom_mag: float | tuple[float, float],
             seconds: float = 600.0,
             actions: int = 150, align_actions: int = 60, brief: str = "") -> Found:
        """Look, zoom, realign and stop as the policy says. align_actions: the most that one alignment may use.
        zoom_mag: one value, or the (lowest, highest) allowed; then it follows from the size that the search saw.
        One of the actions is always left over: the answer counts as one."""
        self._reset()
        if self.column and self.column[0] is not session:
            self.column = None                                   # another session is another column
        self.session = session
        actions -= 1
        s, log = BudgetedSession(session, seconds, actions), []
        p = Policy(as_tiles(tiles), seconds=seconds, actions=actions, typical=self.typical_snr, focus_n=align_actions,
                   end_n=self.FINAL_N, end_s=self.FINAL_S, zoom_focused=True, look_twice=True)
        try:
            return self._hunt(s, p, log, search_mag, zoom_mag, align_actions, brief)
        except BudgetExhausted as e:
            t, n = s.used()
            log.append(dict(do="stop", why=str(e), seconds=round(t, 1), actions=n))
            c, h = p.best()
            return Found(BUDGET_EXHAUSTED, h.x if h else None, h.y if h else None, c, t, n, {}, log)

    def _hunt(self, s: BudgetedSession, p: Policy, log: list, search_mag: float, zoom_mag: Any, align_actions: int,
              brief: str) -> Found:
        def result(status: str, h: Any = None, chance: float = 0.0, checks: dict | None = None, at: Any = None) -> Found:
            t, n = s.used()
            x, y = at or ((h.x, h.y) if h else (None, None))
            return Found(status, x, y, chance, t, n, checks or {}, log)

        def note(do: str, why: str, **more: Any) -> None:
            t, n = s.used()
            log.append(dict(do=do, why=why, seconds=round(t, 1), actions=n, **more))

        skew = self._level(s)
        if skew:
            note("level", skew)
            if skew.startswith("still"):
                return result(UNRESOLVED, checks=dict(diagnosis=skew))
        wd, focus = s.readouts()["stage"].get("wd"), s.get().get("focus")
        if wd is not None and focus is not None and abs(float(focus) - float(wd)) > self.focus_from_wd and s.room(self.FINAL_S, self.FINAL_N + 1):
            s.set(focus=safe_wd_guard(float(wd)))
            note("focus", "started far from the stage height")
        note("prepare", self._prepare(s, search_mag, align_actions))
        if self.optics is not None:
            # The state of the beam is known. Calibrating again from the same place gives the same result, so searching everything twice
            # is useless. One more check is allowed when a tile is much less sharp than the others: the focus may have drifted.
            p.look_twice, p.max_focus = False, 1
        finals, fit, size, redone, last, epoch = 0, {}, {}, 0, None, 0
        open_: set = set()                                       # regions and candidates without valid evidence: nothing can be ruled out
        sharpness: dict = {}                                     # region: (number of the optics check, edge strength)
        besides: dict = {}                                       # region: edge strength beside it
        views: dict = {}                                         # region: (its picture, magnification)
        proven: set = set()                                      # regions whose focus was measured, or tried

        def zoom(h: Any) -> float:
            if id(h) in fit:
                return fit[id(h)]
            return zoom_for(size.get(h.tile, 0.0), zoom_mag) if isinstance(zoom_mag, (tuple, list)) else zoom_mag

        def blocked(v: _View) -> bool:
            """Useless because of charge: let the recovery procedure run, check the optics again and repeat this step."""
            nonlocal epoch
            freed = self._recover(s, v.fault) if v.fault in ("charged", "drift") else ""
            if freed:
                epoch += 1
                note("recover", f"{freed}; {self._prepare(s, search_mag, align_actions)}")
            return bool(freed)

        def lost(v: _View) -> bool:
            """Focus or height is not that of the check any more: check again, at most twice, and take the picture again."""
            nonlocal redone, epoch
            if v.holds or self.optics is None or redone >= 2 or not s.room(self.FINAL_S, self.CHECK_N + self.FINAL_N + 1):
                return False
            redone += 1
            epoch += 1
            note("refocus", f"focus or height has changed; {self._prepare(s, search_mag, align_actions)}")
            return True

        def strength(frame: Any, mag: float) -> float:
            return float(edge_strength(frame, self.angle, hfw_from_mag(mag) / frame.shape[1] * 1e6).sum())

        def soft_view(v: _View, mag: float) -> bool:
            """Much softer than the search pictures of the same pattern: blurred here, or charged by the pictures before."""
            best = max((q for e, q in sharpness.values() if e == epoch), default=0.0)
            return bool(best) and strength(v.frame, mag) < 0.85 * best

        def doubt() -> bool:
            """Before saying that nothing is there: were the regions in focus? If one was not, it is searched once more.

            The last region is always measured. Where all show the same pattern, so are those that looked much softer than the best one of
            the same optics check, at most three in all. Which region comes first must not decide the result."""
            if not self._sharp() or not self.local_check or last is None:
                return False
            best: dict = {}
            for e, q in sharpness.values():
                best[e] = max(best.get(e, 0.0), q)
            soft = [k for k, (e, q) in sharpness.items() if q < 0.7 * best[e]]
            for k in [*soft, *([last] if last not in soft else [])]:
                if k in proven:
                    continue                                     # measured once; whether it got sharp is asked below
                if len(proven) >= 3:
                    if k in soft:
                        open_.add(("tile", k))
                    continue
                proven.add(k)
                said, moved = self._local_focus(s, *p.tiles[k])
                if self.beside is not None:
                    besides[k] = self.beside
                if said == "same" and k in views and (self._as_sharp(*views[k]) or 1.0) < 0.85:
                    said, moved = self._local_focus(s, *p.tiles[k], beside=False)     # sharp beside it, but not here
                    if said == "same":
                        said, self.fault = "invalid", "softer than beside it"
                note("local focus", said, tile=p.tiles[k], moved_um=round(moved, 1), fault=self.fault)
                if said in ("invalid", "unstable", "skipped"):
                    open_.add(("tile", k))
                elif said == "moved":
                    if k in soft:
                        p.todo = [k]
                    else:                                        # it looked like the others, so they are probably as far off
                        p.todo, p.hits = [q for q in range(len(p.tiles)) if q == k or q not in proven], []
                    return True
            for k, there in besides.items():                     # searched again, but charged meanwhile?
                self.beside = there
                if k in views and (self._as_sharp(*views[k]) or 1.0) < 0.85:
                    open_.add(("tile", k))
            return False

        while True:
            t, n = s.used()
            a = p.next(t, s.actions - n)
            # Too blurred, too dark or too bright to say that something is not there.
            blind = bool(open_) or (self.optics is not None and not self._sharp())
            if a.do == "look":
                v, mag = self._sized_look(s, *a.tile, search_mag, brief, survey=True)
                if blocked(v) or lost(v):
                    continue
                last = p.tiles.index(a.tile)
                size[last] = v.span_px * hfw_from_mag(mag) / SPAN_REF_PX
                (open_.add if v.fault or (self.optics is not None and not v.holds) else open_.discard)(("tile", last))
                sharp = sum(edge_energy(v.frame)[:2]) if self.same_pattern and not v.fault else None
                if sharp is not None and self._sharp():
                    sharpness[last] = (epoch, strength(v.frame, mag))
                    views[last] = (v.frame, mag)
                p.saw(a.tile, [(v.x, v.y, v.snr)] if self._local(v) and not v.fault else [], sharp)
                note("look", a.why, fault=v.fault, tile=a.tile, snr=v.snr, span_px=v.span_px, sharp=sharp)
            elif a.do == "zoom":
                v, mag = self._sized_look(s, a.hit.x, a.hit.y, zoom(a.hit), brief)
                if blocked(v) or lost(v):
                    continue
                (open_.add if v.fault or (self.optics is not None and not v.holds) else open_.discard)(("hit", id(a.hit)))
                fit[id(a.hit)] = mag                             # a defect that is too large for zoom_mag is judged at a lower one
                verdict = self._verdict(v, a.hit.x, a.hit.y, mag)
                if verdict == "no" and self._sharp() and soft_view(v, mag):
                    verdict = "unclear"                          # a defect could be there and not be seen
                    open_.add(("hit", id(a.hit)))
                p.checked(a.hit, verdict, v.x, v.y)
                note("zoom", a.why, fault=v.fault, mag=mag, snr=v.snr, span_px=v.span_px, verdict=verdict)
            elif a.do == "refocus":
                epoch += 1
                note("refocus", f"{a.why}; {self._prepare(s, search_mag, align_actions)}")
                p.refocused()
            elif a.do == "stop":
                if p.todo:
                    return result(BUDGET_EXHAUSTED)
                if (not self.optics or self._sharp()) and doubt():
                    continue
                return result(UNRESOLVED if blind or open_ else NOT_FOUND, checks=dict(diagnosis=self._diagnosis()))
            else:
                h = a.hit
                if h.last == "no":
                    if not p.todo and doubt():
                        continue
                    blind = blind or bool(open_)
                    return result(BUDGET_EXHAUSTED if p.todo else UNRESOLVED if blind else REJECTED, h, a.chance,
                                  dict(diagnosis=self._diagnosis()))
                if not s.room(0.0, 2 if self._sharp() else 8):
                    return result(BUDGET_EXHAUSTED, h, a.chance)
                finals += 1
                if self._sharp() or self.optics is not None:     # known to be sharp, or known not to be: no trials at the target
                    local = self._local_focus(s, h.x, h.y) if self._sharp() and self.local_check else ("off", 0.0)
                    why = self.fault if local[0] == "invalid" else ""
                    freed = self._recover(s, why) if why in ("charged", "drift") else ""
                    if freed:
                        epoch += 1
                        note("recover", f"{freed}; {self._prepare(s, search_mag, align_actions)}")
                        continue
                    checks, x, y = self._quick_final(s, h.x, h.y, zoom(h), brief)
                    if (checks.get("as_sharp_as_beside") or 1.0) < 0.85 and s.room(self.FINAL_S / 2, 4 + 3):
                        moved = local[1]
                        local = self._local_focus(s, x, y, beside=False)
                        if local[0] == "moved":                  # the target alone is higher or lower
                            checks, x, y = self._quick_final(s, x, y, zoom(h), brief)
                            local = ("moved", moved + local[1])
                        else:
                            local = ("invalid", moved)
                            why = self.fault or "softer than beside it"
                    checks["local_focus"], checks["focus_moved_um"] = local[0], round(local[1], 1)
                    checks["local_fault"] = why
                    # Without local evidence only a surface without edges may rely on the check at align_at.
                    proof = local[0] in ("same", "moved", "off") or (local[0] in ("not testable", "skipped") and not self.same_pattern)
                    beside = checks.get("as_sharp_as_beside")
                    proof &= beside is None or beside >= 0.85    # _local_focus(beside=False) has cleared it: measured here instead
                    if not proof:
                        open_.add(("hit", id(h)))
                        blind = True
                    if not checks["refuted"] and checks["fault"] in ("charged", "drift"):
                        freed = self._recover(s, checks["fault"])
                        if freed:
                            epoch += 1
                            note("recover", f"{freed}; {self._prepare(s, search_mag, align_actions)}")
                            continue
                    if not checks["refuted"] and not checks["holds"] and redone < 2 and s.room(self.FINAL_S, self.CHECK_N + self.FINAL_N + 1):
                        redone += 1
                        epoch += 1
                        note("refocus", f"focus or height has changed; {self._prepare(s, search_mag, align_actions)}")
                        continue
                    if not checks["refuted"] and not (self._sharp() and checks["holds"] and proof):
                        checks["focus"] = "blurred"
                    checks["diagnosis"] = self._diagnosis()
                else:
                    checks, x, y = self._final(s, h.x, h.y, zoom(h), brief)
                checks["trusted"] = self.trusted
                note("final", a.why, **checks)
                again = finals < 3 and s.room(self.FINAL_S, self.FINAL_N)
                if checks["refuted"]:
                    p.checked(h, "no")
                    if again:
                        continue                                 # not there in a fresh picture: go on searching
                    return result(UNRESOLVED if blind else REJECTED, h, p.best()[0], checks)
                h.x, h.y = x, y
                good = checks.get("steady", True) and checks["seen"] and checks["large_enough"] and checks["centred"]
                if good and checks["focus"] == "blurred" and self.optics is None and again and s.room(self.FINAL_S, align_actions + self.FINAL_N + 2):
                    note("refocus", f"the answer is out of focus; {self._prepare(s, search_mag, align_actions)}")
                    continue
                ok = good and checks["focus"] == "sharp" and a.sure and self.trusted
                return result(VERIFIED if ok else UNRESOLVED if not checks.get("usable", True) else UNCERTAIN, h, a.chance, checks)
