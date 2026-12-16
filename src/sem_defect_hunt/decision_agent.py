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
from typing import Any, Iterable

from .agent import _image_rotation
from .alignment import ColumnCalibrator
from .decision import Policy
from .decision_checks import edge_energy, peak_verdict
from .detector import DefectDetector
from .kinematics import clamp_stage, hfw_from_mag, safe_wd_guard

VERIFIED = "verified"                       # seen again in a fresh, centred, focused picture
UNCERTAIN = "uncertain"                     # a candidate, but at least one check failed: see Found.checks
REJECTED = "rejected"                       # every candidate was refuted by a closer look
NOT_FOUND = "not_found"                     # no candidate at all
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
    stage: tuple[float, float] | None       # where the server says the stage is


class DecisionAgent:
    FINAL_N = 10                            # actions kept for the last checks: 1 look, 6 trial settings, 1 last look, 2 spare
    FINAL_S = 20.0

    def __init__(
        self,
        calibrator: Any = None,
        detector: Any = None,
        confirm_snr: float = 8.0,
        typical_snr: float = 15.0,
        align_at: tuple[float, float] | None = None,
        min_span_px: float = 15.0,
        max_span_px: float = 400.0,
        centre_tol_m: float = 0.3e-6,
        depth_of_focus: float = 24.3e-3,
        same_pattern: bool = False,
        focus_tol: float = 3.5,
        stig_tol: float = 0.05,
    ) -> None:
        self.calibrator = calibrator or ColumnCalibrator()
        self.detector = detector or DefectDetector()
        self.confirm_snr = confirm_snr      # both depend on the detector's scale and have to be set with practice runs
        self.typical_snr = typical_snr
        self.align_at = align_at            # a place with edges in BOTH directions, never the defect: scanning darkens it
        self.min_span_px = min_span_px      # the server wants at least 15 px
        self.max_span_px = max_span_px      # from this size on, a second look at half the magnification decides: see _sized_look
        self.centre_tol_m = centre_tol_m
        self.depth_of_focus = depth_of_focus  # depth of focus [m] times magnification (panel: 12 um at 2000x)
        # Largest error that still counts as sharp. The last check tries twice this distance on both sides: one side only wins when
        # the error is larger than the tolerance. 3.5 depths of focus are 21 um at 4000x, a blur radius of 0.11 um.
        self.focus_tol = focus_tol
        self.stig_tol = stig_tol            # in stigmator units; their strength on the server has not been measured
        self.same_pattern = same_pattern    # True when all tiles show the same pattern, so that their sharpness can be compared
        p = inspect.signature(self.detector.detect).parameters
        self._takes_brief = "brief" in p or any(q.kind is q.VAR_KEYWORD for q in p.values())

    # ------------------------------------------------------------ microscope
    def _align(self, s: BudgetedSession, mag: float, align_actions: int) -> str:
        """Align within the budget. If it fails or runs out, the controls from before come back."""
        if not s.room(self.FINAL_S, min(align_actions, 8) + self.FINAL_N + 1):
            return "skipped: no budget"
        before, here = s.get(), s.readouts()["stage"]
        keep = {k: before[k] for k in ("focus", "stigX", "stigY", "contrast", "brightness") if k in before}
        back = dict(stageX=here["x"], stageY=here["y"]) if self.align_at is not None else {}
        _, n = s.used()
        s.hold = (self.FINAL_S, max(self.FINAL_N + 1, s.actions - n - align_actions))
        try:
            if self.align_at is not None:
                s.set(stageX=self.align_at[0], stageY=self.align_at[1], mag=mag)
            # The server's readouts() has no contrast, brightness or stigmators; without them a calibrator starts from defaults.
            r = self.calibrator.align_column(s, init_readouts={**s.readouts(), **s.get()})
            good, why = dict(focus=safe_wd_guard(r.focus_m), stigX=r.stig_x, stigY=r.stig_y), "done"
            last = getattr(getattr(self.calibrator, "last_result", None), "status", "")
            if str(last).startswith("hold"):
                good, why = keep, f"held: {last}"
        except BudgetExhausted as e:
            good, why = keep, f"stopped: {e}"
        except ValueError as e:
            good, why = keep, f"failed: {e}"
        finally:
            s.hold = (0.0, 0)
        s.set(**good, **back)
        return why

    def _look(self, s: BudgetedSession, x: float, y: float, mag: float, brief: str, **more: float) -> _View:
        s.set(stageX=x, stageY=y, mag=mag, res="1024x768", dwell=1e-6, reduced=False, **more)
        frame, ro = s.acquire()
        extra = {"brief": brief} if self._takes_brief else {}
        c, _ = self.detector.detect(frame, mag=mag, srot_rad=_image_rotation(s, ro), **extra)
        at = ro.get("stage") or {}
        return _View(*clamp_stage(x + c.delta_stage_x_m, y + c.delta_stage_y_m), float(c.snr),
                     float(getattr(c, "approx_span_px", math.nan)), frame, (at["x"], at["y"]) if "x" in at and "y" in at else None)

    def _near(self, v: _View, x: float, y: float, mag: float) -> bool:
        return math.hypot(v.x - x, v.y - y) < max(1.5e-6, 0.1 * hfw_from_mag(mag))

    def _local(self, v: _View) -> bool:
        return not v.span_px > self.max_span_px

    def _sized_look(self, s: BudgetedSession, x: float, y: float, mag: float, brief: str) -> tuple[_View, float]:
        """Look, and tell a large defect from no defect. Returns the view and the magnification it was taken at.

        On the blurred wires of practice track-crack the detectors returned the middle of the frame, 800 px large. Such a position is
        always centred and always found again, so it must never count. A real defect can be large too, for example a 20 um square at
        2500x. At half the magnification a real one is half as large; a picture without a defect gives about 800 px again."""
        v = self._look(s, x, y, mag, brief)
        if self._local(v) or v.snr < 0.5 * self.confirm_snr:
            return v, mag
        w = self._look(s, x, y, mag / 2, brief)
        if self._local(w) and w.span_px < 0.75 * v.span_px:
            return w, mag / 2
        return v, mag

    def _verdict(self, v: _View, x: float, y: float, mag: float) -> str:
        if not self._near(v, x, y, mag) or v.snr < 0.5 * self.confirm_snr or not self._local(v):
            return "no"
        return "yes" if v.snr >= self.confirm_snr and v.span_px >= self.min_span_px else "unclear"

    def _final(self, s: BudgetedSession, x: float, y: float, mag: float, brief: str) -> tuple[dict, float, float]:
        """Fresh pictures of the answer. Ends with the stage on the target and the focus that was judged."""
        v = self._look(s, x, y, mag, brief)
        if self._verdict(v, x, y, mag) == "no":
            return dict(seen=False, refuted=True), x, y
        x, y = v.x, v.y
        now = s.get()
        now = {k: float(now[k]) for k in ("focus", "stigX", "stigY") if k in now}
        side = {}
        for key, step in (("focus", 2 * self.focus_tol * self.depth_of_focus / mag), ("stigX", 2 * self.stig_tol),
                          ("stigY", 2 * self.stig_tol)):
            if key in now:
                for d in (-step, step):
                    value = safe_wd_guard(now[key] + d) if key == "focus" else max(-1.0, min(1.0, now[key] + d))
                    s.set(stageX=x, stageY=y, **{**now, key: value})
                    side.setdefault(key, []).append(s.acquire()[0])
        v = self._look(s, x, y, mag, brief, **now)               # this is the picture that the checks are about
        said = {key: peak_verdict(q[0], v.frame, q[1]) for key, q in side.items()}
        focus, directions = said.get("focus", ("flat", 0))
        blurred = [key for key, q in said.items() if q[0] == "blurred"]
        off = math.hypot(v.x - x, v.y - y)
        arrived = v.stage is None or math.hypot(v.stage[0] - x, v.stage[1] - y) < self.centre_tol_m
        return dict(
            seen=self._near(v, x, y, mag) and v.snr >= self.confirm_snr and self._local(v), refuted=False,
            large_enough=v.span_px >= self.min_span_px, centred=off <= self.centre_tol_m and arrived,
            focus="blurred" if blurred else focus,
            edge_directions=directions, snr=round(v.snr, 1), span_px=round(v.span_px, 1), offset_um=round(off * 1e6, 3),
            better_with_other=blurred,
        ), x, y

    # ------------------------------------------------------------- the hunt
    def find(self, session: Any, tiles: Iterable[Any], search_mag: float, zoom_mag: float, seconds: float = 600.0,
             actions: int = 150, align_actions: int = 60, brief: str = "") -> Found:
        """Look, zoom, realign and stop as the policy says. align_actions: the most that one alignment may use."""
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

    def _hunt(self, s: BudgetedSession, p: Policy, log: list, search_mag: float, zoom_mag: float, align_actions: int,
              brief: str) -> Found:
        def result(status: str, h: Any = None, chance: float = 0.0, checks: dict | None = None, at: Any = None) -> Found:
            t, n = s.used()
            x, y = at or ((h.x, h.y) if h else (None, None))
            return Found(status, x, y, chance, t, n, checks or {}, log)

        def note(do: str, why: str, **more: Any) -> None:
            t, n = s.used()
            log.append(dict(do=do, why=why, seconds=round(t, 1), actions=n, **more))

        note("align", self._align(s, search_mag, align_actions))
        finals, fit = 0, {}
        while True:
            t, n = s.used()
            a = p.next(t, s.actions - n)
            if a.do == "look":
                v, _ = self._sized_look(s, *a.tile, search_mag, brief)
                sharp = sum(edge_energy(v.frame)[:2]) if self.same_pattern else None
                p.saw(a.tile, [(v.x, v.y, v.snr)] if self._local(v) else [], sharp)
                note("look", a.why, tile=a.tile, snr=v.snr, span_px=v.span_px, sharp=sharp)
            elif a.do == "zoom":
                v, mag = self._sized_look(s, a.hit.x, a.hit.y, fit.get(id(a.hit), zoom_mag), brief)
                fit[id(a.hit)] = mag                             # a defect that is too large for zoom_mag is judged at a lower one
                verdict = self._verdict(v, a.hit.x, a.hit.y, mag)
                p.checked(a.hit, verdict, v.x, v.y)
                note("zoom", a.why, mag=mag, snr=v.snr, span_px=v.span_px, verdict=verdict)
            elif a.do == "refocus":
                note("refocus", f"{a.why}; {self._align(s, search_mag, align_actions)}")
                p.refocused()
            elif a.do == "stop":
                return result(BUDGET_EXHAUSTED if p.todo else NOT_FOUND)
            else:
                h = a.hit
                if h.last == "no":
                    return result(BUDGET_EXHAUSTED if p.todo else REJECTED, h, a.chance)
                if not s.room(0.0, 8):
                    return result(BUDGET_EXHAUSTED, h, a.chance)
                finals += 1
                checks, x, y = self._final(s, h.x, h.y, fit.get(id(h), zoom_mag), brief)
                note("final", a.why, **checks)
                again = finals < 3 and s.room(self.FINAL_S, self.FINAL_N)
                if checks["refuted"]:
                    p.checked(h, "no")
                    if again:
                        continue                                 # not there in a fresh picture: go on searching
                    return result(REJECTED, h, p.best()[0], checks)
                h.x, h.y = x, y
                good = checks["seen"] and checks["large_enough"] and checks["centred"]
                if good and checks["focus"] == "blurred" and again and s.room(self.FINAL_S, align_actions + self.FINAL_N + 2):
                    note("refocus", f"the answer is out of focus; {self._align(s, search_mag, align_actions)}")
                    continue
                ok = good and checks["focus"] == "sharp" and a.sure
                return result(VERIFIED if ok else UNCERTAIN, h, a.chance, checks)
