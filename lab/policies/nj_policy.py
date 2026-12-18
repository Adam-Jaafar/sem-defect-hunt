"""nj_policy: Jie's decision rules drive the nj_fsm steps.

``lab.ext.jie_decision.Policy`` (Jie, jie-hackathon3 ea08752, unchanged) chooses the next step: look at the next
tile, zoom onto a candidate, refocus, answer or stop. The steps are the nj_fsm ones:

- look:    survey frame at the survey magnification + detector (golden reference or grating); every
           candidate of the frame is reported with its score (noise standard deviations);
- zoom:    stepwise zoom with re-centring on the survey candidate, focus and stigmator (first zoom only:
           the specimen is level, so the optimum does not change between candidates), the focused frame,
           relocation in it. Verdict: grating mode measures the candidate again at the verify magnification;
           golden mode has no detector at that magnification, so the verdict follows the survey score;
- refocus: focus bracket at the survey magnification;
- answer:  submit the hit (moving onto it first if it was never zoomed); stop: submit the best guess anyway,
           because a wrong answer scores no less than none.

Purpose: compare Jie's rules with the fixed nj_fsm order on the same steps, and set typical / power from
our detector scale.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..ext.jie_decision import Policy
from ..session import LabSession, RunOver
from ..tasks import TaskInfo
from . import PolicyUnsupported
from .nj_fsm import DEFAULTS as FSM_DEFAULTS
from .nj_fsm import LOCATE
from .nj_fsm import _Run as FsmRun

DEFAULTS: dict[str, Any] = {
    **FSM_DEFAULTS,
    "detect_mode": "golden",
    "typical_snr": 15.0,           # Policy.typical: score at which a hit weighs as much as all unseen tiles
    "power": 4.5,                  # Policy.power
    "sure_at": 0.97,               # Policy.sure_at
    "confirm_snr": 8.0,            # grating verdict at the verify magnification: yes above, no below half
    "hits_per_frame": 3,           # candidates of one survey frame passed to the policy
    "max_steps": 200,
}


class _Run(FsmRun):
    def __init__(self, session: LabSession, task: TaskInfo, p: dict[str, Any]) -> None:
        super().__init__(session, task, p)
        self.refs: list[tuple[float, float, dict[str, Any]]] = []   # (x, y, survey reference) per reported hit
        self.at: tuple[float, float] | None = None                  # position of the last focused verify frame
        self.zoom_done = False
        self.trace: list[dict[str, Any]] = []

    # ---------------------------------------------------------------- steps
    def look(self, tile: tuple[float, float], first: bool) -> list[tuple[float, float, float]]:
        from ..recog.core import stage_delta  # noqa: PLC0415

        p = self.p
        x, y = tile
        if not first:
            self.write("survey", stageX=x, stageY=y, mag=p["survey_mag"], res=p["survey_res"], dwell=p["survey_dwell"])
        img, ro = self.frame("survey")
        px = float(ro.get("pixel", 0.127 / p["survey_mag"] / img.shape[1]))
        h = self.detect(img, p["survey_mag"], x, y, pixel=px)
        ref = {"img": img, "pixel": px, "xy": (x, y), "uv": (float(h.u), float(h.v))}
        hits = []
        if h.snr > 0:
            hits.append((x + h.delta_stage_x_m, y + h.delta_stage_y_m, float(h.snr)))
        for o in (getattr(h, "others", None) or [])[: int(p["hits_per_frame"]) - 1]:
            dx, dy = stage_delta(float(o["u"]), float(o["v"]), px)
            hits.append((x + dx, y + dy, float(o.get("peak", 0.0))))
        for hx, hy, _ in hits:
            self.refs.append((hx, hy, {**ref, "uv": self._uv(ref, hx, hy)}))
        return hits

    @staticmethod
    def _uv(ref: dict[str, Any], hx: float, hy: float) -> tuple[float, float]:
        from ..recog.core import CENTRE_U, CENTRE_V  # noqa: PLC0415

        x, y = ref["xy"]
        return (CENTRE_U - (hx - x) / ref["pixel"], CENTRE_V - (hy - y) / ref["pixel"])

    def _ref_of(self, x: float, y: float) -> dict[str, Any] | None:
        if not self.refs:
            return None
        hx, hy, ref = min(self.refs, key=lambda r: math.hypot(r[0] - x, r[1] - y))
        return ref if math.hypot(hx - x, hy - y) < 3e-6 else None

    def zoom(self, x: float, y: float, survey_snr: float) -> tuple[str, float, float]:
        p = self.p
        vm = self.verify_mag()
        cx, cy, zref = self.zoom_onto({"x": x, "y": y, "ref": self._ref_of(x, y)}, vm)
        self.pending.update(stageX=cx, stageY=cy)
        if not self.zoom_done:
            self.fine_focus()
            self.focused = True
            self.stig()
            self.zoom_done = True
        self.write("verify")
        vimg, vro = self.frame("verify")
        if zref is not None:
            cx, cy = self.relocate(vimg, vro, (cx, cy), zref)
        self.at = (cx, cy)
        if self.mode == "reffree":
            px = float(vro.get("pixel", 0.127 / vm / vimg.shape[1]))
            c = self.detect(vimg, vm, cx, cy, pixel=px)
            near = math.hypot(c.delta_stage_x_m, c.delta_stage_y_m) < max(1.5e-6, 0.15 * 0.127 / vm)
            if near and c.snr >= p["confirm_snr"]:
                return "yes", cx, cy
            return ("no" if not near or c.snr < 0.5 * p["confirm_snr"] else "unclear"), cx, cy
        return ("yes" if survey_snr >= p["golden_min_snr"] else "unclear"), cx, cy

    def go_and_submit(self, x: float, y: float) -> None:
        s = self.s
        if self.at is None or math.hypot(self.at[0] - x, self.at[1] - y) > 0.25 * self.tol:
            if self.actions_left() >= 1:
                try:
                    self.write("verify", stageX=x, stageY=y, mag=self.verify_mag(), res=self.p["verify_res"],
                               dwell=self.p["verify_dwell"])
                except RunOver:
                    raise
        s.phase = "submit"
        s.submit(x=x, y=y)

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        p = self.p
        if self.task.id not in LOCATE:
            raise PolicyUnsupported(self.task.id)
        tiles = self.tiles()
        self.align_and_first_tile(tiles)
        if p["pre_focus"]:
            self.fine_focus()
            self.focused = True
            self.write("focus")
        n_focus = int(p["fine_focus_points"]) * int(p["fine_focus_rounds"]) + 2 * int(p["stig_points"]) + 1
        steps = max(1, int(math.ceil(math.log(max(self.verify_mag() / p["survey_mag"], 1.0001))
                                     / math.log(p["zoom_step_max"]))))
        pol = Policy([tuple(t) for t in tiles], seconds=self.time_left() + self.s.t,
                     actions=int(self.task.action_budget), typical=p["typical_snr"], power=p["power"],
                     sure_at=p["sure_at"], merge=max(1.0e-6, 0.5 * self.tol), zoom_n=steps + 1, focus_n=n_focus,
                     end_n=int(p["reserve_actions"]) + 1, zoom_focused=False)
        first, best = True, None
        for _ in range(int(p["max_steps"])):
            a = pol.next(self.s.t, self.actions_left())
            self.trace.append({"do": a.do, "why": a.why, "t": round(self.s.t, 1), "actions": self.s.actions})
            if a.do == "look":
                hits = self.look(a.tile, first)
                first = False
                pol.saw(a.tile, hits)
            elif a.do == "zoom":
                verdict, x, y = self.zoom(a.hit.x, a.hit.y, a.hit.score)
                pol.checked(a.hit, verdict, x, y)
            elif a.do == "refocus":
                self.fine_focus()
                self.write("focus")
                pol.refocused()
            elif a.do == "answer":
                return self.go_and_submit(a.hit.x, a.hit.y)
            else:
                break
            best = pol.best()[1] or best
        if best is not None:
            return self.go_and_submit(best.x, best.y)
        x, y = float(self.c["stageX"]), float(self.c["stageY"])
        self.s.phase = "submit"
        self.s.submit(x=x, y=y)


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    p = {**DEFAULTS, **(params or {})}
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown nj_policy parameters {sorted(unknown)}")
    _Run(session, task, p).run()
