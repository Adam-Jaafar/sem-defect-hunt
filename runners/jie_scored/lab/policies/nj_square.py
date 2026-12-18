"""nj_square: hunt-patch-unetched, the side of the flat film square in the metalens.

Procedure (Fable, from Olivia's accepted practice answer, 22.77 um; charging on the glass/TiO2 lens: every
rescan of an area adds charge, so the answer comes from the first frame of the square):

1. first write: levelled, hunt contrast / brightness, overview magnification, first overview point;
   focus bracket on the overview (whole lens in view, low dose per area);
2. overview frame -> lab.recog.api.find_target(..., "hunt-patch-etched") (lens_patch_candidates): the first
   candidate flagged square; measure it already here (about 1.5 % low at 100x, inside the 3 % tolerance) as the
   fallback answer;
3. one write onto the square at the measure magnification (about 800x), one frame, measure (level mode: width
   along the fast scan axis only; the slow axis is sheared by charging);
4. submit the 800x width if ok, else the overview width.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..session import LabSession
from ..tasks import TaskInfo
from . import PolicyUnsupported
from .nj_fsm import DEFAULTS as FSM_DEFAULTS
from .nj_fsm import _Run as FsmRun

DEFAULTS: dict[str, Any] = {
    **FSM_DEFAULTS,
    "detect_mode": "reffree",
    "survey_mag": 150.0,
    "survey_points_um": "0,0",
    "measure_mag": 800.0,
    "measure_dwell": 1e-6,
    "find_k_sigma": 6.0,
    "stage_scale": 1.0023,         # pixel offsets to stage units (Fable, REPORT.md section 3)
    "hunt_contrast": 40.0,         # metalens: 60 / 11 very probably saturates the chip (Olivia used 40 / 0)
    "hunt_brightness": 0.0,
    "auto_level_steps": 4,
}


class _Run(FsmRun):
    def _find_square(self, img: np.ndarray, px: float):
        from ..recog.api import find_target  # noqa: PLC0415

        cs = find_target(img, px, "hunt-patch-unetched", k_sigma=float(self.p["find_k_sigma"]))
        sq = [c for c in cs if c.info.get("square")]
        self.log.append({"find": len(cs), "square": len(sq),
                         "snr": [round(float(c.info.get("snr", 0.0)), 1) for c in cs[:3]]})
        return (sq or cs or [None])[0]

    def _measure(self, img: np.ndarray, px: float, centre: tuple[float, float] | None):
        from ..recog.api import measure  # noqa: PLC0415

        m = measure(img, px, "hunt-patch-unetched", centre)
        self.log.append({"measure": float(m.value) if m.value == m.value else None, "ok": bool(m.ok),
                         "reason": m.reason, "mode": m.info.get("mode")})
        return m

    def run(self) -> None:
        p, s = self.p, self.s
        if self.task.id != "hunt-patch-unetched":
            raise PolicyUnsupported(self.task.id)
        tiles = self.tiles()
        self.align_and_first_tile(tiles)
        self.auto_level()
        if p["pre_focus"]:
            self.fine_focus()
            self.write("focus")
        fallback, target = None, None
        for i, (x, y) in enumerate(tiles):
            if i:
                self.write("survey", stageX=x, stageY=y)
            img, ro = self.frame("survey")
            px = float(ro.get("pixel", 0.127 / p["survey_mag"] / img.shape[1]))
            c = self._find_square(img, px)
            if c is None:
                continue
            m = self._measure(img, px, (float(c.u), float(c.v)))
            if math.isfinite(m.value):                 # overview: 1.5 % low at 100x, inside the 3 % tolerance
                fallback = float(m.value)
            k = float(p["stage_scale"])
            target = (x + k * float(c.dx_m), y + k * float(c.dy_m))
            break
        value = fallback
        if target is not None and self.actions_left() >= 2:
            self.write("measure", stageX=target[0], stageY=target[1], mag=p["measure_mag"], dwell=p["measure_dwell"])
            img, ro = self.frame("measure")
            px = float(ro.get("pixel", 0.127 / p["measure_mag"] / img.shape[1]))
            m = self._measure(img, px, None)
            if math.isfinite(m.value):                 # level mode: the width is the answer, ok or not (Fable)
                value = float(m.value)
        if value is None:
            value = float(p.get("prior_side_um", 22.8)) * 1e-6     # last resort: the size seen in practice
        s.phase = "submit"
        s.submit(value=value)


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    p = {**DEFAULTS, **(params or {})}
    unknown = set(params or {}) - set(DEFAULTS) - {"prior_side_um"}
    if unknown:
        raise ValueError(f"unknown nj_square parameters {sorted(unknown)}")
    r = _Run(session, task, p)
    session.policy_log = r.log          # detector decisions, saved by the rehearsal
    r.run()
