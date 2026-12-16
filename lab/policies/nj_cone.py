"""nj_cone: hunt-cone-angle, the sidewall angle of the pillars in the test area beside the metalens.

Procedure (helper, public simulator engine frames, 2026-12-16; the estimator is lab.recog.cone.cone_angle):

1. first write: srot against the stage rotation, tilt 0 (the hunt starts at 0.41 rad), the overview
   magnification on the lens, focus prior wd + focus_offset_um (metalens: -83 to -85 um, request 05),
   levelling by the fixed rule, a focus bracket on the overview;
2. overview frame -> lab.recog.lens.find_test_area: the square lattice beside the lens (about 60 um side);
3. focus bracket at focus_mag, then a finer one and the stigmator brackets at measure_mag (60000x), every
   frame on a fresh field of the lattice (focus_walk_fields; the lattice is the same everywhere, and charging
   builds up on a re-exposed field);
4. measure_frames frames at measure_mag on fresh fields, cone_angle on each, the median of the ok values;
5. submit the median; nothing measured: the prior angle (a wrong answer scores 0, like no answer).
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
    "survey_mag": 150.0,           # the whole lens and the test area in one frame (request 05)
    "survey_points_um": "0,0",
    "focus_offset_um": -84.0,      # metalens request 05: -82.8 / -83.0 / -84.7 um
    "hunt_contrast": 40.0,
    "hunt_brightness": 0.0,
    "auto_level_steps": 4,
    "pre_focus": True,
    "stage_scale": 1.0023,
    "focus_mag": 20000.0,          # coarse focus on the lattice
    "focus_step_um": 2.0,          # 1 um of defocus blurs by about 5 nm (sandbox focus series, 15 December)
    "measure_mag": 60000.0,        # 2.07 nm pixel at 1024 px: 2-40 pillars, sidewall band 52-116 nm
    "measure_step_um": 0.4,        # helper: 0.8 um looks coarse at a 2 nm pixel
    "measure_res": "1024x768",
    "measure_dwell": 1e-6,
    "measure_frames": 3,
    "focus_walk_fields": 1.0,
    "area_margin_um": 3.0,         # keep the walk this far inside the test area (60 um side: 14 fine frames fit)
    "detector": "bse",             # engine: the secondary electron frame at 30000x on the lattice saturates and
                                   # charges white over 2/3 of the frame; backscattered frames are clean
    "detector_name": "bse",
    "prior_angle_rad": 0.122,      # 7 degrees, the middle of the 4-10 degree range: a last-resort guess
}


class _Run(FsmRun):
    def _find_area(self, img: np.ndarray, px: float):
        from ..recog.lens import find_test_area  # noqa: PLC0415

        c = find_test_area(img, px)
        self.log.append({"test_area": None if c is None else {
            "side_um": round(float(c.info.get("side_m", 0.0)) * 1e6, 1), "snr": round(float(c.info.get("snr", 0.0)), 1),
            "r_um": round(float(c.info.get("r_m", 0.0)) * 1e6, 1)}})
        return c

    def _measure(self, img: np.ndarray, px: float):
        from ..recog.cone import cone_angle  # noqa: PLC0415

        m = cone_angle(img, px, str(self.c.get("detector") or self.p["detector_name"]))
        self.log.append({"cone_rad": float(m.value) if m.value == m.value else None, "ok": bool(m.ok), "reason": m.reason})
        return m

    def run(self) -> None:
        p, s = self.p, self.s
        if self.task.id != "hunt-cone-angle":
            raise PolicyUnsupported(self.task.id)
        tiles = self.tiles()
        self.align_and_first_tile(tiles)
        self.auto_level()
        if p["pre_focus"]:
            self.fine_focus()
            self.write("focus")
        img, ro = self.frame("survey")
        px = float(ro.get("pixel", 0.127 / p["survey_mag"] / img.shape[1]))
        st = ro.get("stage") or {}
        x0, y0 = float(st.get("x", tiles[0][0])), float(st.get("y", tiles[0][1]))
        c = self._find_area(img, px)
        value = None
        if c is not None:
            k = float(p["stage_scale"])
            tx, ty = x0 + k * float(c.dx_m), y0 + k * float(c.dy_m)
            half = max(0.5 * float(c.info.get("side_m", 60e-6)) - p["area_margin_um"] * 1e-6, 2e-6)
            p["candidate_boxes_um"] = f"{(tx - half) * 1e6:.2f},{(tx + half) * 1e6:.2f},{(ty - half) * 1e6:.2f},{(ty + half) * 1e6:.2f}"
            value = self.measure_area(tx, ty)
        if value is None:
            value = float(p["prior_angle_rad"])
            self.log.append({"answer": "prior"})
        s.phase = "submit"
        s.submit(value=value)

    def measure_area(self, tx: float, ty: float) -> float | None:
        p = self.p
        for mag, step in ((p["focus_mag"], p["focus_step_um"]), (p["measure_mag"], p["measure_step_um"])):
            if self.actions_left() <= p["reserve_actions"] + int(p["fine_focus_points"]) + int(p["measure_frames"]) + 1:
                break
            self.pending.update(stageX=tx, stageY=ty, mag=float(mag))
            if mag == p["measure_mag"]:
                self.pending.update(res=p["measure_res"], dwell=p["measure_dwell"])
            # the coarse walk goes up from the centre, the fine one down from just below it: no measure_mag
            # frame lands on a field that a focus_mag frame has dosed
            h_coarse, h = 0.75 * 0.127 / float(p["focus_mag"]), 0.75 * 0.127 / float(mag)
            fine = mag == p["measure_mag"]
            y_start = ty - 0.5 * (h_coarse + h) - 0.2e-6 if fine else ty
            self._start_walk(tx, y_start, float(mag), box_xy=(tx, ty))
            if self.walk:
                self.walk["dy"] = -abs(self.walk["dy"]) if fine else abs(self.walk["dy"])
            saved = p["fine_focus_step_um"], p["fine_focus_rounds"]
            p["fine_focus_step_um"], p["fine_focus_rounds"] = float(step), 1
            self.fine_focus()
            p["fine_focus_step_um"], p["fine_focus_rounds"] = saved
            if mag == p["measure_mag"]:
                self.stig()
        vals = []
        for _ in range(int(p["measure_frames"])):
            if self.actions_left() <= p["reserve_actions"]:
                break
            self.write("measure", **self._walk_next())
            img, ro = self.frame("measure")
            px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", p["measure_mag"])) / img.shape[1]))
            try:
                m = self._measure(img, px)
            except ImportError:
                self.log.append({"cone": "estimator missing"})
                return None
            if m.ok and math.isfinite(m.value):
                vals.append(float(m.value))
        self.walk = None
        return float(np.median(vals)) if vals else None


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown nj_cone parameters {sorted(unknown)}")
    r = _Run(session, task, {**DEFAULTS, **(params or {})})
    session.policy_log = r.log
    r.run()
