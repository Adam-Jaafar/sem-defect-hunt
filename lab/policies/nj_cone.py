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
    "pre_focus": False,            # metalens s7 rehearsal: the 150x bracket on the lens overview follows the charging
                                   # (0.181 -> 0.151 frame by frame) and moved focus 80 um off; the prior (request 05:
                                   # wd - 83 to 85 um) is good to a few um, which the 20000x bracket covers
    "stage_scale": 1.0023,
    "hunt_hv": 5500,               # calibration settings of cone_angle (helper, engine): the slope shading depends
    "hunt_spot": 5,                # on the beam voltage, so measure at 5.5 kV / spot 5, not the hunt's 6.5 kV / 6
    "coarse_mag": 5000.0,          # 25 nm pixel: the lattice is drawn below 40 nm; focus scored by lattice contrast
    "coarse_step_um": 15.0,        # 9 points, +-60 um: the sandbox focus was >= 15 um from wd - 84 at wd 0.0114
    "coarse_points": 9,
    "fine_step_um": 2.0,           # 9 points, +-8 um at measure_mag around the best coarse focus
    "fine_points": 9,
    "stig_coarse_range": 0.4,      # stigmator scan at coarse_mag at the middle focus: -range..range around 0 per axis
    "stig_coarse_step": 0.1,       # (s731: |A0 + stig| = 0.29 made two focal lines at +-44 um; at their middle the blur
                                   # is a round disc that shrinks only as the astigmatism is corrected)
    "stig_fine_step": 0.03,        # then at measure_mag, stig_fine_points around the coarse best
    "stig_fine_points": 7,
    "stig_extend_points": 4,       # best at the edge of the coarse scan: this many more points beyond it
    "min_lattice_contrast": 0.3,   # gate of a measure frame (request 05 in focus: 0.55; 100 nm blur: 0.08-0.45)
    "focus_mag": 20000.0,          # (unused since the lattice-contrast brackets)
    "focus_step_um": 2.0,          # 1 um of defocus blurs by about 5 nm (sandbox focus series, 15 December)
    "measure_mag": 30000.0,        # 4.13 nm pixel at 1024 px, the calibration pixel (ok needs 3.5-4.8 nm); 5-131
                                   # whole pillars per frame (60000x leaves 2-5 at a 0.5-0.8 um pitch)
    "measure_step_um": 0.8,        # engine: the fall width changes by < 8 % over +-1.6 um of focus at 60000x
    "measure_res": "1024x768",
    "measure_dwell": 1e-6,
    "measure_frames": 3,
    "focus_walk_fields": 1.0,
    "area_margin_um": 3.0,         # keep the walk this far inside the test area (60 um side: 14 fine frames fit)
    "detector": "bse",             # engine: the secondary electron frame at 30000x on the lattice saturates and
                                   # charges white over 2/3 of the frame; backscattered frames are clean
    "detector_name": "bse",
    "prior_angle_rad": 0.122,      # 7 degrees, the middle of the 4-10 degree range: a last-resort guess
    "clip_deg": "4,10",            # the generator range of the public file: small angles read high, large ones low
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

    def _contrast(self, img: np.ndarray, px: float) -> float:
        from ..recog.cone import lattice_contrast  # noqa: PLC0415

        c, _ = lattice_contrast((img / 65535.0).astype(np.float32) if img.dtype != np.float32 else img, px)
        return float(c) if c == c else 0.0

    def lattice_bracket(self, centre: float, step: float, n: int, phase: str, key: str = "focus",
                        ks: np.ndarray | None = None) -> tuple[float, float]:
        """Bracket of ``key`` (focus, stigX, stigY) scored by lattice contrast, each frame on the next walk field;
        (best value, its score). self._last_bracket keeps the offsets and scores."""
        ks = np.arange(n) - (n - 1) / 2.0 if ks is None else np.asarray(ks, float)
        vals = []
        for k in ks:
            if self.actions_left() <= self.p["reserve_actions"] + int(self.p["measure_frames"]) + 1:
                break
            self.write(phase, **{key: centre + k * step}, **self._walk_next())
            img, ro = self.frame(phase)
            px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", 1.0)) / img.shape[1]))
            vals.append(self._contrast(img, px))
        self._last_bracket = (ks[: len(vals)] * step, np.array(vals))
        if not vals:
            return centre, 0.0
        v = np.array(vals)
        i = int(np.argmax(v))
        best = centre + ks[i] * step
        if 0 < i < len(v) - 1:
            a, b, c = v[i - 1], v[i], v[i + 1]
            den = a - 2 * b + c
            if den < 0:
                best += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) * step
        sc = 1e6 if key == "focus" else 1.0
        self.log.append({"lattice_bracket": key, "offsets": [round(float(k * step) * sc, 3) for k in ks[: len(v)]],
                         "contrast": [round(float(x), 3) for x in v], "best": round((best - centre) * sc, 3)})
        return float(best), float(v.max())

    @staticmethod
    def focal_mid(offsets: np.ndarray, vals: np.ndarray) -> float | None:
        """Offset of the middle of two focal lines: two local maxima of the contrast, each >= 0.5 x the highest, at
        least two steps apart, with a dip between them below 0.6 x the lower one. None: a single peak."""
        v = np.asarray(vals, float)
        n = v.size
        if n < 5:
            return None
        pk = [i for i in range(n) if v[i] >= 0.5 * v.max() and (i == 0 or v[i] > v[i - 1]) and (i == n - 1 or v[i] >= v[i + 1])]
        best = None
        for a in range(len(pk)):
            for b in range(a + 1, len(pk)):
                i, j = pk[a], pk[b]
                if j - i < 2 or v[i + 1: j].min() > 0.6 * min(v[i], v[j]):
                    continue
                if best is None or v[i] + v[j] > v[best[0]] + v[best[1]]:
                    best = (i, j)
        if best is None:
            return None
        return float(0.5 * (offsets[best[0]] + offsets[best[1]]))

    def stig_scan(self, key: str, centre: float, step: float, half_n: int, phase: str = "stig") -> float:
        """lattice_bracket of a stigmator axis over centre +- half_n steps; best at an edge: stig_extend_points more
        beyond it. Sets the axis to the best value."""
        best, _ = self.lattice_bracket(centre, step, 2 * half_n + 1, phase, key=key)
        off, v = self._last_bracket
        if v.size == 2 * half_n + 1 and int(self.p["stig_extend_points"]) > 0:
            i = int(np.argmax(v))
            if i in (0, v.size - 1):
                sgn = -1.0 if i == 0 else 1.0
                ks = sgn * (half_n + np.arange(1, int(self.p["stig_extend_points"]) + 1))
                b2, s2 = self.lattice_bracket(centre, step, 0, phase, key=key, ks=ks)
                if s2 > float(v.max()):
                    best = b2
        best = float(np.clip(best, -1.0, 1.0))
        self.pending[key] = best
        self.c[key] = best
        return best

    def measure_area(self, tx: float, ty: float) -> float | None:
        """Coarse lattice-contrast focus at coarse_mag; the middle of the two astigmatic focal lines when the curve
        has two humps; stigmator scans at coarse_mag there; fine focus and stigmator at measure_mag in their own
        columns of fresh fields; then measure_frames frames; frames below min_lattice_contrast do not count."""
        p = self.p
        b = self._box_of(tx, ty)
        self.pending.update(stageX=tx, stageY=ty, mag=float(p["coarse_mag"]))
        self._start_walk(tx, ty, float(p["coarse_mag"]), box_xy=(tx, ty))
        f0 = float(self.c.get("focus", 0.0))
        fc, sc = self.lattice_bracket(f0, p["coarse_step_um"] * 1e-6, int(p["coarse_points"]), "focus")
        mid = self.focal_mid(*self._last_bracket)
        if mid is not None:
            fc = f0 + mid
            self.log.append({"focal_lines": True, "mid_um": round(mid * 1e6, 2)})
        self.pending["focus"] = fc
        self.c["focus"] = fc
        # coarse stigmator at the middle focus (round blur there: contrast rises as |A| falls)
        half = max(1, int(round(float(p["stig_coarse_range"]) / float(p["stig_coarse_step"]))))
        for key in ("stigX", "stigY"):
            self.stig_scan(key, 0.0, float(p["stig_coarse_step"]), half)
        # fine focus: own column beside the coarse fields, from the bottom of the area upwards
        w_coarse, w = 0.127 / float(p["coarse_mag"]), 0.127 / float(p["measure_mag"])
        x_f = tx + 0.5 * (w_coarse + w) + 0.2e-6
        y_f = (b[2] + 0.375 * w) if b else ty
        self.pending.update(stageX=x_f, stageY=y_f, mag=float(p["measure_mag"]), res=p["measure_res"],
                            dwell=p["measure_dwell"])
        self._start_walk(x_f, y_f, float(p["measure_mag"]), box_xy=(tx, ty))
        if self.walk:
            self.walk["dy"] = abs(self.walk["dy"])
        ff, sf = self.lattice_bracket(fc, p["fine_step_um"] * 1e-6, int(p["fine_points"]), "focus")
        self.pending["focus"] = ff
        self.c["focus"] = ff
        # fine stigmator: the next column
        nf = int(p["stig_fine_points"])
        if nf >= 3:
            x_s = x_f + w + 0.2e-6
            self.pending.update(stageX=x_s, stageY=y_f)
            self._start_walk(x_s, y_f, float(p["measure_mag"]), box_xy=(tx, ty))
            if self.walk:
                self.walk["dy"] = abs(self.walk["dy"])
            for key in ("stigX", "stigY"):
                self.stig_scan(key, float(self.c.get(key, 0.0)), float(p["stig_fine_step"]), (nf - 1) // 2)
            # measure in the fine-focus column, above its frames
            self.pending.update(stageX=x_f, stageY=y_f + int(p["fine_points"]) * 0.75 * w)
            self._start_walk(x_f, y_f + int(p["fine_points"]) * 0.75 * w, float(p["measure_mag"]), box_xy=(tx, ty))
            if self.walk:
                self.walk["dy"] = abs(self.walk["dy"])
        vals = []
        for _ in range(int(p["measure_frames"])):
            if self.actions_left() <= p["reserve_actions"]:
                break
            self.write("measure", **self._walk_next())
            img, ro = self.frame("measure")
            px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", p["measure_mag"])) / img.shape[1]))
            lc = self._contrast(img, px)
            try:
                m = self._measure(img, px)
            except ImportError:
                self.log.append({"cone": "estimator missing"})
                return None
            self.log.append({"measure_contrast": round(lc, 3)})
            if lc >= p["min_lattice_contrast"] and m.ok and math.isfinite(m.value):
                vals.append(float(m.value))
        self.walk = None
        if not vals:
            return None
        lo, hi = (math.radians(float(v)) for v in str(p["clip_deg"]).split(","))
        v = float(np.clip(np.median(vals), lo, hi))
        self.log.append({"cone_values_rad": [round(x, 4) for x in vals], "answer_rad": round(v, 4)})
        return v

    def measure_area_v2(self, tx: float, ty: float) -> float | None:
        p = self.p
        for mag, step in ((p["focus_mag"], p["focus_step_um"]), (p["measure_mag"], p["measure_step_um"])):
            if self.actions_left() <= p["reserve_actions"] + int(p["fine_focus_points"]) + int(p["measure_frames"]) + 1:
                break
            self.pending.update(stageX=tx, stageY=ty, mag=float(mag))
            if mag == p["measure_mag"]:
                self.pending.update(res=p["measure_res"], dwell=p["measure_dwell"])
            # the coarse walk goes up from the centre; the fine one runs in its own column beside it, from the
            # bottom of the area upwards: no measure_mag frame lands on a field another frame has dosed
            w_coarse, w = 0.127 / float(p["focus_mag"]), 0.127 / float(mag)
            fine = mag == p["measure_mag"]
            if fine:
                b = self._box_of(tx, ty)
                x_f = tx + 0.5 * (w_coarse + w) + 0.2e-6
                y_f = (b[2] + 0.375 * w) if b else ty
                self._start_walk(x_f, y_f, float(mag), box_xy=(tx, ty))
                self.pending.update(stageX=x_f, stageY=y_f)
            else:
                self._start_walk(tx, ty, float(mag), box_xy=(tx, ty))
            if self.walk:
                self.walk["dy"] = abs(self.walk["dy"])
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
        if not vals:
            return None
        lo, hi = (math.radians(float(v)) for v in str(p["clip_deg"]).split(","))
        v = float(np.clip(np.median(vals), lo, hi))
        self.log.append({"cone_values_rad": [round(x, 4) for x in vals], "answer_rad": round(v, 4)})
        return v


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown nj_cone parameters {sorted(unknown)}")
    r = _Run(session, task, {**DEFAULTS, **(params or {})})
    session.policy_log = r.log
    r.run()
