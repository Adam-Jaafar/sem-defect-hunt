# Copied from Jie Fan, branch jie-hackathon3-practice-agent 90eb904, jie_practice_agent/lab/policies/nj_cone.py (17 Dec, v2: angles above
# 10 degrees, network C as an evidence check). Changed: imports cone_review_jie (module names only).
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
    "angle_net": "",
    "net_rule": "",               # "nj": nj_cone's network rule, tried before the wide branch (else Jie's v2 gate)
    "angle_net_max_logsig": -1.0,  # net_rule "nj": accept the network at mean log sigma <= this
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
    "fine_step_um": 2.0,           # 7 points, +-6 um at measure_mag, scored by the fall width w1090 (engine: focus within
    "fine_points": 7,              # +-4 um and stigmator within 0.02 each add 5-10 % to the angle; +-8 um adds 50-115 %)
    "stig_coarse_range": 0.15,     # 1D stigmator scans at coarse_mag at the middle focus, +-range around the ring best
    "stig_coarse_step": 0.05,      # (s731: |A0 + stig| = 0.29 made two focal lines at +-44 um; at their middle the blur
                                   # is a round disc that shrinks only as the astigmatism is corrected)
    "stig_ring_points": 12,        # ring scan first: |A| from the focal-line separation (|A| = half of it / 150 um,
    "stig_um_per_unit": 150.0,     # page model), else stig_ring_default; an axis-by-axis scan sits on the noise floor
    "stig_ring_default": 0.35,     # when the other axis is off by >= 0.2 (page: |A0| 0.25-0.45, random direction)
    "stig_ring_min": 0.1,          # below this |A| (or a clear single focus peak): no ring, 1D scans only
    "refocus_step_um": 7.5,        # 5000x focus bracket after the stigmator when the first curve showed no focal lines
    "refocus_points": 9,           # (+-30 um)
    "lattice_noise": 0.15,         # 5000x lattice contrast of noise: 0.02-0.1 (engine 0.08-0.1, sandbox s11 0.02-0.05)
    "stig_fine_step": 0.02,        # then at measure_mag, stig_fine_points around the coarse best, scored by w1090
    "stig_fine_points": 7,         # (lattice contrast at 30000x does not follow the residual: 0.72-0.81 up to 0.06)
    "border_px": 32,               # frame border dropped before cone_angle (scan-edge artefacts)
    "w_max_nm": 65.0,              # narrowest fall wider than this: blurred, answer the prior (a sharp 10 deg pillar:
                                   # about 54 nm; sandbox s7 answered 28 deg from a single 182 nm frame)
    "row_flatten": True,
    "col_flatten": True,          # and along the fast axis (row_flat cols=True)           # cone_angle on the frame minus its slow-axis background first (row_flat)
    "w_keep_nm": 2.0,              # answer: median of the ok 30000x frames within this of the narrowest fall (blur only
                                   # widens the fall and only raises the reading)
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
    "time_reserve_s": 90.0,        # stop aligning with this much time left (wall or instrument clock, the larger),
                                   # and measure with what is set: 3 frames took up to 25 s under server load
    "time_reserve_final_s": 20.0,  # stop measuring with this much left and answer (the prior when nothing was read)
    "focus_walk_fields": 1.0,
    "area_margin_um": 3.0,         # keep the walk this far inside the test area (60 um side: 14 fine frames fit)
    "detector": "bse",             # engine: the secondary electron frame at 30000x on the lattice saturates and
                                   # charges white over 2/3 of the frame; backscattered frames are clean
    "detector_name": "bse",
    "prior_angle_rad": 0.122,      # 7 degrees, the middle of the 4-10 degree range: a last-resort guess
    "clip_deg": "4,10",            # network training range only. Never clip the observations
    "adaptive_search": False,      # refocus, 1D stigmator and fine stage climb from the centre instead of scanning a
                                   # fixed grid: k = 0, -1, +1, then one step past the best end until the best point
                                   # has a neighbour on each side, then a 3-point parabola. On the curves logged in the
                                   # sandbox cone rehearsals (7 seeds, 16 Dec) it found the full grid's best within
                                   # 0.5 step for refocus and 1D stigmator with 3.4-4 frames instead of 7-9. The first
                                   # coarse focus scan stays a full grid: it has to see both focal lines.
    "adaptive_fine": None,         # the 30000x fine stage on its own: None follows adaptive_search
    "rescue": False,               # no answer from the area (no ok frame, or still blurred): measure it once more
                                   # on full grids when at least rescue_actions and rescue_s are left. Costs nothing
                                   # on runs that answer the first time
    "rescue_actions": 70,
    "rescue_s": 250.0,
    "answer_w_coef": None,        # [a, b]: answer = a * w_min [nm] + b [deg] instead of the ring-model median.
                                   # ENGINE, fitted on 93 seeds: [0.1785, -0.2752]; on 96 unseen seeds 82/96 right against
                                   # 65/96. The sandbox (0 deg pillars) shows the same edge-width floor (15-17 nm). None: off
    "scan_policy": None,          # learned scan choice (ENGINE RL): {"theta": {"5k": [3 logits], "30k": [3 logits]},
                                   # "bins": {"5k": [t1, t2], "30k": [t1, t2]}, "explore": bool, "seed": int}. After the
                                   # first 3 frames of a climb (k = 0, -1, +1) the relative curvature f picks a bin; with
                                   # probability sigmoid(logit) the scan covers its whole reach instead of climbing on.
                                   # Needs adaptive_search; the 30000x stage then climbs too. None: off
}


def row_flat(img: np.ndarray, px: float, sigma_m: float = 0.35e-6, cols: bool = False) -> np.ndarray:
    """Frame minus a slow-axis background: the row median smoothed over sigma_m (half a 0.7 um pitch attenuates
    the lattice to < 1 %). Sandbox s7: charging made the frame dark at the top and bright at the bottom, and the
    pillar-top selection of pillar_profile (frame-wide percentiles) dropped most pillars (2 of 24 frames ok, 8 of 24
    after). The fast-axis profiles cone_angle uses are unchanged by a per-row offset."""
    from scipy import ndimage as ndi  # noqa: PLC0415

    from ..recog.core import as_float  # noqa: PLC0415

    a = as_float(img).astype(np.float64)
    bg = ndi.gaussian_filter1d(np.median(a, 1), max(2.0, sigma_m / px), mode="nearest")
    a = a - bg[:, None] + float(bg.mean())
    if cols:   # fast-axis background too (sandbox s7 stigmator column: a left-right gradient, 12 of 14 frames no_lattice
        bx = ndi.gaussian_filter1d(np.median(a, 0), max(2.0, sigma_m / px), mode="nearest")   # -> all 14 ok)
        a = a - bx[None, :] + float(bx.mean())
    return a.astype(np.float32)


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

        from ..recog.cone import lattice_contrast  # noqa: PLC0415

        det = str(self.c.get("detector") or self.p["detector_name"])

        def one(x):
            m = cone_angle(x, px, det)
            if m.reason == "no_lattice":   # sandbox s731: lattice_period read 1050 nm off the charging gradient
                _, per = lattice_contrast(x, px)
                if per == per and per > 0:
                    m = cone_angle(x, px, det, period_m=per)
            return m

        c = int(self.p["border_px"])   # sandbox s7: bright first/last scan lines and right column raised the frame-wide
        if c > 0 and min(img.shape) > 4 * c:   # percentiles of pillar_profile above the pillar tops (0 -> 11 of 23 ok)
            img = img[c: img.shape[0] - c, c: img.shape[1] - c]
        m = one(row_flat(img, px, cols=bool(self.p["col_flatten"]))) if self.p["row_flatten"] else one(img)
        if self.p["row_flatten"] and not m.ok:
            m = one(img)
        w = (getattr(m, "info", None) or {}).get("w1090_m")
        self.log.append({"w1090_nm": round(float(w) * 1e9, 1) if (m.ok and w is not None and w == w) else None})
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
            if value is None and p.get("rescue") and self.actions_left() >= int(p["rescue_actions"]) \
                    and self.time_left() >= float(p["rescue_s"]):
                self.log.append({"rescue": True, "actions_left": self.actions_left(), "time_left_s": round(self.time_left(), 1)})
                p["adaptive_search"], p["adaptive_fine"] = False, False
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

    def _budget_out(self) -> bool:
        return self.actions_left() <= self.p["reserve_actions"] + int(self.p["measure_frames"]) + 1 \
            or self.time_left() < self.p["time_reserve_s"]

    @staticmethod
    def _climb(score, lim: int, decide=None) -> dict:
        """Centre-out hill climb over the integer steps k in [-lim, lim]: k = 0, -1, +1, then one more step past the
        best end until the best point has a neighbour on each side (or the range ends). score(k): higher is better,
        nan when the frame is unusable, None when the budget stops the search. Returns {k: value} in frame order."""
        seen: dict = {}

        def take(k):
            v = score(k)
            if v is None:
                return False
            seen[k] = float(v)
            return True

        for k in (0, -1, 1):
            if not take(k):
                return seen
        order = sorted(range(-lim, lim + 1), key=lambda k: (abs(k), k))
        if decide is not None and decide(seen):  # cover the whole reach
            for k in order:
                if k not in seen and not take(k):
                    break
            return seen
        while True:
            good = {k: v for k, v in seen.items() if math.isfinite(v)}
            if not good:                       # nothing usable yet: widen centre-out
                nxt = next((k for k in order if k not in seen), None)
                if nxt is None or not take(nxt):
                    break
                continue
            kb = max(good, key=good.get)
            if kb == min(seen) and kb - 1 >= -lim:
                if not take(kb - 1):
                    break
            elif kb == max(seen) and kb + 1 <= lim:
                if not take(kb + 1):
                    break
            else:
                break
        return seen

    def _scan_decider(self, mag: str, key: str):
        """decide(seen) for _climb from p["scan_policy"], or None when it is off. Logs every decision."""
        sp = self.p.get("scan_policy")
        if not sp:
            return None
        if not hasattr(self, "_sp_rng"):
            self._sp_rng = np.random.default_rng(int(sp.get("seed", 0)))

        def decide(seen):
            s0, sm, sp1 = (seen.get(k, math.nan) for k in (0, -1, 1))
            f = -(sm + sp1 - 2.0 * s0) / abs(s0) if all(map(math.isfinite, (s0, sm, sp1))) and s0 != 0 else math.nan
            t1, t2 = sp["bins"][mag]
            b = 0 if not math.isfinite(f) or f < t1 else (1 if f < t2 else 2)
            z = float(sp["theta"][mag][b])
            pr = 1.0 / (1.0 + math.exp(-z))
            a = bool(self._sp_rng.random() < pr) if sp.get("explore") else pr > 0.5
            self.log.append({"scan_decision": key, "mag": mag, "f": None if not math.isfinite(f) else round(f, 4),
                             "bin": b, "p": round(pr, 4), "exhaust": a})
            return a
        return decide

    @staticmethod
    def _vertex(seen: dict) -> float:
        """Best step of a climb: the best k, moved by at most half a step to the vertex of the parabola through it
        and its two neighbours when both were usable and the curve bends down."""
        good = {k: v for k, v in seen.items() if math.isfinite(v)}
        if not good:
            return 0.0
        kb = max(good, key=good.get)
        a, b, c = good.get(kb - 1), good[kb], good.get(kb + 1)
        if a is None or c is None:
            return float(kb)
        den = a - 2 * b + c
        return float(kb) if den >= 0 else kb + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))

    def lattice_climb(self, centre: float, step: float, lim: int, phase: str, key: str = "focus") -> tuple[float, float]:
        """lattice_bracket by _climb (adaptive_search): same log format, plus "adaptive": True."""
        def score(k):
            if self._budget_out():
                return None
            self.write(phase, **{key: centre + k * step}, **self._walk_next())
            img, ro = self.frame(phase)
            px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", 1.0)) / img.shape[1]))
            return self._contrast(img, px)
        seen = self._climb(score, lim, self._scan_decider("5k", key))
        ks, v = np.array(list(seen.keys()), float), np.array(list(seen.values()), float)
        self._last_bracket = (ks * step, v)
        if not seen:
            return centre, 0.0
        best = centre + self._vertex(seen) * step
        sc = 1e6 if key == "focus" else 1.0
        self.log.append({"lattice_bracket": key, "offsets": [round(float(k * step) * sc, 3) for k in ks],
                         "contrast": [round(float(x), 3) for x in v], "best": round((best - centre) * sc, 3),
                         "adaptive": True})
        return float(best), float(np.nanmax(v)) if np.isfinite(v).any() else 0.0

    def lattice_bracket(self, centre: float, step: float, n: int, phase: str, key: str = "focus",
                        ks: np.ndarray | None = None, fit: str = "peak") -> tuple[float, float]:
        """Bracket of ``key`` (focus, stigX, stigY) scored by lattice contrast, each frame on the next walk field;
        (best value, its score). self._last_bracket keeps the offsets and scores."""
        ks = np.arange(n) - (n - 1) / 2.0 if ks is None else np.asarray(ks, float)
        if fit == "quad":   # centre-out order: a drift of the contrast with time (sandbox s7 at 30000x: 0.67 -> 0.50
            ks = np.array(sorted(ks, key=lambda k: (abs(k), k)))   # over the bracket) cannot pose as a slope
        vals = []
        for k in ks:
            if self.actions_left() <= self.p["reserve_actions"] + int(self.p["measure_frames"]) + 1 \
                    or self.time_left() < self.p["time_reserve_s"]:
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
        if fit == "quad" and v.size >= 5:
            # least-squares parabola over all points: at measure_mag the contrast is noisy (sandbox s7: 0.50-0.67
            # over +-8 um, argmax at the edge); no maximum inside the range: keep the centre
            x = ks[: v.size] * step
            c2, c1, _ = np.polyfit(x / step, v, 2)
            best = centre
            if c2 < 0:
                best = centre + float(np.clip(-c1 / (2 * c2), (x / step).min(), (x / step).max())) * step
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

    def ring_scan(self, radius: float, n: int, phase: str = "stig") -> float:
        """Lattice contrast at n stigmator settings on a circle of ``radius`` around the current (stigX, stigY);
        sets the best one, returns its contrast."""
        cx, cy = float(self.c.get("stigX", 0.0)), float(self.c.get("stigY", 0.0))
        best, bv, vals = (cx, cy), -1.0, []
        for i in range(n):
            if self.actions_left() <= self.p["reserve_actions"] + int(self.p["measure_frames"]) + 1 \
                    or self.time_left() < self.p["time_reserve_s"]:
                break
            a = 2.0 * math.pi * i / n
            sx, sy = float(np.clip(cx + radius * math.cos(a), -1, 1)), float(np.clip(cy + radius * math.sin(a), -1, 1))
            self.write(phase, stigX=sx, stigY=sy, **self._walk_next())
            img, ro = self.frame(phase)
            px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", 1.0)) / img.shape[1]))
            v = self._contrast(img, px)
            vals.append(round(v, 3))
            if v > bv:
                best, bv = (sx, sy), v
        self.log.append({"stig_ring": round(radius, 3), "centre": [round(cx, 3), round(cy, 3)], "contrast": vals,
                         "best": [round(best[0], 3), round(best[1], 3)]})
        self.pending.update(stigX=best[0], stigY=best[1])
        self.c.update(stigX=best[0], stigY=best[1])
        return bv

    def stig_scan(self, key: str, centre: float, step: float, half_n: int, phase: str = "stig", fit: str = "peak") -> float:
        """lattice_bracket of a stigmator axis over centre +- half_n steps; best at an edge: stig_extend_points more
        beyond it. Sets the axis to the best value. adaptive_search: a climb over the same reach instead."""
        if self.p.get("adaptive_search") and fit == "peak":
            best, _ = self.lattice_climb(centre, step, half_n + int(self.p["stig_extend_points"]), phase, key=key)
            best = float(np.clip(best, -1.0, 1.0))
            self.pending[key] = best
            self.c[key] = best
            return best
        best, _ = self.lattice_bracket(centre, step, 2 * half_n + 1, phase, key=key, fit=fit)
        off, v = self._last_bracket
        if fit == "peak" and v.size == 2 * half_n + 1 and int(self.p["stig_extend_points"]) > 0:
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
        off, cv = self._last_bracket
        noise = float(p["lattice_noise"])
        mid = self.focal_mid(off, cv) if cv.size and float(cv.max()) >= noise else None   # s11: humps in pure noise
        if mid is not None:
            fc = f0 + mid
            pk = [i for i in range(cv.size) if cv[i] >= 0.5 * cv.max()]
            sep = float(abs(off[pk[-1]] - off[pk[0]])) if len(pk) > 1 else 0.0
            radius = 0.5 * sep * 1e6 / float(p["stig_um_per_unit"])
            self.log.append({"focal_lines": True, "mid_um": round(mid * 1e6, 2), "astig": round(radius, 3)})
        elif sc < noise:
            fc, radius = f0, float(p["stig_ring_default"])   # nothing but noise: keep the prior focus
            self.log.append({"coarse": "noise", "astig": radius})
        else:
            radius = 0.0                                     # a single clear peak: little astigmatism
        self.pending["focus"] = fc
        self.c["focus"] = fc
        # coarse stigmator at the middle focus (round blur there: contrast rises as |A| falls): ring, then 1D scans
        if radius >= float(p["stig_ring_min"]) and int(p["stig_ring_points"]) >= 3:
            c0 = {k: float(self.c.get(k, 0.0)) for k in ("stigX", "stigY")}
            bv = self.ring_scan(radius, int(p["stig_ring_points"]))
            if bv < noise and mid is None:
                self.pending.update(c0)
                self.c.update(c0)
                self.ring_scan(radius + 0.1 if radius < 0.4 else radius - 0.15, int(p["stig_ring_points"]))
        half = max(1, int(round(float(p["stig_coarse_range"]) / float(p["stig_coarse_step"]))))
        for key in ("stigX", "stigY"):
            self.stig_scan(key, float(self.c.get(key, 0.0)), float(p["stig_coarse_step"]), half)
        if mid is None and int(p["refocus_points"]) >= 3:
            # the first coarse curve had no usable shape (noise, or one broad astigmatic peak): with the stigmator set the
            # lattice is visible at 5000x and the focus curve has one peak (sandbox s11: noise 0.02-0.05, then 0.75)
            if p.get("adaptive_search"):
                f1, s1 = self.lattice_climb(fc, p["refocus_step_um"] * 1e-6, (int(p["refocus_points"]) - 1) // 2, "focus")
            else:
                f1, s1 = self.lattice_bracket(fc, p["refocus_step_um"] * 1e-6, int(p["refocus_points"]), "focus")
            if s1 >= noise:
                fc = f1
                self.pending["focus"] = fc
                self.c["focus"] = fc
        # fine stage at measure_mag, scored by the fall width w1090 (minimum = sharpest): stigX, stigY in one column,
        # focus and the measure frames in the next; every ok frame is kept for the answer
        w_coarse, w = 0.127 / float(p["coarse_mag"]), 0.127 / float(p["measure_mag"])
        x_f = tx + 0.5 * (w_coarse + w) + 0.2e-6
        y_f = (b[2] + 0.375 * w) if b else ty
        self.pending.update(stageX=x_f, stageY=y_f, mag=float(p["measure_mag"]), res=p["measure_res"],
                            dwell=p["measure_dwell"])
        self._start_walk(x_f, y_f, float(p["measure_mag"]), box_xy=(tx, ty))
        if self.walk:
            self.walk["dy"] = abs(self.walk["dy"])
        self._net_frames = []
        self._ok_frames = []                          # (value [rad], w1090 [m], period [m])
        nf = int(p["stig_fine_points"])
        if nf >= 3:
            for key in ("stigX", "stigY"):
                self.w_bracket(key, float(self.c.get(key, 0.0)), float(p["stig_fine_step"]), nf)
        x_g = x_f + w + 0.2e-6
        self.pending.update(stageX=x_g, stageY=y_f)
        self._start_walk(x_g, y_f, float(p["measure_mag"]), box_xy=(tx, ty))
        if self.walk:
            self.walk["dy"] = abs(self.walk["dy"])
        if int(p["fine_points"]) >= 3:
            self.w_bracket("focus", float(self.c.get("focus", fc)), p["fine_step_um"] * 1e-6, int(p["fine_points"]))
        for _ in range(int(p["measure_frames"])):
            if self.actions_left() <= p["reserve_actions"] or self.time_left() < p["time_reserve_final_s"]:
                break
            self.write("measure", **self._walk_next())
            img, ro = self.frame("measure")
            px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", p["measure_mag"])) / img.shape[1]))
            try:
                self._score_w(img, px)
            except ImportError:
                self.log.append({"cone": "estimator missing"})
                return None
        self.walk = None
        ok = self._ok_frames
        per = [q for _, _, q in ok if math.isfinite(q)]
        if per:   # sandbox s731: a few frames took twice the 351 nm pitch and read 10-16 deg
            pm = float(np.median(per))
            ok = [o for o in ok if math.isfinite(o[2]) and abs(o[2] / pm - 1.0) <= 0.15]
        if not ok:
            return None
        wmin = min(wv for _, wv, _ in ok)
        vals = [v for v, wv, _ in ok if wv <= wmin + float(p["w_keep_nm"]) * 1e-9]
        lo, hi = (math.radians(float(v)) for v in str(p["clip_deg"]).split(","))
        # Preserve the raw angle. Saturating two estimates at the same limit creates false agreement.
        v = float(np.median(vals))
        if self.p.get("answer_w_coef"):
            a, b0 = (float(x) for x in self.p["answer_w_coef"])
            v = math.radians(a * wmin * 1e9 + b0)
            self.log.append({"answer_from_w": True})
        self.log.append({"cone_values_rad": [round(x, 4) for x in vals], "w_min_nm": round(wmin * 1e9, 1),
                         "ok_frames": len(ok), "answer_rad": round(v, 4)})
        from ..recog.cone_review_jie import predict_if_sharp, wide_estimate
        if p.get("net_rule") == "nj" and p.get("angle_net") and self.time_left() >= 30:
            net = self._net_nj(None, p)   # None when the network declines
            if net is not None:
                return net
        if v > hi and not p.get("answer_w_coef"):
            guess = wide_estimate(vals, wmin * 1e9, pm, self._net_frames, p, self.log, self.time_left())
            if guess is not None:
                return guess
        if wmin > float(p["w_max_nm"]) * 1e-9:
            self.log.append({"w_min_nm": round(wmin * 1e9, 1), "answer": "unresolved width"})
            return None
        if not lo <= v <= hi:
            self.log.append({"rejected_formula_deg": math.degrees(v), "answer": "out of range"})
            return None
        if p.get("angle_net") and self.time_left() < 30:
            self.log.append({"network": "formula only, time reserve"})
            return v
        if p.get("net_rule") == "nj":
            return v   # the network declined above
        return predict_if_sharp(v, self._net_frames, p, self.log)

    def _net_nj(self, formula: float, p: dict) -> float:
        """nj_cone's rule (net_rule "nj"): the network angle when its mean log sigma <= angle_net_max_logsig and it lies in
        clip_deg, else the formula. Live 15:36: v2's stricter gate (log sigma <= -1.5) answered the formula 6.14 deg (wrong)
        over the network's 6.93 deg at log sigma -1.47. Never raises."""
        path = p.get("angle_net")
        if not path:
            return formula
        frames = [img for img, _w, _per in self._net_frames[-12:] if getattr(img, "shape", None) == (768, 1024)]
        frames = [f if f.dtype == np.uint8 else (np.asarray(f) // 257).astype(np.uint8) for f in frames]
        if len(frames) < 3:
            self.log.append({"network": "nj rule: too few frames", "n": len(frames)})
            return formula
        try:
            from ..recog.cone_net_onnx import estimate  # noqa: PLC0415

            v, sigma, n, spread = estimate(str(path), frames)
        except Exception as exc:  # noqa: BLE001  (the network must never cost the answer)
            self.log.append({"network": "unavailable", "error": type(exc).__name__})
            return formula
        lo, hi = (math.radians(float(x)) for x in str(p["clip_deg"]).split(","))
        use = (math.isfinite(v) and math.isfinite(sigma) and sigma <= float(p.get("angle_net_max_logsig", -1.0))
               and lo <= v <= hi)
        self.log.append({"network": "nj rule", "used": "net" if use else "formula", "formula_rad": formula,
                         "angle_rad": float(v) if math.isfinite(v) else None,
                         "mean_log_sigma": float(sigma) if math.isfinite(sigma) else None, "n": int(n),
                         "spread": float(spread) if math.isfinite(spread) else None})
        return float(v) if use else formula

    def _score_w(self, img: np.ndarray, px: float) -> float:
        """w1090 [m] of an ok cone_angle frame (kept for the answer), else nan."""
        m = self._measure(img, px)
        wv = (getattr(m, "info", None) or {}).get("w1090_m")
        if m.ok and wv is not None and math.isfinite(float(wv)) and math.isfinite(float(m.value)):
            period = float(m.info.get("period_m", float("nan")))
            # The 0.25-0.90 um autocorrelation window is also the calibrated range here.
            # Discard harmonics BEFORE fitting focus or stigmation, not just at the final median.
            if not .25e-6 <= period <= .90e-6:
                self.log.append({"pitch_rejected_nm": round(period * 1e9, 1) if math.isfinite(period) else None})
                return float("nan")
            self._ok_frames.append((float(m.value), float(wv), period))
            ro = self.last_ro
            if (self.p.get("angle_net") and ro.get("mag", self.c.get("mag")) == 30000
                    and ro.get("detector", self.c.get("detector")) == "bse"
                    and ro.get("hv", self.c.get("hv")) == 5500 and ro.get("spot", self.c.get("spot")) == 5
                    and (ro.get("charging") is False or self.p.get("net_rule") == "nj")):
                # net_rule "nj": no charging gate, as nj_cone (live 5/5) and ENGINE Study 9 (40/40 at 4-10 deg, gate off).
                # Live practice never reported charging here (8/8 passed); a charging scored sample would otherwise
                # starve the network and fall back to the formula (Study 8 arm B: 24/40).
                self._net_frames.append((img.copy(),float(wv),period))
            return float(wv)
        return float("nan")

    def w_bracket(self, key: str, centre: float, step: float, n: int, phase: str = "fine") -> float:
        """Bracket of ``key`` at measure_mag, centre-out, scored by w1090: vertex of a parabola fitted to w1090^2
        (w^2 = w0^2 + (c blur)^2) when at least 4 frames are ok and it opens upwards; else the centre. Sets key.
        adaptive_search: a climb on -w^2 over the same reach, 3-point parabola."""
        fine = self.p.get("adaptive_fine")
        if self.p.get("scan_policy") or (self.p.get("adaptive_search") if fine is None else fine):
            def score(k):
                if self.actions_left() <= self.p["reserve_actions"] + int(self.p["measure_frames"]) + 1 \
                        or self.time_left() < self.p["time_reserve_s"]:
                    return None
                self.write(phase, **{key: centre + k * step}, **self._walk_next())
                img, ro = self.frame(phase)
                px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", 1.0)) / img.shape[1]))
                wv = self._score_w(img, px)
                return -((wv * 1e9) ** 2) if math.isfinite(wv) else math.nan
            seen = self._climb(score, (n - 1) // 2, self._scan_decider("30k", key))
            best = centre + self._vertex(seen) * step
            if key != "focus":
                best = float(np.clip(best, -1.0, 1.0))
            sc = 1e6 if key == "focus" else 1.0
            self.log.append({"w_bracket": key, "offsets": [round(k * step * sc, 3) for k in seen],
                             "w1090_nm": [round(math.sqrt(-v), 1) if math.isfinite(v) else None for v in seen.values()],
                             "best": round((best - centre) * sc, 3), "adaptive": True})
            self.pending[key] = best
            self.c[key] = best
            return best
        ks = np.array(sorted(np.arange(n) - (n - 1) / 2.0, key=lambda k: (abs(k), k)))
        pts = []
        for k in ks:
            if self.actions_left() <= self.p["reserve_actions"] + int(self.p["measure_frames"]) + 1 \
                    or self.time_left() < self.p["time_reserve_s"]:
                break
            self.write(phase, **{key: centre + k * step}, **self._walk_next())
            img, ro = self.frame(phase)
            px = float(ro.get("pixel", 0.127 / float(self.c.get("mag", 1.0)) / img.shape[1]))
            pts.append((float(k), self._score_w(img, px)))
        good = [(k, wv) for k, wv in pts if math.isfinite(wv)]
        best = centre
        if len(good) >= 4:
            kk = np.array([g[0] for g in good])
            c2, c1, _ = np.polyfit(kk, (np.array([g[1] for g in good]) * 1e9) ** 2, 2)
            if c2 > 0:
                best = centre + float(np.clip(-c1 / (2 * c2), kk.min(), kk.max())) * step
        if key != "focus":
            best = float(np.clip(best, -1.0, 1.0))
        sc = 1e6 if key == "focus" else 1.0
        self.log.append({"w_bracket": key, "offsets": [round(k * step * sc, 3) for k, _ in pts],
                         "w1090_nm": [round(wv * 1e9, 1) if math.isfinite(wv) else None for _, wv in pts],
                         "best": round((best - centre) * sc, 3)})
        self.pending[key] = best
        self.c[key] = best
        return best

    def measure_area_v2(self, tx: float, ty: float) -> float | None:
        p = self.p
        for mag, step in ((p["focus_mag"], p["focus_step_um"]), (p["measure_mag"], p["measure_step_um"])):
            if self.actions_left() <= p["reserve_actions"] + int(p["fine_focus_points"]) + int(p["measure_frames"]) + 1 \
                    or self.time_left() < p["time_reserve_s"]:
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
            if self.actions_left() <= p["reserve_actions"] or self.time_left() < p["time_reserve_final_s"]:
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
        v = float(np.median(vals))
        self.log.append({"cone_values_rad": [round(x, 4) for x in vals], "answer_rad": round(v, 4)})
        return v if lo <= v <= hi else None


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown nj_cone parameters {sorted(unknown)}")
    r = _Run(session, task, {**DEFAULTS, **(params or {})})
    session.policy_log = r.log
    r.run()
