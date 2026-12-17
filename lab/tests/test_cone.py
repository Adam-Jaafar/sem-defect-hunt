"""nj_cone: flow on a fake instrument (the proxy has no metalens); the estimator is patched."""
from __future__ import annotations

import sys
import math
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab.policies import nj_cone  # noqa: E402
from lab.session import LabSession, RunOver  # noqa: E402
from lab.tasks import load_tasks  # noqa: E402
from lab.tests.test_lab import TM  # noqa: E402


class FakeEnv:
    touch_alarms = 0

    def __init__(self, task, truth=0.12):
        self.controls = dict(task.start)
        self.truth_rad = truth
        self.trace = []
        self.rng = np.random.default_rng(0)

    def set(self, **c):
        self.controls.update(c)

    def act(self, name):
        pass

    def wait(self, s):
        pass

    def resolution(self):
        w, h = (int(v) for v in str(self.controls.get("res", "512x384")).split("x"))
        return w, h

    def readouts(self, frame_time=None):
        return {"stage": {"x": self.controls["stageX"], "y": self.controls["stageY"], "wd": self.controls["wd"]},
                "pixel": 0.127 / float(self.controls["mag"]) / self.resolution()[0]}

    def render(self):
        w, h = self.resolution()
        self.trace.append((round(float(self.controls["mag"])), round(self.controls["stageX"] * 1e6, 2),
                           round(self.controls["stageY"] * 1e6, 2)))
        return (0.5 + 0.05 * self.rng.standard_normal((h, w))).clip(0, 1), self.readouts()

    def judge_measure(self, value, tol):
        err = abs(value - self.truth_rad) / self.truth_rad
        return err <= tol, err, []


class TestCone(unittest.TestCase):
    truth = (0.1, -0.3)

    def _run(self, area=True, fail_first=False, **over):
        task = load_tasks()["hunt-cone-angle"]
        env = FakeEnv(task)
        s = LabSession(task, env, TM)
        r = nj_cone._Run(s, task, dict(nj_cone.DEFAULTS, **over))
        area_c = types.SimpleNamespace(u=0.0, v=0.0, dx_m=-240e-6, dy_m=10e-6, info={"side_m": 60e-6, "snr": 20.0})
        r._find_area = lambda img, px: area_c if area else None
        # fall width widens with stigmator residual and defocus (engine: 43 nm sharp; R 0.02 or 4 um ~ x1.4 in
        # quadrature terms), and blur raises the reading; true focus 3 um above the prior
        st = {}

        def measure(img, px):
            st.setdefault("f", float(env.controls["focus"]) + 3e-6)
            R = float(np.hypot(env.controls.get("stigX", 0.0) - self.truth[0], env.controls.get("stigY", 0.0) - self.truth[1]))
            wv = 43e-9 * float(np.sqrt(1 + (R / 0.02) ** 2 + ((env.controls["focus"] - st["f"]) / 4e-6) ** 2))
            return types.SimpleNamespace(value=0.118 * wv / 43e-9, ok=True, reason="", info={"w1090_m": wv})
        r._measure = measure
        r._st = st
        # page-like stigmation: contrast at the noise floor until |stig - truth| < 0.2 (engine seed 506, helper);
        # truth (0.1, -0.3) is beyond the reach of axis-by-axis scans from (0, 0)
        def contrast(img, px):
            R = float(np.hypot(env.controls.get("stigX", 0.0) - self.truth[0], env.controls.get("stigY", 0.0) - self.truth[1]))
            return max(0.05, 0.8 - 3.5 * max(0.0, R - 0.02)) if R < 0.2 else 0.05
        r._contrast = contrast
        if fail_first:                     # the first pass over the area gives no answer, as on engine seeds 9023, 9024
            calls, first = [], r.measure_area

            def measure_area(tx, ty):
                calls.append(dict(r.p))
                v = first(tx, ty)
                return None if len(calls) == 1 else v
            r.measure_area = measure_area
            r._calls = calls
        try:
            r.run()
        except RunOver:
            pass
        return s, env, r

    def test_flow_and_fresh_fields(self):
        s, env, r = self._run()
        self.assertTrue(s.submission["correct"])
        self.assertLess(s.actions, 100)
        self.assertLess(abs(env.controls["stigX"] - self.truth[0]), 0.02)
        self.assertLess(abs(env.controls["stigY"] - self.truth[1]), 0.02)
        self.assertTrue(any("stig_ring" in e for e in r.log))
        self.assertEqual((env.controls["hv"], env.controls["spot"], env.controls["tilt"]), (5500, 5, 0.0))
        self.assertEqual(env.controls["detector"], "bse")
        hi = [t for t in env.trace if t[0] >= 20000]
        self.assertGreaterEqual(len(hi), 10)
        cx, cy = -240.0 * 1.0023, 10.0 * 1.0023
        self.assertTrue(all(abs(x - cx) < 27.5 and abs(y - cy) < 27.5 for _, x, y in hi), hi)
        # every high-magnification frame on its own field: no two field rectangles overlap
        def rect(m, x, y):
            w = 0.127e6 / m
            return x - w / 2, x + w / 2, y - 0.375 * w, y + 0.375 * w
        rs = [rect(*t) for t in hi]
        for i in range(len(rs)):
            for j in range(i):
                a, b = rs[i], rs[j]
                self.assertFalse(a[0] < b[1] - 0.02 and b[0] < a[1] - 0.02 and a[2] < b[3] - 0.02 and b[2] < a[3] - 0.02,
                                 (hi[i], hi[j]))
        self.assertEqual(sum(1 for t in hi if t[0] == 30000), 7 + 7 + 7 + 3)
        self.assertLess(abs(env.controls["focus"] - r._st["f"]), 1.5e-6)
        self.assertLess(abs(s.submission["answer"]["value"] / 0.118 - 1), 0.05)
        self.assertGreaterEqual(sum(1 for t in env.trace if t[0] == 5000), 9 + 12 + 14)

    def test_adaptive_search_fewer_frames_same_answer(self):
        s0, env0, _ = self._run()
        s, env, r = self._run(adaptive_search=True)
        self.assertTrue(s.submission["correct"])
        self.assertLess(abs(env.controls["stigX"] - self.truth[0]), 0.02)
        self.assertLess(abs(env.controls["stigY"] - self.truth[1]), 0.02)
        self.assertLess(abs(env.controls["focus"] - r._st["f"]), 1.5e-6)
        self.assertLess(abs(s.submission["answer"]["value"] / 0.118 - 1), 0.05)
        self.assertTrue(any(e.get("adaptive") for e in r.log))
        self.assertLess(s.actions, s0.actions - 10)
        self.assertLess(sum(1 for t in env.trace if t[0] == 30000), sum(1 for t in env0.trace if t[0] == 30000))

    def test_adaptive_fine_false_keeps_the_fine_grid(self):
        s0, env0, _ = self._run()
        s, env, r = self._run(adaptive_search=True, adaptive_fine=False)
        self.assertTrue(s.submission["correct"])
        n = lambda e, mag: sum(1 for t in e.trace if t[0] == mag)        # noqa: E731
        self.assertEqual(n(env, 30000), n(env0, 30000))
        self.assertLess(n(env, 5000), n(env0, 5000))
        self.assertLess(s.actions, s0.actions)

    def test_rescue_measures_once_more_on_full_grids(self):
        s, env, r = self._run(fail_first=True, adaptive_search=True, rescue=True)
        self.assertEqual(len(r._calls), 2)
        self.assertTrue(r._calls[0]["adaptive_search"])
        self.assertFalse(r._calls[1]["adaptive_search"] or r._calls[1]["adaptive_fine"])
        self.assertTrue(any(e.get("rescue") for e in r.log))
        self.assertTrue(s.submission["correct"])
        s, env, r = self._run(fail_first=True, adaptive_search=True)            # off by default: the prior
        self.assertEqual(len(r._calls), 1)
        self.assertTrue(any(e.get("answer") == "prior" for e in r.log))
        s, env, r = self._run(fail_first=True, rescue=True, rescue_actions=149)   # not enough budget left
        self.assertEqual(len(r._calls), 1)

    def test_scan_policy_exhaust_or_climb(self):
        def sp(z, explore=False):
            return {"theta": {"5k": [z] * 3, "30k": [z] * 3}, "bins": {"5k": [0.015, 0.04], "30k": [0.2, 0.6]},
                    "explore": explore, "seed": 1}
        n = lambda e, mag: sum(1 for t in e.trace if t[0] == mag)        # noqa: E731
        s_all, env_all, r_all = self._run(adaptive_search=True, scan_policy=sp(5.0))
        s_cl, env_cl, r_cl = self._run(adaptive_search=True, scan_policy=sp(-5.0))
        for s, r in ((s_all, r_all), (s_cl, r_cl)):
            self.assertTrue(s.submission["correct"])
            d = [e for e in r.log if "scan_decision" in e]
            self.assertTrue(any(e["mag"] == "30k" for e in d) and any(e["mag"] == "5k" for e in d))
        self.assertTrue(all(e["exhaust"] for e in r_all.log if "scan_decision" in e))
        self.assertFalse(any(e["exhaust"] for e in r_cl.log if "scan_decision" in e))
        self.assertEqual(n(env_all, 30000), 7 + 7 + 7 + 3)             # every fine scan covers its reach
        self.assertLess(n(env_cl, 30000), n(env_all, 30000))
        s_ex, env_ex, r_ex = self._run(adaptive_search=True, scan_policy=sp(0.0, explore=True))
        a = [e["exhaust"] for e in r_ex.log if "scan_decision" in e]
        self.assertTrue(all(e["p"] == 0.5 for e in r_ex.log if "scan_decision" in e))
        self.assertEqual(a, [e["exhaust"] for e in self._run(adaptive_search=True, scan_policy=sp(0.0, explore=True))[2].log
                             if "scan_decision" in e])                 # same seed, same draws

    def test_answer_w_coef(self):
        s, env, r = self._run(answer_w_coef=[0.1785, -0.2752])
        w = min(wv for _, wv, _ in r._ok_frames) * 1e9
        lo, hi = math.radians(4), math.radians(10)
        self.assertAlmostEqual(s.submission["answer"]["value"], min(max(math.radians(0.1785 * w - 0.2752), lo), hi), places=6)
        self.assertTrue(any(e.get("answer_from_w") for e in r.log))

    def test_climb(self):
        f = lambda k: -(k - 2.3) ** 2                                   # noqa: E731
        seen = nj_cone._Run._climb(f, 4)
        self.assertEqual(list(seen)[:3], [0, -1, 1])
        self.assertLessEqual(len(seen), 5)
        self.assertAlmostEqual(nj_cone._Run._vertex(seen), 2.3, places=6)
        seen = nj_cone._Run._climb(lambda k: -(k + 9.0) ** 2, 3)         # optimum beyond the reach: stop at the edge
        self.assertEqual(min(seen), -3)
        self.assertEqual(nj_cone._Run._vertex(seen), -3.0)
        seen = nj_cone._Run._climb(lambda k: float("nan") if k != 2 else 1.0, 3)   # unusable frames: widen
        self.assertIn(2, seen)

    def test_focal_mid(self):
        # sandbox s731 coarse curve: focal lines at about -45 and +44 um around the prior
        off = np.arange(-60, 61, 15) * 1e-6
        v = [0.073, 0.344, 0.246, 0.037, 0.041, 0.016, 0.175, 0.396, 0.126]
        self.assertAlmostEqual(nj_cone._Run.focal_mid(off, v), 0.0, places=9)
        self.assertIsNone(nj_cone._Run.focal_mid(off, [0.05, 0.1, 0.2, 0.35, 0.5, 0.36, 0.2, 0.1, 0.05]))

    def test_answer_clipped_to_range(self):
        task = load_tasks()["hunt-cone-angle"]
        s = LabSession(task, FakeEnv(task, truth=0.17), TM)
        r = nj_cone._Run(s, task, dict(nj_cone.DEFAULTS))
        r._find_area = lambda img, px: types.SimpleNamespace(u=0.0, v=0.0, dx_m=0.0, dy_m=0.0, info={"side_m": 60e-6})
        r._measure = lambda img, px: types.SimpleNamespace(value=0.25, ok=True, reason="", info={"w1090_m": 43e-9})
        r._contrast = lambda img, px: 0.5
        r.run()
        self.assertAlmostEqual(s.submission["answer"]["value"], np.radians(10.0))

    def test_blurred_submits_prior(self):
        task = load_tasks()["hunt-cone-angle"]
        s = LabSession(task, FakeEnv(task, truth=0.122), TM)
        r = nj_cone._Run(s, task, dict(nj_cone.DEFAULTS))
        r._find_area = lambda img, px: types.SimpleNamespace(u=0.0, v=0.0, dx_m=0.0, dy_m=0.0, info={"side_m": 60e-6})
        r._measure = lambda img, px: types.SimpleNamespace(value=0.49, ok=True, reason="", info={"w1090_m": 182e-9})
        r._contrast = lambda img, px: 0.5
        r.run()
        self.assertEqual(s.submission["answer"]["value"], nj_cone.DEFAULTS["prior_angle_rad"])

    def test_slow_server_answers_inside_the_budget(self):
        # sandbox 2026-12-16 under server load: 4-5 s of wall time per frame against 1 s on the instrument
        # clock (310-530 s of wall time per cone run). With 8 s of wall time per frame, the policy stops
        # aligning when the wall clock nears the budget and still answers a measured value in time.
        task = load_tasks()["hunt-cone-angle"]
        env = FakeEnv(task)

        class Slow(LabSession):
            @property
            def wall_t(self):
                return 8.0 * len(env.trace)

        s = Slow(task, env, TM)
        r = nj_cone._Run(s, task, dict(nj_cone.DEFAULTS))
        r._find_area = lambda img, px: types.SimpleNamespace(u=0.0, v=0.0, dx_m=0.0, dy_m=0.0, info={"side_m": 60e-6})
        r._measure = lambda img, px: types.SimpleNamespace(value=0.118, ok=True, reason="", info={"w1090_m": 43e-9})
        r._contrast = lambda img, px: 0.5
        r.run()
        self.assertIsNotNone(s.submission)
        self.assertLessEqual(s.wall_t, nj_cone.DEFAULTS["max_time_s"] if "max_time_s" in nj_cone.DEFAULTS else 520.0)
        self.assertAlmostEqual(s.submission["answer"]["value"], 0.118, places=3)
        self.assertLess(sum(1 for t in env.trace if t[0] == 30000), 7 + 7 + 7 + 3)

    def test_no_area_submits_prior(self):
        s, env, r = self._run(area=False)
        self.assertEqual(s.submission["answer"]["value"], nj_cone.DEFAULTS["prior_angle_rad"])


if __name__ == "__main__":
    unittest.main()
