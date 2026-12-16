"""nj_cone: flow on a fake instrument (the proxy has no metalens); the estimator is patched."""
from __future__ import annotations

import sys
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
    def _run(self, area=True):
        task = load_tasks()["hunt-cone-angle"]
        env = FakeEnv(task)
        s = LabSession(task, env, TM)
        r = nj_cone._Run(s, task, dict(nj_cone.DEFAULTS))
        area_c = types.SimpleNamespace(u=0.0, v=0.0, dx_m=-240e-6, dy_m=10e-6, info={"side_m": 60e-6, "snr": 20.0})
        r._find_area = lambda img, px: area_c if area else None
        r._measure = lambda img, px: types.SimpleNamespace(value=0.118, ok=True, reason="")
        try:
            r.run()
        except RunOver:
            pass
        return s, env, r

    def test_flow_and_fresh_fields(self):
        s, env, r = self._run()
        self.assertTrue(s.submission["correct"])
        self.assertLess(s.actions, 45)
        hi = [t for t in env.trace if t[0] >= 20000]
        self.assertGreaterEqual(len(hi), 10)
        self.assertEqual(len(hi), len(set(hi)))                 # no high-magnification field exposed twice
        cx, cy = -240.0 * 1.0023, 10.0 * 1.0023
        self.assertTrue(all(abs(x - cx) < 0.1 and abs(y - cy) < 27.5 for _, x, y in hi), hi)
        # field extents (y intervals) of the 60000x frames do not meet those of the 20000x frames
        coarse = [(y - 2.38, y + 2.38) for m, _, y in hi if m == 20000]
        fine = [(y - 0.8, y + 0.8) for m, _, y in hi if m == 60000]
        self.assertFalse(any(a0 < b1 and b0 < a1 for a0, a1 in coarse for b0, b1 in fine), (coarse, fine))
        ys = sorted(y for m, _, y in hi if m == 60000)
        self.assertTrue(all(b - a > 1.5 for a, b in zip(ys, ys[1:])), ys)   # fine fields do not overlap
        self.assertEqual(env.controls["tilt"], 0.0)
        self.assertEqual(env.controls["detector"], "bse")

    def test_no_area_submits_prior(self):
        s, env, r = self._run(area=False)
        self.assertEqual(s.submission["answer"]["value"], nj_cone.DEFAULTS["prior_angle_rad"])


if __name__ == "__main__":
    unittest.main()
