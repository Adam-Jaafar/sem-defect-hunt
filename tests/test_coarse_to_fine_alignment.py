"""Offline tests for the v2.1 coarse-to-fine controller (no client or network)."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from benchmark_alignment import SimulatedField, synthetic  # noqa: E402
from sem_defect_hunt.coarse_to_fine_alignment import (  # noqa: E402
    CoarseToFineCalibrator,
    curve_width_m,
    edge_score,
)
from sem_defect_hunt.image_control import Settings  # noqa: E402

TRUE_FOCUS = SimulatedField.true_focus


class MagSession:
    """Session mock whose focus-curve width follows the magnification, with a stage WD read-out."""

    def __init__(self, focus, stig=(0.12, -0.1), mag=10000, noise=0.03, seed=5, wd_offset=85e-6):
        self.c = {"focus": focus, "stigX": stig[0], "stigY": stig[1], "brightness": 0.0, "contrast": 50.0,
                  "mag": mag, "res": "256x192", "dwell": 3e-6}
        self.field, self.noise, self.seed = synthetic(), noise, seed
        self.sims: dict = {}
        self.wd = TRUE_FOCUS + wd_offset
        self.frames = 0
        self.mags = []

    def sim(self):
        m = self.c["mag"]
        if m not in self.sims:
            self.sims[m] = SimulatedField(self.field, self.seed, noise=self.noise, depth_m=0.5 * curve_width_m(m))
        return self.sims[m]

    def get(self):
        return dict(self.c)

    def set(self, **values):
        self.c.update(values)

    def acquire(self):
        self.frames += 1
        self.mags.append(self.c["mag"])
        # The simulator puts line foci at +-4|stig| depth units; the real focal split in metres does
        # not grow with the depth of field, so scale the stig down at low magnification.
        k = 0.5 * curve_width_m(10000) / self.sim().depth_m
        s = Settings(self.c["focus"], self.c["brightness"], self.c["contrast"], k * self.c["stigX"], k * self.c["stigY"])
        return self.sim()(s).image, {**self.c, "stage": {"wd": self.wd}}


class CoarseToFineTest(unittest.TestCase):
    def run_cal(self, session, **kw):
        cal = CoarseToFineCalibrator(**kw)
        out = cal.align_column(session, init_readouts={**session.get(), "stage": {"wd": session.wd}})
        return cal, out

    def test_edge_score_is_near_zero_for_pure_noise(self):
        rng = np.random.default_rng(0)
        noise = (30000 + 2000 * rng.normal(size=(192, 256))).astype(np.uint16)
        sim = SimulatedField(synthetic(), 1, noise=0.01)
        sharp = sim(Settings(TRUE_FOCUS)).image
        self.assertLess(edge_score(noise)[0], 0.3 * edge_score(sharp)[0])

    def test_near_start_refines_at_target_magnification(self):
        s = MagSession(TRUE_FOCUS + 30e-6)
        cal, out = self.run_cal(s)
        self.assertEqual(cal.last_result.status, "ready")
        self.assertLess(abs(out.focus_m - TRUE_FOCUS), 12e-6)
        self.assertNotIn(2000, s.mags)
        self.assertLessEqual(s.frames, 28)

    def test_far_start_uses_the_coarse_stage(self):
        s = MagSession(TRUE_FOCUS + 300e-6)
        cal, out = self.run_cal(s, use_wd_prior=False)
        self.assertIn(2000, s.mags)
        self.assertEqual(s.c["mag"], 10000)
        self.assertLess(abs(out.focus_m - TRUE_FOCUS), 15e-6)

    def test_wd_prior_recovers_a_very_far_start(self):
        s = MagSession(TRUE_FOCUS + 1.3e-3)
        cal, out = self.run_cal(s)
        self.assertLess(abs(out.focus_m - TRUE_FOCUS), 20e-6)

    def test_stigmators_improve(self):
        s = MagSession(TRUE_FOCUS + 20e-6, stig=(0.2, -0.15))
        cal, out = self.run_cal(s, max_frames=28)
        self.assertLess(np.hypot(out.stig_x, out.stig_y), np.hypot(0.2, -0.15))

    def test_saturated_start_is_exposed_not_held(self):
        s = MagSession(TRUE_FOCUS + 20e-6)
        s.c["brightness"] = 45.0
        acquire = s.acquire

        def saturated_while_bright():
            img, readouts = acquire()
            return (np.full_like(img, 65535) if s.c["brightness"] > 10 else img), readouts

        s.acquire = saturated_while_bright
        cal, out = self.run_cal(s)
        self.assertEqual(cal.last_result.status, "ready")
        self.assertLessEqual(out.brightness, 10)

    def test_last_frame_matches_reported_settings(self):
        s = MagSession(TRUE_FOCUS - 150e-6)
        cal, out = self.run_cal(s)
        last = cal.last_result.frame.actual
        self.assertEqual((last.focus_m, last.stig_x, last.stig_y), (out.focus_m, out.stig_x, out.stig_y))
        self.assertEqual(s.c["focus"], out.focus_m)


if __name__ == "__main__":
    unittest.main()
