"""Offline-only tests for SEM imaging. No client or network is required."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from benchmark_alignment import SimulatedField, synthetic
from sem_defect_hunt.image_control import Frame, Settings, optimize_sem, quality


class TestImageControl(unittest.TestCase):
    def setUp(self):
        self.field = synthetic()
        self.start = Settings(.01008, stig_x=.14, stig_y=-.13)

    def test_focus_and_stig(self):
        sim = SimulatedField(self.field)
        result = optimize_sem(sim, self.start)
        end = result.frame.actual
        self.assertEqual(result.status, "ready")
        self.assertEqual(result.stigmation, "accepted")
        self.assertLess(abs(end.focus_m - sim.true_focus), 25e-6)
        self.assertLess(np.hypot(end.stig_x, end.stig_y), .06)
        self.assertEqual(result.frame.index, sim.count)
        self.assertEqual(result.frames_used, sim.count)
        self.assertLessEqual(sim.count, 13)
        self.assertEqual(result.trace[-1].actual, end)

    def test_restore_on_bad_verification(self):
        sim = SimulatedField(self.field)
        def capture(s):
            frame = sim(s)
            if s.stig_x != self.start.stig_x and s.stig_y != self.start.stig_y:
                return replace(frame, image=np.zeros_like(frame.image))
            return frame
        r = optimize_sem(capture, self.start)
        self.assertEqual(r.stigmation, "reverted")
        self.assertEqual(r.frame.actual.stig_y, self.start.stig_y)
        self.assertEqual(r.frame.actual.stig_x, self.start.stig_x)
        self.assertEqual(r.trace[-1].phase, "verify_focus")
        self.assertLessEqual(sim.count, 13)

    def test_exposure_and_lock(self):
        for brightness in (-36, 36):
            with self.subTest(brightness=brightness):
                r = optimize_sem(SimulatedField(self.field), replace(
                    self.start, contrast=72, brightness=brightness))
                self.assertFalse(r.trace[0].quality.usable_exposure)
                self.assertTrue(r.trace[-1].quality.usable_exposure)
                settings = {(o.actual.contrast, o.actual.brightness)
                            for o in r.trace if o.phase not in ("initial","exposure")}
                self.assertEqual(len(settings), 1)

    def test_blank_noise_and_flat_focus_response(self):
        for value in (0, 128, 255):
            a = np.full((64, 96), value, dtype=np.uint8)
            r = optimize_sem(lambda s: Frame(1, s, a), self.start)
            self.assertEqual((r.status, r.frames_used), ("hold_no_signal", 1))
        a = np.random.default_rng(0).normal(128, 12, (64,96)).astype(np.uint8)
        self.assertEqual(optimize_sem(lambda s: Frame(1, s, a), self.start).status,
                         "hold_low_texture")
        a = (self.field * 255).astype(np.uint8)
        ids = iter(range(30))
        r = optimize_sem(lambda s: Frame(next(ids), s, a), self.start)
        self.assertEqual(r.status, "hold_flat_curve")
        self.assertEqual(r.frame.actual, self.start)

    def test_freshness_and_metadata(self):
        for fault in ("id", "settings", "shape"):
            sim = SimulatedField(self.field)
            def capture(s):
                f = sim(s)
                if f.index == 1:
                    return f
                if fault == "settings":
                    return replace(f, actual=self.start)
                if fault == "shape":
                    return replace(f, image=f.image[:-1])
                return replace(f, index=1)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                optimize_sem(capture, self.start)
            self.assertEqual(sim.count, 2)

    def test_focus_boundary(self):
        sim = SimulatedField(self.field, noise=.004, depth_m=180e-6)
        r = optimize_sem(sim, Settings(.01048))
        self.assertEqual(r.status, "hold_focus_at_limit")
        self.assertIn("extend", [o.phase for o in r.trace])
        self.assertEqual(r.stigmation, "skipped")

    def test_stripes_skip_stig(self):
        stripes = np.tile(.5 + .2*np.sin(np.arange(192) * np.pi/6), (144,1))
        r = optimize_sem(SimulatedField(stripes), self.start)
        self.assertEqual(r.stigmation, "insufficient_directions")
        self.assertEqual(r.status, "focus_only")
        self.assertFalse(any(o.phase.startswith("stig") for o in r.trace))

    def test_budget_and_control_limits(self):
        for cap in range(7, 14):
            for b in (-40, 0, 40):
                sim = SimulatedField(self.field)
                r = optimize_sem(sim, replace(self.start, brightness=b), max_frames=cap)
                self.assertLessEqual(sim.count, cap)
                self.assertEqual(r.trace[-1].actual, r.frame.actual)
        with self.assertRaises(ValueError):
            Settings(9.9)
        with self.assertRaises(ValueError):
            optimize_sem(SimulatedField(self.field), self.start, max_frames=6)

    def test_bit_depth_and_bad_data(self):
        a = np.rint(255*self.field).astype(np.uint8)
        ref = quality(a)
        self.assertEqual(quality(a.astype(np.uint16)*257), ref)
        self.assertEqual(quality(np.stack((a,a,a,np.zeros_like(a)), axis=-1)),ref)
        for bad in (a.astype(float), np.full_like(a, np.nan, dtype=float), a[:4]):
            with self.assertRaises(ValueError):
                quality(bad)

    def test_saved_cpu_pair(self):
        path = ROOT / "data" / "samples"
        if not (path / "cpu_aligned.png").is_file():
            self.skipTest("Optional team PNGs are absent")
        def score(name):
            with Image.open(path / name) as im:
                return quality(np.asarray(im)[:768]).tenengrad
        self.assertGreater(score("cpu_aligned.png"), 2 * score("cpu_misaligned.png"))


if __name__ == "__main__":
    unittest.main()
