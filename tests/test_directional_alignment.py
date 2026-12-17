"""Offline tests for the v2 DirectionalSplitCalibrator. No client or network is required."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from benchmark_alignment import SimulatedField, synthetic  # noqa: E402
from compare_alignment import Mock  # noqa: E402
from sem_defect_hunt.directional_alignment import (  # noqa: E402
    DirectionalSplitCalibrator,
    align_directional,
    directional_energy,
    select_alignment_roi,
)
from sem_defect_hunt.image_control import Frame, Settings  # noqa: E402
from sem_defect_hunt.provider_baseline import ColumnCalibrator  # noqa: E402


class TestDirectionalAlignment(unittest.TestCase):
    def setUp(self):
        self.field = synthetic()
        self.start = Settings(.01008, brightness=-35, contrast=72, stig_x=.14, stig_y=-.13)

    def test_recovers_focus_and_both_stigmators(self):
        sim = SimulatedField(self.field)
        r = align_directional(sim, self.start)
        end = r.frame.actual
        self.assertEqual(r.status, "ready")
        self.assertEqual(r.stigmation, "accepted")
        self.assertLess(abs(end.focus_m - sim.true_focus), 10e-6)
        self.assertLess(np.hypot(end.stig_x, end.stig_y), .03)
        self.assertLessEqual(sim.count, 12)
        self.assertEqual(r.frames_used, sim.count)
        self.assertEqual(r.frame.index, sim.count)
        self.assertEqual(r.trace[-1].actual, end)

    def test_directional_split_sign(self):
        # Positive stigX moves the 0-degree peak below focus and the 90-degree peak above it.
        sim = SimulatedField(self.field, noise=.004)
        f0 = sim.true_focus
        e = [directional_energy(sim(Settings(f0 + d, stig_x=.15)).image) for d in (-60e-6, 60e-6)]
        self.assertGreater(e[0][0], e[1][0])
        self.assertGreater(e[1][2], e[0][2])

    def test_session_adapter_matches_capture_path_and_beats_provider_frames(self):
        mock = Mock(SimulatedField(self.field), self.start)
        cal = DirectionalSplitCalibrator()
        res = cal.align_column(mock, init_readouts=mock.get())
        self.assertEqual(res.frames_used, mock.sim.count)
        self.assertEqual((res.focus_m, res.stig_x, res.stig_y), (mock.s.focus_m, mock.s.stig_x, mock.s.stig_y))
        self.assertEqual(cal.last_result.status, "ready")
        base = Mock(SimulatedField(self.field), self.start)
        ColumnCalibrator().align_column(base, init_readouts=base.get())
        self.assertLess(mock.sim.count, base.sim.count / 2)
        self.assertLess(abs(mock.s.focus_m - SimulatedField.true_focus), 10e-6)

    def test_roi_selected_on_one_direction_field(self):
        # Vertical stripes everywhere except one patch with edges in all directions.
        img = np.tile(.5 + .2 * np.sin(np.arange(192) * np.pi / 6), (144, 1))
        blob = synthetic()[:48, :48]
        img[80:128, 112:160] = blob
        box = select_alignment_roi((img * 255).astype(np.uint8))
        self.assertIsNotNone(box)
        y, x = box
        self.assertTrue(80 - 64 < y <= 80 + 48 and 112 - 64 < x <= 112 + 48)

    def test_stripes_skip_stig_and_keep_stigmators(self):
        stripes = np.tile(.5 + .2 * np.sin(np.arange(192) * np.pi / 6), (144, 1))
        r = align_directional(SimulatedField(stripes), self.start)
        self.assertEqual(r.stigmation, "insufficient_directions")
        self.assertEqual(r.status, "focus_only")
        self.assertTrue(all((o.actual.stig_x, o.actual.stig_y) == (self.start.stig_x, self.start.stig_y)
                            for o in r.trace))

    def test_blank_and_flat_inputs_hold(self):
        for value in (0, 128, 255):
            a = np.full((64, 96), value, dtype=np.uint8)
            r = align_directional(lambda s: Frame(1, s, a), self.start)
            self.assertEqual((r.status, r.frames_used), ("hold_no_signal", 1))
        a = (self.field * 255).astype(np.uint8)
        ids = iter(range(1, 40))
        r = align_directional(lambda s: Frame(next(ids), s, a), Settings(.01008))
        self.assertEqual(r.status, "hold_flat_curve")
        self.assertEqual(r.frame.actual, Settings(.01008))

    def test_freshness_and_readback_are_enforced(self):
        for fault in ("id", "settings", "shape"):
            sim = SimulatedField(self.field)

            def capture(s, fault=fault, sim=sim):
                f = sim(s)
                if f.index == 1:
                    return f
                if fault == "settings":
                    return replace(f, actual=self.start)
                if fault == "shape":
                    return replace(f, image=f.image[:-1])
                return replace(f, index=1)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                align_directional(capture, self.start)

    def test_budget_is_respected(self):
        for cap in range(8, 13):
            for b in (-40, 0, 40):
                sim = SimulatedField(self.field)
                r = align_directional(sim, replace(self.start, brightness=b), max_frames=cap)
                self.assertLessEqual(sim.count, cap)
                self.assertEqual(r.trace[-1].actual, r.frame.actual)
        with self.assertRaises(ValueError):
            align_directional(SimulatedField(self.field), self.start, max_frames=7)

    def test_secant_gain_tolerates_wrong_prior(self):
        for prior in (300e-6, 900e-6):
            sim = SimulatedField(self.field)
            r = align_directional(sim, self.start, stig_gain_prior_m=prior)
            with self.subTest(prior=prior):
                self.assertEqual(r.status, "ready")
                end = r.frame.actual
                self.assertLess(np.hypot(end.stig_x, end.stig_y), .08)
                self.assertLess(abs(end.focus_m - sim.true_focus), 15e-6)


if __name__ == "__main__":
    unittest.main()
