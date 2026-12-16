"""V5 guard and geometry checks. No synthetic training or benchmark specimens."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sem_defect_hunt.v5 import experts as ex

SAMPLE = ROOT / "data" / "samples" / "mems_overview.png"


class TestExperts(unittest.TestCase):
    def setUp(self):
        self.flat = np.full((90, 113), 75, np.uint8)

    def test_flat_frames_never_accepted(self):
        self.assertEqual(len(ex.TASKS), 9)
        for task in ex.TASKS:
            with self.subTest(task=task):
                self.assertFalse(ex.propose(self.flat, 0.05, task))
                result = ex.verify(self.flat, 0.05, task, 30, 40)
                self.assertFalse(result["accepted"])
                self.assertNotIn("value", result)
                json.dumps(result, allow_nan=False)

    def test_invalid_inputs(self):
        for p in (0, -1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                ex.propose(self.flat, p, "short_circuit")
        with self.assertRaises(ValueError):
            ex.propose(self.flat[:, :, None], 1, "missing_pillars")
        with self.assertRaises(ValueError):
            ex.propose(self.flat, 1, "not_a_task")
        with self.assertRaises(ValueError):
            ex.verify(self.flat, 1, "open_track", float("nan"), 0)

    def test_rechecks_only_targeted_feature(self):
        far = ex._fit(87, 62, 0.96, "other feature", 27, True, 18)
        small = ex._fit(35, 34, 0.83, "unresolved detail", 8, True, 10)
        with patch.object(ex, "_fits", return_value=[far, small]):
            for x, y in [(10, 10), (35, 34)]:
                result = ex.verify(self.flat, 0.35, "particle_diameter", x, y)
                self.assertFalse(result["accepted"])
                self.assertNotIn("value", result)
            diameter = ex.verify(self.flat, 0.35, "particle_diameter", 87, 63)
            self.assertEqual((diameter["unit"], diameter["value"]), ("um", 18))
            self.assertNotIn(
                "value", ex.verify(self.flat, 0.35, "loose_particle", 87, 63)
            )

    def test_taper_requires_two_resolved_tilts(self):
        for angles in [(30, 30), (30, 45), (0, 45)]:
            result = ex.verify_taper(self.flat, self.flat, 0.002, 30, 40, angles)
            self.assertFalse(result["accepted"])
            self.assertNotIn("value", result)

    def test_taper_disagreement_and_units(self):
        with patch.object(
            ex, "_angle", side_effect=[(0, 0.1, 31, 39, 52), (0, 0.2, 30, 38, 52)]
        ):
            r = ex.verify_taper(self.flat, self.flat, 0.002, 30, 40)
            self.assertFalse(r["accepted"])
        with patch.object(
            ex, "_angle", side_effect=[(0, 0.1, 31, 39, 52), (0, 0.106, 30, 38, 52)]
        ):
            r = ex.verify_taper(self.flat, self.flat, 0.002, 30, 40)
            self.assertTrue(r["accepted"])
            self.assertEqual(r["unit"], "rad")
            self.assertAlmostEqual(r["value"], 0.103)

    @unittest.skipUnless(SAMPLE.exists(), "Optional upstream sample absent")
    def test_native_frame_rejects_structural_openings(self):
        # The upstream 200x capture includes a 64-pixel footer below the raster.
        a = cv2.imread(str(SAMPLE), cv2.IMREAD_GRAYSCALE)[:768]
        p = 127000 / 200.0 / a.shape[1]
        # These locations are a T-shaped coupler and square lattice openings.
        # No claim about unannotated features elsewhere in this image.
        for x, y in [(108, 521), (144, 286), (215, 357)]:
            self.assertFalse(ex.verify(a, p, "loose_particle", x, y)["accepted"])
        crop = a[210:405, 70:250]
        self.assertEqual(
            ex.propose(crop, p, "loose_particle"),
            ex.propose(crop.astype(np.uint16) * 257, p, "loose_particle"),
        )


if __name__ == "__main__":
    unittest.main()
