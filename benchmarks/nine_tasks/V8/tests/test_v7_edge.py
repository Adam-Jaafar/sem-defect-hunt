"""Detector-only checks for the digital twin's end-face transition calibration."""

import json
import math
import os
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sem_defect_hunt.v7 import edge_taper

V6 = Path(os.environ.get("SEM_V6_RESULTS", ROOT.parent / "v6"))
FIX = ROOT / "tests/fixtures/v5_metalens_survey.png"


class TestEdgeTaper(unittest.TestCase):
    @unittest.skipUnless(FIX.is_file(), "Optional detector fixture missing")
    def test_no_lattice(self):
        im = cv2.imread(str(FIX), 0)
        for invalid in (0.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                edge_taper.measure(im, invalid)
        r = edge_taper.measure(im, 0.1)
        self.assertFalse(r["accepted"])
        self.assertNotIn("value", r)

    @unittest.skipUnless(
        (V6 / "taper_development/t09_101_00.png").is_file(),
        "Set SEM_V6_RESULTS to the archived V6 folder",
    )
    def test_single_level_profile(self):
        # A development example only. No specimen state is available to the detector.
        im = cv2.imread(str(V6 / "taper_development/t09_101_00.png"), -1)
        r = edge_taper.measure(im, 0.005460433242187501)
        self.assertTrue(r["accepted"])
        self.assertGreaterEqual(r["profiles"], 8)
        self.assertEqual(len(r["width_groups_px"]), 4)
        self.assertEqual(r["unit"], "rad")
        self.assertAlmostEqual(r["value"], math.atan(r["width_um"] * 3.54 / 0.60))
        self.assertLess(abs(r["value"] - math.radians(9.4)), 0.020)
        self.assertEqual(
            r, edge_taper.measure((im >> 8).astype(np.uint8), 0.005460433242187501)
        )
        json.dumps(r, allow_nan=False)

    @unittest.skipUnless(
        (V6 / "positives/t09_2_00.png").is_file(),
        "Set SEM_V6_RESULTS to the archived V6 folder",
    )
    def test_few_pillars(self):
        im = cv2.imread(str(V6 / "positives/t09_2_00.png"), -1)
        r = edge_taper.measure(im[300:440, 400:550], 0.003033574)
        self.assertFalse(r["accepted"])
        self.assertNotIn("value", r)


if __name__ == "__main__":
    unittest.main()
