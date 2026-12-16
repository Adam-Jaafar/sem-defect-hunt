"""Check the calibration using development fields only, with no network calls."""

import csv
import json
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sem_defect_hunt.v7 import edge_taper, taper_calibrated

V6 = Path(os.environ.get("SEM_V6_RESULTS", ROOT.parent / "v6"))


class TestCalibration(unittest.TestCase):
    def test_rejections_unchanged(self):
        check = dict(accepted=False, x=1, y=2, reason="weak edge")
        with patch.object(edge_taper, "measure", return_value=check):
            self.assertEqual(taper_calibrated.measure(None, 0.005), check)

    def test_correct_span_before_angle(self):
        raw = dict(
            accepted=True,
            x=5,
            y=6,
            unit="rad",
            value=0.1,
            width_um=0.021,
            span_per_width=3.54,
            profiles=32,
            reason="raw",
        )
        with patch.object(edge_taper, "measure", return_value=raw):
            adjusted = taper_calibrated.measure(None, 0.005)
        self.assertEqual(set(raw), set(adjusted))
        self.assertAlmostEqual(
            0.6 * math.tan(adjusted["value"]),
            3.54 * 0.021 - taper_calibrated.SPAN_BIAS_UM,
        )
        self.assertEqual(adjusted["profiles"], 32)
        self.assertEqual(raw["value"], 0.1)
        json.dumps(adjusted, allow_nan=False)

    @unittest.skipUnless(
        all(
            (V6 / d / "index.csv").exists()
            for d in ("taper_development", "positives", "confirmation")
        ),
        "Set SEM_V6_RESULTS to the V6 archives for the calibration audit",
    )
    def test_reproduce_seven_site_fit(self):
        ratios, offsets = [], []
        for d in ("taper_development", "positives", "confirmation"):
            folder = V6 / d
            with (folder / "index.csv").open(encoding="utf-8-sig") as fp:
                rows = [
                    r
                    for r in csv.DictReader(fp)
                    if r["task"] == "9" and float(r["tilt_deg"]) == 0
                ]
            for row in rows:
                pixels = cv2.imread(str(folder / row["file"]), cv2.IMREAD_UNCHANGED)
                result = edge_taper.measure(pixels, float(row["pixel_um"]))
                self.assertTrue(result["accepted"])
                span = edge_taper.HEIGHT_UM * math.tan(float(row["value"]))
                width = result["width_um"]
                if d == "confirmation":
                    self.assertEqual(float(row["hv_v"]), 5500)
                    offsets.append(result["span_per_width"] * width - span)
                else:
                    ratios.append(span / width)
        self.assertEqual((len(ratios), len(offsets)), (4, 3))
        self.assertLess(abs(np.median(ratios) - edge_taper.SPAN_PER_WIDTH), 0.01)
        self.assertAlmostEqual(
            np.mean(offsets), taper_calibrated.SPAN_BIAS_UM, delta=0.0001
        )


if __name__ == "__main__":
    unittest.main()
