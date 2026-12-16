"""Detector-only array tests. All raw pixels come from the microscope archives."""
import csv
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
from sem_defect_hunt.v6 import array, audit_array, taper

ARCHIVE = Path(os.environ.get("SEM_V6_ARCHIVE", ROOT.parent / "v3/hunt_ui/release"))
TILTS = Path(os.environ.get("SEM_V6_TILTER", ROOT.parent / "v6/taper_development"))
FIXTURE = ROOT / "tests/fixtures/v5_metalens_survey.png"


class TestArray(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pixels = cv2.imread(str(FIXTURE), cv2.IMREAD_GRAYSCALE)
        if cls.pixels is None:
            raise unittest.SkipTest("No native SEM fixture")

    def test_reject_invalid_inputs(self):
        a = self.pixels
        for calibration in (0, np.nan, np.inf, -1):
            with self.assertRaises(ValueError):
                array.propose(a, calibration, array.FILM)
        with self.assertRaises(ValueError):
            array.verify(a, .1, array.MISSING, 0, np.nan)
        for bad in (a[:5], a[:, :3], a.reshape(-1), a[..., None]):
            with self.assertRaises(ValueError):
                array.propose(bad, .1, array.FILM)
        with self.assertRaises(ValueError):
            array.propose(a, .1, "unregistered_target")

    def test_context_control_omits_target_box(self):
        for l, r in ((16, 123), (140, 450), (158, 512)):
            a, b = audit_array.control_x(dict(crop_left=l, crop_right=r), 512)
            self.assertTrue(b <= l or a >= r)
            self.assertGreater(b, a)

    def test_taper_requires_calibration_and_two_independent_views(self):
        a = self.pixels
        checks = [
            array.verify(a, .004, array.TAPER, 64, 64),
            taper.verify_pair(a, a, .004),
            taper.verify_pair(a, a, (np.nan, .004)),
            taper.verify_pair(a, a, (.003, .004)),
            taper.verify_pair(a, a, .004, tilts_deg=(15, 15)),
            taper.verify_pair(a, a, .004, tilts_deg=(0, 60)),
            taper.verify_pair(a, a[:-1], .004),
        ]
        for check in checks:
            self.assertFalse(check["accepted"])
            self.assertNotIn("value", check)
            self.assertTrue(check["reason"])
            json.dumps(check, allow_nan=False)

    @unittest.skipUnless((ARCHIVE/"manifest.csv").exists(), "Set SEM_V6_ARCHIVE for native test images")
    def test_registered_train_examples(self):
        with (ARCHIVE/"manifest.csv").open(encoding="utf-8-sig") as fp:
            rows = [r for r in csv.DictReader(fp) if r["split"] == "train"]
        for task, name in audit_array.TASKS.items():
            row = next(r for r in rows if int(r["task"]) == task)
            pitch = float(row["effective_pixel_um"])
            raw = cv2.imread(str(ARCHIVE/row["full_frame"]), cv2.IMREAD_UNCHANGED)
            image = (raw >> 8).astype(np.uint8)
            best = array.propose(image, pitch, name)[0]
            answer = array.verify(image, pitch, name, best.x, best.y)
            json.dumps(answer, allow_nan=False)
            self.assertTrue(answer["accepted"])
            self.assertFalse(array.verify(image, pitch, name, 1, 1)["accepted"])
            distance_px = math.hypot(answer["x"]+.5 - float(row["center_x_px"]),
                                     answer["y"]+.5 - float(row["center_y_px"]))
            self.assertLess(distance_px, 2.)
            if task == 7:
                self.assertEqual(answer["unit"], "um")
                self.assertLess(abs(answer["value"] / float(row["target_value"]) - 1), .03)
            else:
                self.assertNotIn("value", answer)
            left, right = audit_array.control_x(row, image.shape[1])
            self.assertFalse(audit_array.inspect(array, image[:, left:right], pitch, name)["accepted"])

    @unittest.skipUnless((TILTS/"index.csv").exists(), "Set SEM_V6_TILTER for tilted development images")
    def test_reject_registered_foreshortened_caps(self):
        with (TILTS/"index.csv").open() as fp:
            rows = [r for r in csv.DictReader(fp) if r["task"] == "9"]
        case = rows[0]["case"]
        pair = [next(r for r in rows if r["case"] == case and float(r["tilt_deg"]) == t) for t in (30, 45)]
        frames = [(cv2.imread(str(TILTS/r["file"]), -1) >> 8).astype(np.uint8) for r in pair]
        check = taper.verify_pair(*frames, [float(r["pixel_um"]) for r in pair])
        self.assertFalse(check["accepted"])
        self.assertNotIn("value", check)
        self.assertTrue(all(v["objects"] > 0 and v["median_span_fraction"] < 1 for v in check["views"]))


if __name__ == "__main__":
    unittest.main()
