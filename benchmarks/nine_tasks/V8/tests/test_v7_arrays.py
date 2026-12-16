"""Only pre-existing SEM frames are used in these regression checks."""

import json
import os
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sem_defect_hunt.v7 import arrays

V6 = Path(os.environ.get("SEM_V6_RESULTS", ROOT.parent / "v6"))
FIXTURE = ROOT / "tests/fixtures/v5_metalens_survey.png"


class ArrayTests(unittest.TestCase):
    def test_incomplete_survey(self):
        for name in (arrays.MISSING, arrays.FILM, arrays.TAPER):
            self.assertEqual(arrays.windows([], name), [])
        with self.assertRaises(ValueError):
            arrays.windows([], "unknown")

    @unittest.skipUnless(
        FIXTURE.is_file(), "Optional native survey fixture unavailable"
    )
    def test_invalid_inputs(self):
        a = cv2.imread(str(FIXTURE), 0)
        with self.assertRaises(ValueError):
            arrays.detect(a, 0.0, arrays.TAPER)
        with self.assertRaises(ValueError):
            arrays.detect(a[:, 0], 0.1, arrays.FILM)
        with self.assertRaises(ValueError):
            arrays.verify_taper(a, a, a, (0.003, 0.005, 0.008))
        self.assertFalse(arrays.verify_taper(a, a, a, 0.004)["accepted"])

    @unittest.skipUnless(
        (V6 / "two_surveys/task_09/frames.json").exists(),
        "Set SEM_V6_RESULTS to V6 archive",
    )
    def test_survey_repeatability(self):
        for n, task in [(6, arrays.MISSING), (7, arrays.FILM), (9, arrays.TAPER)]:
            root = V6 / "two_surveys" / f"task_0{n}"
            surveys = []
            for row in json.loads((root / "frames.json").read_text())[:2]:
                frame = {
                    k: row[k]
                    for k in ("x_um", "y_um", "hfw_um", "pixel_um", "tilt_deg")
                }
                frame["gray"] = cv2.imread(str(root / (row["id"] + ".png")), 0)
                surveys.append(frame)
            both = arrays.windows(surveys, task)
            self.assertTrue(both)
            self.assertEqual(both, arrays.windows(surveys[::-1], task))
            self.assertEqual(both[0][2], 5.6 if n == 9 else 116.0)
            for f in surveys:
                single = arrays.windows([f], task)
                self.assertTrue(single)
                self.assertLess(
                    np.linalg.norm(np.subtract(single[0][:2], both[0][:2])), 12.0
                )

    @unittest.skipUnless(
        (V6 / "confirmation/t07_4_00.png").exists(), "Set SEM_V6_RESULTS to V6 archive"
    )
    def test_weak_spectral_peaks(self):
        for name, task in [
            ("confirmation/t07_4_00.png", arrays.FILM),
            ("positives/t06_2_00.png", arrays.MISSING),
        ]:
            a = cv2.imread(str(V6 / name), -1)
            result = arrays.detect(a, 0.112, task)
            self.assertTrue(result["accepted"])
            self.assertIn("texture", result["reason"])
            self.assertEqual("value" in result, task == arrays.FILM)
            self.assertEqual(
                result, arrays.detect((a >> 8).astype(np.uint8), 0.112, task)
            )
            json.dumps(result, allow_nan=False)

    @unittest.skipUnless(
        (V6 / "taper_development/t09_101_45.png").exists(),
        "Set SEM_V6_RESULTS to V6 archive",
    )
    def test_lattice_rim_is_not_a_base(self):
        views = [
            cv2.imread(str(V6 / "taper_development" / f"t09_101_{k:02}.png"), -1)
            for k in (0, 30, 45)
        ]
        initial = arrays.detect(views[0], 0.00546, arrays.TAPER)
        self.assertTrue(initial["ready_for_tilt"])
        self.assertFalse(initial["accepted"])
        answer = arrays.verify_taper(*views, 0.00546)
        self.assertFalse(answer["accepted"])
        self.assertNotIn("value", answer)
        checks = answer["rim_evidence"]
        self.assertGreater(checks[-1]["nested_centers"], 3)
        self.assertLess(
            abs(checks[-1]["observed_sep_px"]), 0.1 * checks[-1]["required_sep_px"]
        )
        json.dumps(answer, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
