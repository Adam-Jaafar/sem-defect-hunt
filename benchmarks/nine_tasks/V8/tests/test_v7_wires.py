"""Controls and native development checks for V7 ASIC searches."""

import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sem_defect_hunt.v7 import wires

ARCHIVE = Path(os.environ.get("SEM_V7_SURVEYS", ROOT.parent / "v6/two_surveys"))
DETAILS = Path(os.environ.get("SEM_V7_WIREDEV", "/tmp/v7data/wiredev"))


R00 = Path(os.environ.get("SEM_V7_T04_DEV", "/tmp/v7data/runs/R00/T04"))


class TestWireSearch(unittest.TestCase):
    @unittest.skipUnless(
        (R00 / "F007.png").exists(), "optional matched development frames"
    )
    def test_thin_gap_requests_confirmation(self):
        hints = []
        for frame in json.loads((R00 / "frames.json").read_text())[2:]:
            a = cv2.imread(str(R00 / (frame["id"] + ".png")), 0)
            pitch = frame["pixel_um"] * (
                1
                + (frame["readouts"]["stage"]["wd"] - frame["focus_mm"] * 0.001) / 0.04
            )
            z = wires.detect(a, pitch, "open_track")
            self.assertFalse(z["accepted"])
            if z.get("refine"):
                hints.append((frame["id"], z["x"], z["y"]))
        self.assertEqual(len(hints), 1)
        frame, x, y = hints[0]
        self.assertEqual(frame, "F006")
        self.assertAlmostEqual(x, 769, delta=1)
        self.assertAlmostEqual(y, 422, delta=1)

    def test_flat_images(self):
        a = np.full((384, 512), 80, np.uint8)
        frame = {"gray": a, "pixel_um": 2.5, "x_um": 0, "y_um": 150}
        for task in wires.TASKS:
            self.assertEqual(wires.windows([frame], task), [])
            result = wires.detect(a, 0.12, task)
            self.assertFalse(result["accepted"])
            self.assertFalse(result.get("refine"))

    def test_joint_window_plan(self):
        for task in wires.TASKS:
            with patch.object(wires, "_bands", return_value=(0.9, 16, -30, 0, 400)):
                plan = wires.windows([{}, {}], task)
            self.assertEqual(len(plan), 5)
            self.assertEqual(len(set(plan)), 5)
            self.assertTrue(all(x == -7 and width == 122 for x, _, width in plan))
            ys = sorted(y for _, y, _ in plan)
            self.assertLess(ys[0] - 0.75 * 122 / 2, -200)
            self.assertGreater(ys[-1] + 0.75 * 122 / 2, 200)
            self.assertLess(max(np.diff(ys)), 0.75 * 122)

    def test_bad_tasks(self):
        with self.assertRaises(ValueError):
            wires.windows([], "unrecognized")
        with self.assertRaises(ValueError):
            wires.detect(np.zeros((10, 10), np.uint8), 0.1, "unknown")

    @unittest.skipUnless(
        (ARCHIVE / "task_04" / "frames.json").exists(), "optional archived surveys"
    )
    def test_native_coverage(self):
        for index in [4, 5]:
            directory = ARCHIVE / f"task_{index:02}"
            surveys = [
                dict(f, gray=cv2.imread(str(directory / (f["id"] + ".png")), 0))
                for f in json.loads((directory / "frames.json").read_text())
                if f["role"] in ("survey", "supplement")
            ]
            plan = wires.windows(surveys, "open_track")
            self.assertEqual(plan, wires.windows(surveys, "short_circuit"))
            self.assertEqual(len(plan), 5)
            ref = json.loads((directory / "evaluator.json").read_text())
            self.assertTrue(
                any(
                    abs(x + ref["site_x_um"]) < 0.5 * w
                    and abs(y + ref["site_z_um"]) < 0.375 * w
                    for x, y, w in plan
                )
            )

    @unittest.skipUnless(
        (DETAILS / "d4_0_122.json").exists(), "optional native development frames"
    )
    def test_native_detector_locations(self):
        for path in sorted(DETAILS.glob("d*.json")):
            with self.subTest(path=path.name):
                m = json.loads(path.read_text())
                a = cv2.imread(str(path.with_suffix(".png")), 0)
                p = m["pixel_um"]
                task = wires.TASKS[int(path.name[1]) - 4]
                result = wires.detect(a, p, task)
                self.assertTrue(result["accepted"] or result.get("refine"))
                predicted = np.array([m["x_um"], m["y_um"]]) - p * np.array(
                    [result["x"] - a.shape[1] / 2, result["y"] - a.shape[0] / 2]
                )
                self.assertLess(np.linalg.norm(predicted - m["reference"]), 0.5)


if __name__ == "__main__":
    unittest.main()
