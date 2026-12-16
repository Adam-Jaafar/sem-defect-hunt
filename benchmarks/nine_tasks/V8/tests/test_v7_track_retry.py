"""Optional development replay of the ten archived V7 ASIC searches.

Set SEM_V7_REPLAY to the earlier run archive containing runs/R01...R10,
live and live_final. This replay is for regression checks on known cases.
"""

import json
import math
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt.v7 import track_retry, wires

ROOT = Path(os.environ.get("SEM_V7_REPLAY", "/tmp/v7data"))


def _frames(folder):
    for frame in json.loads((folder / "frames.json").read_text()):
        if frame["role"] != "detail" or frame["sample"] != "asic":
            continue
        gray = cv2.imread(str(folder / (frame["id"] + ".png")), cv2.IMREAD_GRAYSCALE)
        stage_wd = frame["readouts"]["stage"]["wd"]
        pitch = frame["pixel_um"] * (1 + (stage_wd - frame["focus_mm"] * 0.001) / 0.04)
        yield frame, gray, pitch


class TestRetryRules(unittest.TestCase):
    def test_reuses_prior_decisions_and_windows(self):
        self.assertIs(wires.windows, track_retry.windows)
        for decision in [dict(accepted=True), dict(accepted=False, refine=True)]:
            with patch.object(wires, "detect", return_value=decision):
                self.assertIs(track_retry.detect(None, 0.1, "open_track"), decision)

    def test_other_tasks_not_reinterpreted(self):
        decision = dict(accepted=False)
        with patch.object(wires, "detect", return_value=decision):
            self.assertIs(track_retry.detect(None, 0.1, "short_circuit"), decision)

    def test_flat_image_remains_unresolved(self):
        for dtype in (np.uint8, np.uint16):
            a = np.full((60, 84), 77, dtype)
            result = track_retry.detect(a, 0.08, "open_track")
            self.assertFalse(result["accepted"])
            self.assertFalse(result.get("refine"))


@unittest.skipUnless(
    (ROOT / "runs/R10/T04/frames.json").exists(), "Optional V7 archive absent"
)
class TestArchivedTracks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = cv2.getNumThreads()
        cv2.setNumThreads(1)

    @classmethod
    def tearDownClass(cls):
        cv2.setNumThreads(cls.old_threads)

    def test_locations_from_native_frames(self):
        seen = accepted = refinements = 0
        for n in range(1, 11):
            path = ROOT / "runs" / f"R{n:02}" / "T04"
            estimates = []
            for frame, a, pitch in _frames(path):
                result = track_retry.detect(a, pitch, "open_track")
                seen += 1
                refinements += int(bool(result.get("refine")))
                if result["accepted"]:
                    estimates.append(
                        (
                            frame["x_um"]
                            - (result["x"] + 0.5 - a.shape[1] / 2) * pitch,
                            frame["y_um"]
                            - (result["y"] + 0.5 - a.shape[0] / 2) * pitch,
                        )
                    )
            ref = json.loads((path / "evaluator.json").read_text())
            with self.subTest(run=n):
                self.assertEqual(len(estimates), 1)
                x, y = estimates[0]
                self.assertLessEqual(
                    math.hypot(x + ref["site_x_um"], y + ref["site_z_um"]), 1.0
                )
                accepted += 1
        self.assertEqual((seen, accepted, refinements), (37, 10, 3))

    def test_other_task_frames(self):
        seen = 0
        for n in range(1, 11):
            for frame, a, pitch in _frames(ROOT / "runs" / f"R{n:02}" / "T05"):
                result = track_retry.detect(a, pitch, "open_track")
                self.assertFalse(
                    result["accepted"] or result.get("refine"), (n, frame["id"])
                )
                seen += 1
        self.assertEqual(seen, 33)

    @unittest.skipUnless(
        (ROOT / "live_final/frames.json").exists(), "Optional live captures absent"
    )
    def test_archived_live_asic_controls(self):
        # The sandbox provides no truth labels. This checks alarm counts only.
        seen = 0
        for source in ["live", "live_final"]:
            for frame, a, pitch in _frames(ROOT / source):
                result = track_retry.detect(a, pitch, "open_track")
                self.assertFalse(
                    result["accepted"] or result.get("refine"), (source, frame["id"])
                )
                seen += 1
        self.assertEqual(seen, 10)


if __name__ == "__main__":
    unittest.main()
