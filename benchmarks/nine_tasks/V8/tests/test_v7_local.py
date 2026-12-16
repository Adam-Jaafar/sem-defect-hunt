"""Unit checks use empty control buffers. Native runs require a pinned offline engine."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sem_defect_hunt.v7.local import (
    _SURVEY,
    LocalOptics,
    _Camera,
    capture_pair,
    check_pair,
    trial_seed,
)


class TestLocalSurveys(unittest.TestCase):
    def setUp(self):
        self.cam = LocalOptics(".", "mems", 415)
        self.cam._page = Mock()

    def test_seeds_are_distinct(self):
        ids = {trial_seed(rep, task) for rep in range(1, 11) for task in range(1, 10)}
        self.assertEqual((min(ids), max(ids), len(ids)), (1160101, 1161009, 90))
        for bad in [(0, 1), (1, 0), (11, 1), (3, 10), (1, 1.2), (True, 2)]:
            with self.assertRaises(ValueError):
                trial_seed(*bad)

    def test_public_distance_drives_focus(self):
        for task in range(1, 10):
            for seed in (1160101, 1161009):
                # An opaque object would fail on any attempt to read coordinates.
                marker = object()
                self.cam._page.evaluate.side_effect = [marker, 0.010]
                self.assertIs(self.cam.prepare(task, seed), marker)
                self.assertAlmostEqual(
                    self.cam._focus, 0.009918 if task in (6, 7, 9) else 0.009912
                )
                self.assertEqual(
                    (self.cam._x, self.cam._y, self.cam._width), (0, 0, 1270)
                )
                self.assertNotIn(marker, self.cam.__dict__.values())

    def test_only_specified_panels_use_single_step(self):
        with patch.object(_Camera, "acquire", return_value="settled") as slow:
            for x, y, w, q, t in [
                (0, 0, 1270, False, 0),
                (0, 150, 100, False, 0),
                (0, -150, 1270, True, 0),
                (1, 150, 1270, False, 0),
                (0, 150, 1270, False, 15),
            ]:
                self.assertEqual(self.cam.acquire(x, y, w, q, t), "settled")
            self.assertEqual(slow.call_count, 5)
        self.assertEqual(_SURVEY.count("s.step("), 1)

    def test_incomplete_capture_stays_private(self):
        cam = Mock()
        cam.acquire.side_effect = RuntimeError("Incomplete raster")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                capture_pair(cam, Path(td), 1, 1)
            self.assertFalse((Path(td) / "R01" / "T01").exists())

    def test_fail_on_wrong_seed(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "evaluator.json").write_text(json.dumps({"seed": 7, "task": 1}))
            (folder / "frames.json").write_text("[]")
            with self.assertRaises(ValueError):
                check_pair(folder, 9, 1)

    def test_stale_chunk_rejected(self):
        cam = self.cam
        cam._page.evaluate.side_effect = [None, 0.01]
        cam.prepare(3, 1160103)

        def reply(script, controls):
            self.assertEqual(script, _SURVEY)
            return {
                "applied": controls,
                "read": {
                    "focus": 0.009912,
                    "hfw": 0.00127,
                    "mag": 100,
                    "dwell": 1.5e-6,
                    "stage": {"x": 0, "y": -150e-6, "tilt": 0},
                },
                "chunk": {"frame": 0, "settings": controls},
            }

        cam._page.evaluate.side_effect = reply
        with self.assertRaisesRegex(RuntimeError, "Stale"):
            cam.acquire(0, -150, 1270)
        self.assertEqual(cam.stats["frames"], 0)

    @unittest.skipUnless(os.getenv("SEM_STANDALONE_DIR"), "Needs cached native engine")
    def test_native_pair_and_resume(self):
        with (
            tempfile.TemporaryDirectory() as td,
            LocalOptics(
                os.environ["SEM_STANDALONE_DIR"], "mems", 414, os.getenv("SEM_CHROMIUM")
            ) as cam,
        ):
            root = Path(td)
            capture_pair(cam, root, 1, 1)
            capture_pair(cam, root, 1, 1)
            self.assertEqual(cam.stats["frames"], 2)
            self.assertEqual(cam.stats["requests"], 0)
            folder = root / "R01" / "T01"
            (folder / "F001.png").write_bytes(b"")
            with self.assertRaises(ValueError):
                check_pair(folder, trial_seed(1, 1), 1)


if __name__ == "__main__":
    unittest.main()
