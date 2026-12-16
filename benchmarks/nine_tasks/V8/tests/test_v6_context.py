"""Context score contract and optional checks on original reviewed detector crops."""
import os
from pathlib import Path
import sys
import unittest
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from sem_defect_hunt.v5.experts import TASKS
from sem_defect_hunt.v6.context import CLASSES, TASK_CONTEXT, ContextModel, canonical, features


class ContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = ContextModel()

    def test_task_mapping(self):
        self.assertEqual(set(TASK_CONTEXT), set(TASKS))
        self.assertEqual(set(TASK_CONTEXT.values()), set(CLASSES))
        for i, j in ((0, 1), (3, 4), (5, 6), (5, 8)):
            self.assertEqual(TASK_CONTEXT[TASKS[i]], TASK_CONTEXT[TASKS[j]])

    def test_abstain_on_bad_scale_low_information_and_unsupported_tasks(self):
        for shape in ((96, 96), (0, 0), (22, 22), (96, 256)):
            a = np.full(shape, 100, dtype=np.uint8)
            for name in (*TASKS, "other"):
                self.assertEqual(self.model.score(a, name), .5)
        for bad in (np.empty((96, 96, 3), np.uint8), np.empty((128, 128), np.float32)):
            with self.assertRaises(ValueError):
                canonical(bad)

    def test_forest_integrity(self):
        d = self.model
        self.assertEqual(len(d._roots), 128)
        self.assertEqual(d._support.shape, (612, 94))
        self.assertTrue(np.all(d._spread > 0))
        self.assertLess(int(d._split.max()), d._support.shape[1])
        self.assertGreater(d._radius2, 0)
        for node in (d._left, d._right):
            self.assertTrue((node[d._split >= 0] > np.flatnonzero(d._split >= 0)).all())
        np.testing.assert_allclose(d._votes.sum(axis=1), 1., atol=1e-6)

    def test_original_sandbox_example(self):
        data = Path(os.environ.get("SEM_CONTEXT_DATA", ROOT.parent/"v3"/"survey"/"out"))
        source = data / "SEM_Training_Data.zip"
        if not source.exists():
            self.skipTest("Separate sandbox crop collection unavailable")
        with zipfile.ZipFile(source) as z:
            file = next(name for name in z.namelist()
                        if "/crops/fresh/tracks/F0035_" in name and name.endswith(".png"))
            a = cv2.imdecode(np.frombuffer(z.read(file), np.uint8), cv2.IMREAD_GRAYSCALE)
        original = a.copy()
        self.assertEqual(len(features(canonical(a))), 94)
        votes, use = self.model.classify(a)
        self.assertTrue(use)
        self.assertEqual(max(votes, key=votes.get), "tracks")
        self.assertAlmostEqual(sum(votes.values()), 1., places=5)
        self.assertGreater(self.model.score(a, "open_track"), .5)
        self.assertEqual(self.model.score(a, "open_track"), self.model.score(a, "short_circuit"))
        self.assertLess(self.model.score(a, "cracked_pad"), .5)
        self.assertEqual(self.model.score(a, "unknown"), .5)
        np.testing.assert_array_equal(a, original)
