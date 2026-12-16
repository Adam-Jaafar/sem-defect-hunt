"""V5 detector contracts and separation of evaluation from training."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import cv2
    import torch  # noqa: F401
except ImportError as e:
    raise unittest.SkipTest(f"V5 detector dependency unavailable: {e}") from e
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sem_defect_hunt.v5.vision import UNetDetector, encode
from sem_defect_hunt.v5.window_eval import calibrate, load_rows


class DetectorTests(unittest.TestCase):
    def test_seed_grouping_rejects_cross_split_leakage(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp_path = Path(directory.name)
        file = tmp_path / "SEM_Seed_Splits.csv"
        file.write_text("specimen_seed,split\n1543,train\n1543,test\n")
        with self.assertRaisesRegex(ValueError, "seed"):
            load_rows(tmp_path)
        file.write_text("specimen_seed,split\n1543,train\n1543,train\n1544,test\n")
        assert len(load_rows(tmp_path)) == 3

    def test_peak_cutoff_uses_localization_and_rejects_weak_background(self):
        records = [
            dict(window="positive", peak=0.5, argmax_hit=False),
            dict(window="positive", peak=0.8, argmax_hit=True),
            dict(window="background", peak=0.4, argmax_hit=False),
            dict(window="background", peak=0.6, argmax_hit=False),
        ]
        assert calibrate(records, 0.3) == 0.8
        assert calibrate(records, 0.9) == 0.9

    def test_encoding_contract_rejects_bad_dimensions(self):
        for bad in (
            np.empty((0, 5), np.uint8),
            np.empty((32, 32, 3), np.uint8),
            np.empty((16, 16), np.float32),
        ):
            with self.assertRaises(ValueError):
                encode(bad)

    def test_unet_on_archived_sem_pixels(self):
        example = ROOT / "data" / "samples" / "resist_bridge.png"
        if not example.exists():
            self.skipTest("Optional repository SEM example is absent")
        image = cv2.imread(str(example), cv2.IMREAD_GRAYSCALE)
        detector = UNetDetector()
        assert 0 < detector.threshold <= detector.peak_threshold <= 1
        before = image.copy()
        for h, w in [(288, 384), (283, 379), (17, 8)]:
            crop = image[181 : 181 + h, 251 : 251 + w]
            pred = detector.predict(crop)
            assert pred.shape == crop.shape
            assert pred.dtype == np.float32 and 0 <= pred.min() <= pred.max() <= 1
            np.testing.assert_array_equal(pred, detector.predict(crop.copy()))
        np.testing.assert_array_equal(image, before)
