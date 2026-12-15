"""Metalens verification on procedural development scenes only."""

import unittest

import numpy as np
from scipy import ndimage as nd

from scenes import SCALE, field
from transfer import inject
from v3_lens import analyze


class LensChecks(unittest.TestCase):
    def check_square(self, image, truth, kind):
        prediction = analyze(image, kind)
        self.assertTrue(prediction["accept"])
        self.assertGreaterEqual(prediction["score"], 0.5)
        self.assertGreater(prediction["uncertainty"], 0)
        self.assertLess(
            np.hypot(prediction["x"] - truth[0], prediction["y"] - truth[1]), 1.0
        )
        if kind == 5:
            self.assertLess(abs(prediction["side"] * SCALE[kind] / truth[2] - 1), 0.03)
        return prediction

    def test_regular(self):
        rng = np.random.default_rng(37503)
        for kind in (4, 5):
            image, *_, truth = field(rng, kind, True)
            result = self.check_square(image, truth, kind)
            self.assertGreater(result["pitch"], 0)
            self.assertGreater(result["texture"], 0.45)
            self.assertFalse(analyze(field(rng, kind, False)[0], kind)["accept"])

    def test_irregular(self):
        rng = np.random.default_rng(37504)
        y, x = np.mgrid[0:96, 0:96]
        sample = 105 + 7 * np.sin(np.hypot(x - 4, y - 24) * 0.7)
        for kind in (4, 5):
            insert, _, truth = inject(rng, sample, kind)
            image = nd.gaussian_filter(insert, 0.64) + rng.normal(0, 3.4, x.shape)
            result = self.check_square(image.astype("u1"), truth, kind)
            self.assertEqual(result["pitch"], 0.0)

    def test_seams(self):
        y, x = np.mgrid[0:96, 0:96]
        for sample in (
            x * 0,
            80 + 40 * (y > 52),
            120 - 55 * (x > 40),
            60 + 55 * (abs(y - 38) < 9),
        ):
            for kind in (4, 5):
                prediction = analyze(sample.astype("u1"), kind)
                self.assertFalse(prediction["accept"])
                self.assertLess(prediction["score"], 0.5)

    def test_invalid(self):
        for image, k in (
            (np.zeros((48, 48)), 4),
            (np.ones((96, 96)), 1),
            (np.full((96, 96), np.nan), 5),
        ):
            with self.assertRaises(ValueError):
                analyze(image, k)


if __name__ == "__main__":
    unittest.main()
