"""Check action convention and prediction isolation without SEM access."""

import unittest

import numpy as np

from v3_transfer import sample, scores, validate


class TransferTests(unittest.TestCase):
    def test_signed_stage_motion(self):
        y, x = np.mgrid[:192, :256]
        image = (x + 2 * y) * 257.0
        center = sample(image, 0.0, 0.0, 256, 2.0)
        moved = sample(image, 16.0, 4.0, 256, 2.0)
        self.assertEqual(moved.shape, (96, 96))
        np.testing.assert_allclose(moved, center - 24.0)
        with self.assertRaises(ValueError):
            sample(image, 200.0, 0.0, 256.0, 2.0)

    def test_seed_isolation(self):
        seeds = np.repeat(np.arange(7), 2)
        zooms = np.tile([1.3, 17], 7)
        rng = np.random.default_rng(31)
        geometry = rng.normal(size=(14, 4, 3, 3))
        truth = rng.normal(size=geometry.shape)
        pred, prior, folds = validate(seeds, zooms, geometry, truth)
        truth[seeds == 4] *= 1000
        again, avg, _ = validate(seeds, zooms, geometry, truth)
        np.testing.assert_array_equal(pred[seeds == 4], again[seeds == 4])
        np.testing.assert_array_equal(prior[seeds == 4], avg[seeds == 4])
        self.assertEqual(len(folds), 14)
        for row in folds:
            self.assertNotIn(row["held_out"], row["training_seeds"])
            self.assertEqual(len(row["training_seeds"]), 6)

    def test_constant_identity(self):
        geometric = np.ones((14, 8, 3, 3))
        pred, _, _ = validate(
            np.repeat(np.arange(7), 2), np.tile([1.3, 17], 7), geometric, geometric
        )
        sq, cos = scores(pred, geometric)
        np.testing.assert_allclose(sq, 0.0)
        np.testing.assert_allclose(cos, 1.0)


if __name__ == "__main__":
    unittest.main()
