"""Decision and leakage tests. No service access or fitted weights required."""

import unittest
from unittest.mock import patch

import numpy as np

from v3_audit import wilson
from v3_policy import CENTER, FULL, STOP, A, J, backproject, crop_pose, decide, pair
from v3_score import task_for
from v3_sensitivity import degrade


class Tests(unittest.TestCase):
    def test_route_validation(self):
        self.assertRaises(ValueError, pair, [0, 0])
        self.assertRaises(ValueError, pair, [2, 4])
        self.assertEqual(task_for("legacy", 16), 8)
        self.assertEqual(task_for("rotation", 1799), 9)

    def test_reframe(self):
        y, x = np.mgrid[:96, :96].astype("f")
        view = crop_pose(2 * y + x, (31.5, 63.5, 1.5))
        u, v = backproject(44, 57, (31.5, 63.5, 1.5))
        self.assertAlmostEqual(view[57, 44], u + 2 * v, places=4)
        self.assertTrue(np.array_equal(x, crop_pose(x, CENTER)))

    def test_scale_and_noise(self):
        a = np.zeros((4, 48, 48), dtype="u1")
        a[:, ::2, ::2] = 80
        self.assertTrue((degrade(a, True, False) == 20).all())
        self.assertTrue(
            np.array_equal(degrade(a, False, True), degrade(a, False, True))
        )
        self.assertTrue(np.array_equal(a, degrade(a, False, False)))

    def test_early_stop_and_fallback(self):
        route = [{"field": 2, "x": 31.5, "y": 31.5, "zoom": 1.5}, {"field": 1}]

        def check(method, task, strong):
            calls = []

            def fetch(field, pose, tilt):
                calls.append((field, pose, tilt))
                img = np.ones((96, 96), dtype="u1")
                return img, img, float(1 if field == 2 else 5)

            result = {
                "ok": True,
                "strong": strong,
                "strength": 2.0,
                "test": "mock",
                "x": 47.5,
                "y": 47.5,
                "value": 0.0,
            }
            with patch("v3_policy.confirm", return_value=result):
                row = decide(method, task, route, fetch, (0.0, 0.0), {})
            return row, calls

        r, c = check(A, 3, True)
        self.assertEqual(c, [(2, (31.5, 31.5, 1.5), False)])
        self.assertEqual((r["tile"], r["x"], r["y"]), (3, 31.5, 31.5))
        for method in [STOP, FULL, J]:
            r, c = check(method, 4, True)
            self.assertEqual(len(c), 1 if method == STOP else 2)
            self.assertEqual(c[0][1], CENTER)
        r, c = check(A, 4, False)
        self.assertEqual(len(c), 2)
        self.assertEqual(r["tile"], 2)
        self.assertEqual(r["x"], 47.5)
        r, c = check(A, 7, True)
        self.assertEqual(c[0][1], CENTER)
        r, c = check(STOP, 9, True)
        self.assertEqual(c, [(2, CENTER, False), (2, CENTER, True)])
        self.assertEqual(r["scans"], 3)

    def test_intervals(self):
        self.assertLess(wilson(0, 900)[1], 0.005)
        self.assertGreater(wilson(894, 900)[0], 0.98)
