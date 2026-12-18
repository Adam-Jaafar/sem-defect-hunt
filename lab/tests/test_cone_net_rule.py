"""nj_cone angle_net: the network answers when confident or when the formula has none; a failure keeps the formula."""
import math
import types
import unittest
from unittest import mock

import numpy as np

from lab.policies.nj_cone import DEFAULTS, _Run


def run_with(est, formula, frames=5):
    r = _Run.__new__(_Run)
    r.p = {**DEFAULTS, "angle_net": "/nonexistent.pt"}
    r.log = []
    r._net_frames = [np.zeros((768, 1024), np.uint8)] * frames
    with mock.patch("lab.recog.cone_net.estimate", est):
        return r._net_answer(formula), r.log


class TestConeNetRule(unittest.TestCase):
    def test_confident_network_wins(self):
        v, log = run_with(lambda p, f: (math.radians(5.0), -1.7, 8), math.radians(6.0))
        self.assertAlmostEqual(math.degrees(v), 5.0)
        self.assertEqual(log[-1]["used"], "net")

    def test_unsure_network_keeps_formula(self):
        v, log = run_with(lambda p, f: (math.radians(5.0), -0.3, 8), math.radians(6.0))
        self.assertAlmostEqual(math.degrees(v), 6.0)
        self.assertEqual(log[-1]["used"], "formula")

    def test_no_formula_takes_network(self):
        v, _ = run_with(lambda p, f: (math.radians(5.5), -0.3, 8), None)
        self.assertAlmostEqual(math.degrees(v), 5.5)

    def test_failure_and_few_frames_keep_formula(self):
        def boom(p, f):
            raise RuntimeError("no torch")

        v, log = run_with(boom, math.radians(6.0))
        self.assertAlmostEqual(math.degrees(v), 6.0)
        self.assertIn("angle_net_error", log[-1])
        v, _ = run_with(lambda p, f: (math.radians(5.0), -1.7, 8), math.radians(6.0), frames=2)
        self.assertAlmostEqual(math.degrees(v), 6.0)

    def test_off_by_default(self):
        self.assertIsNone(DEFAULTS["angle_net"])


if __name__ == "__main__":
    unittest.main()
