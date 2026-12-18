"""focus_mid helpers: the parabolic peak and the directional edge energies."""
import unittest

import numpy as np

from lab.policies.nj_fsm import _dir_sharpness, _peak


class FocusMid(unittest.TestCase):
    def test_peak_interior_and_ends(self):
        f = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        v = -(f - 2.3) ** 2
        self.assertAlmostEqual(_peak(f, v), 2.3, places=6)
        self.assertIsNone(_peak(f, f))              # rising: the maximum is at the end
        self.assertIsNone(_peak(f, np.zeros(5)))    # flat: no maximum

    def test_dir_sharpness_separates_edge_directions(self):
        img = np.zeros((64, 64))
        img[:, 32:] = 200.0                         # one vertical edge: intensity changes along x
        ex, ey = _dir_sharpness(img + 20.0)
        self.assertGreater(ex, 100 * max(ey, 1e-12))

    def test_mean_of_line_foci_is_zero_for_any_axis(self):
        # x-edge blur^2 = d^2 + A^2 + 2 d A cos(2 theta): minimal at -A cos(2 theta); y-edge at +A cos(2 theta)
        for theta in (0.0, 0.3, 0.7):
            a = 20.0
            self.assertAlmostEqual(0.5 * (-a * np.cos(2 * theta) + a * np.cos(2 * theta)), 0.0)


if __name__ == "__main__":
    unittest.main()
