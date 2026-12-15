"""Small deterministic tests. No connection and no learned weights are needed."""

import unittest

import numpy as np
import torch

from compare_intent import choose
from intent import Policy, capacities, excitation, transmission
from particle_policy import agreement, stage, verify_rim


class Checks(unittest.TestCase):
    def test_geometry(self):
        rng = torch.Generator().manual_seed(310)
        x = torch.randn(80, 17, generator=rng, dtype=torch.float64)
        self.assertAlmostEqual(excitation(x).item(), excitation(3 * x).item(), places=6)
        self.assertLess(excitation(x + 8), excitation(x))
        self.assertGreater(transmission(x, x).item(), 0.98)
        self.assertAlmostEqual(transmission(x, x).item(), transmission(2 * x, x).item(), places=6)
        self.assertEqual(excitation(torch.ones_like(x)).item(), 0)

    def test_supply_gradients(self):
        z = torch.randn((64, 16), generator=torch.Generator().manual_seed(73), requires_grad=True)
        h = (z + 12).detach().requires_grad_(True)
        _reg, penalty, _demand, _ex, _tr = capacities(h, z)
        self.assertGreater(penalty.item(), 0)
        penalty.backward()
        self.assertIsNone(z.grad)
        self.assertTrue(torch.isfinite(h.grad).all() and h.grad.abs().sum() > 0)
        uniform = torch.cat([torch.eye(8), -torch.eye(8)]) * 3
        self.assertAlmostEqual(float(capacities(uniform, torch.zeros_like(uniform))[1]), 0.0)

    def test_tile_choice(self):
        order, pick, score = choose([0.7, 0.3, 0.8, 0.6], np.array([0.5, 0.9, 0.4, 100]))
        self.assertEqual(order.tolist(), [[2, 0]])
        self.assertEqual(pick.tolist(), [0])
        self.assertAlmostEqual(score[0], 0.5)

    def test_one_zoom(self):
        order, pick, score = choose([0.7, 0.3, 0.8, 0.6], np.array([0.5, 0.9, 0.4, 100]), 1)
        self.assertEqual(order.tolist(), [[2]])
        self.assertEqual(pick.tolist(), [2])
        self.assertAlmostEqual(score[0], 0.4)

    def test_goal_and_view(self):
        model = Policy().eval()
        x = torch.zeros(4, 48, 48)
        scores, heat, _, _ = model(x, torch.arange(4))
        self.assertEqual(heat.shape, (4, 12, 12))
        self.assertTrue(torch.isfinite(scores).all())

    def test_single_frame(self):
        read = {"pixel": 0.064e-6, "stage": {"x": 0.0, "y": 0.0}}
        xy = stage({"u": 522, "v": 364}, read)
        self.assertTrue(np.allclose(xy, [-0.64, 1.28]))
        y, x = np.mgrid[:768, :1024]
        a = np.uint16(53000 * np.exp(-0.5 * ((np.hypot(x - 516, y - 382) - 150.0) / 3.0) ** 2))
        rim = verify_rim(a, read)
        self.assertTrue(rim["ok"])
        self.assertLess(abs(rim["diam"] - 19.2), 0.15)
        self.assertTrue(agreement(rim, rim)["repeatable"])
        self.assertFalse(agreement(rim, dict(rim, x=5))["repeatable"])
        self.assertFalse(agreement(None, rim)["repeatable"])
        self.assertFalse((verify_rim(np.zeros_like(a), read) or {}).get("ok", False))


if __name__ == "__main__":
    unittest.main()
