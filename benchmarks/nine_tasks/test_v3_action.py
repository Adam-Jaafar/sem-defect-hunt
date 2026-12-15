"""No trained weights, original scans or connection are required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from v3_action import MOVES, ActionHead, Navigator, grids, select, supervision


class FakePolicy:
    def __call__(self, image, kind):
        score = image.float().mean((1, 2))
        prediction = torch.zeros(len(score), 48, 12, 12)
        heat = torch.zeros(len(score), 12, 12)
        return score, heat, None, prediction


class ActionTests(unittest.TestCase):
    def test_registration(self):
        mesh = grids(96)
        self.assertEqual(list(mesh.shape), [10, 96, 96, 2])
        self.assertLessEqual(float(mesh.abs().max()), 1.0)
        yy, xx = torch.meshgrid(torch.arange(96.0), torch.arange(96.0), indexing="ij")
        base = torch.stack([xx, yy])[None].expand(10, -1, -1, -1)
        im = F.grid_sample(base, mesh, align_corners=False, padding_mode="border")
        self.assertTrue(torch.allclose(im[0], base[0], atol=2e-5))
        self.assertTrue(
            torch.allclose(
                im[:, :, 1:-1, 1:-1].mean((2, 3)), torch.tensor(MOVES)[:, :2], atol=1e-4
            )
        )
        self.assertAlmostEqual(
            float(im[1, 0, 0, -2] - im[1, 0, 0, 1]), 93 / 1.5, places=4
        )

    def test_labels(self):
        mask = torch.zeros(2, 96, 96)
        mask[0, 23:39, 23:39] = 1
        targets = supervision(mask)
        self.assertEqual(targets[1].sum(), 0)
        self.assertEqual(targets[0, 0, 0], 1)
        self.assertEqual(targets[0, -1, 0], 0)
        self.assertEqual(int(targets[0, :, 1].argmax()), 1)

    def test_conservative_zoom(self):
        logits = torch.full((5, 10, 2), -6.0)
        logits[:, 0] = torch.tensor([6.0, 0.0])
        logits[:, 3] = torch.tensor([6.0, 4.0])
        logits[3, 3, 0] = 1.0
        logits[4, 3, 1] = 0.03
        scores = torch.tensor([3.0, -1.0, 3.0, 3.0, 3.0])
        kinds = torch.tensor([1, 2, 7, 1, 3])
        chosen, _, _ = select(logits, scores, kinds)
        self.assertEqual(chosen.tolist(), [3, 0, 0, 0, 0])

    def test_rank_and_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.pt"
            torch.save(ActionHead().state_dict(), path)
            policy = Navigator([FakePolicy()], path)
            lo = np.broadcast_to(np.array([2, 2, 10, 4])[:, None, None], (4, 48, 48))
            one = policy.plan(lo, 5)
            batch = policy.plan_batch(np.stack([lo, lo]), [5, 7])
            self.assertEqual([r["field"] for r in one], [2, 3, 0, 1])
            np.testing.assert_allclose(
                [r["utility"] for r in one], [r["utility"] for r in batch[0]], atol=2e-6
            )
            self.assertTrue(all(r["zoom"] == 1 for r in batch[1]))
            with self.assertRaises(ValueError):
                policy.plan(lo, 8)
            with self.assertRaises(ValueError):
                policy.plan(lo[:3], 2)


if __name__ == "__main__":
    unittest.main()
