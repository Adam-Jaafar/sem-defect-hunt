"""Offline policy contract tests. No scans, checkpoints or training data needed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from final_replay import SIZES, VISUAL, evaluate, orders, predict


class External:
    guide = VISUAL
    check = False

    def __init__(self):
        self.calls = []

    def segment(self, image, kind):
        self.calls.append((image.item(), kind.item()))
        return image, float(image.item())


class Replay(unittest.TestCase):
    def test_only_requested_fields_and_winning_angle(self):
        # The largest pixel / score in each group is deliberately unrequested.
        data = {
            "lo": np.zeros(36),
            "hi": np.arange(36),
            "alt": np.arange(36) + 100,
            "kind": np.repeat([0] * 8 + [7], 4),
        }
        for task, calls in [(1, [(2, 0), (0, 0)]), (9, [(34, 7), (32, 7), (134, 7)])]:
            model = External()
            with patch("readout.measure", return_value=(4.5, 5.5, 0.17, None)):
                row, cv, timing = predict(model, data, task, (calls[0][0], 1.0), (2, 0))
            self.assertEqual(model.calls, calls)
            self.assertEqual((row["order"], row["tile"]), ("3-1", 3))
            self.assertEqual(row["alarm"], 0)  # threshold is strict
            self.assertIsNone(cv)
            self.assertEqual(timing["verify"], 0)
            if task == 9:
                self.assertEqual(row["value"], 0.17)
            else:
                self.assertTrue(np.isnan(row["value"]))
                self.assertEqual(timing["second_angle"], 0)

    def test_visual_choices(self):
        rows = [f"{s},{t},4-1" for s, n in SIZES.items() for t in range(1, n + 1)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "visual.csv"
            self.assertEqual(orders(path), {})
            for replacement in ([], [rows[0], rows[0]], ["nine,1,4-4"], ["nine,1,3-5"]):
                path.write_text("split,task,order\n" + "\n".join(replacement + rows[1:]))
                with self.assertRaises(ValueError):
                    orders(path)
            path.write_text("split,task,order\n" + "\n".join(rows))
            self.assertEqual(orders(path)["untouched", 3], (3, 0))

    def test_scoring_units_and_missing_targets(self):
        truth = np.array([[40, 45, 20.0]] * 4)
        row = {"task": 2, "order": "4-1", "tile": 1, "value": 20.5, "x": 40, "y": 47, "alarm": 1}
        result = evaluate(row, 0, truth)
        self.assertEqual(result["error"], 2.5)
        self.assertEqual((result["first"], result["visited"], result["success"]), (0, 1, 1))
        self.assertEqual(evaluate({**row, "task": 1}, 0, truth)["error"], 1.3)
        self.assertFalse(evaluate({**row, "alarm": 0}, 0, truth)["success"])
        for target in (3, -1):
            result = evaluate(row, target, truth)
            self.assertTrue(np.isnan(result["error"]))
            self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
