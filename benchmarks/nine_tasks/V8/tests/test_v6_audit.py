"""Test audit arithmetic, data separation and model input boundaries."""

import csv
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from sem_defect_hunt.v6.audit import (
    Field,
    _same_pitch,
    grade,
    inspect,
    native_cases,
    release_cases,
    run,
    strip_bounds,
    summarize,
)


class TestAudit(unittest.TestCase):
    def setUp(self):
        # Blank buffers for interface checks only. No detector is trained or run.
        self.field = Field(
            "release",
            1,
            "dummy",
            "unused.png",
            "unused",
            np.zeros((32, 64), np.uint8),
            0.25,
            10,
            10,
            8,
            strip=(32, 64),
        )
        self.result = {"accepted": True, "x": 10, "y": 10}

    def test_location_thresholds(self):
        for task, microns in enumerate([2, 2, 2, 1, 0.5, 0.8, 0.8, 0.25], 1):
            f = replace(self.field, task=task, value=8)
            x = 10 + microns / 0.25
            ans = {**self.result, "x": x, "unit": "um", "value": 8}
            self.assertEqual(grade(f, "v6", ans, 0)["hit"], 1)
            self.assertEqual(grade(f, "v6", {**ans, "x": x + 0.01}, 0)["hit"], 0)
            self.assertEqual(grade(f, "v6", {**ans, "accepted": False}, 0)["hit"], 0)

    def test_measurements_need_correct_site_and_units(self):
        for task, limit in [(2, 0.05), (7, 0.03)]:
            f = replace(self.field, task=task, value=8)
            ans = {**self.result, "value": 8 * (1 + limit), "unit": "um"}
            self.assertEqual(grade(f, "v6", ans, 0)["hit"], 1)
            for mod in [
                {"unit": "nm"},
                {"x": None},
                {"value": np.nan},
                {"value": 8 * (1 + limit + 0.001)},
            ]:
                self.assertEqual(grade(f, "v6", {**ans, **mod}, 0)["hit"], 0)

    def test_missing_views_count_as_unsolved(self):
        f = replace(self.field, task=9, value=0.1, strip=None)
        p = replace(f, tilts=(f.gray, f.gray.copy()))
        result = {"accepted": True, "unit": "rad", "value": 0.12}
        rows = [grade(inp, "v5", result, 0) for inp in (f, p)]
        self.assertEqual([r["hit"] for r in rows], [0, 1])
        self.assertEqual(grade(p, "v5", {**result, "value": 0.121}, 0)["hit"], 0)
        total = summarize(rows)[0]
        self.assertEqual((total["hits"], total["n"], total["evaluable_n"]), (1, 2, 1))

    def test_control_strip(self):
        for start, end in [(20, 50), (400, 450), (180, 320), (125, 338)]:
            left, right = strip_bounds(start, end, 512)
            self.assertTrue(left >= end or right <= start)
            self.assertLessEqual(right - left, 256)
        with self.assertRaises(ValueError):
            strip_bounds(200, 199, 512)

    def test_no_truth_or_shared_memory(self):
        calls = []

        def model(gray, pitch, task, *, version, tilts):
            self.assertEqual((pitch, task, tilts), (0.25, "loose_particle", None))
            self.assertEqual(gray.dtype, np.uint8)
            self.assertTrue(np.all(gray == 0))
            calls.append((version, gray.shape))
            gray[:] = 1
            return self.result

        fields = list(inspect(self.field, model))
        self.assertEqual(len(calls), 4)
        self.assertEqual([r["hit"] for r in fields], [1, 1, 0, 0])
        self.assertEqual(fields[-1]["pred_x_px"], 42)
        self.assertIsNone(fields[-1]["truth_x_px"])
        self.assertFalse(self.field.gray.any())
        self.assertTrue(all(g["off_target_alarms"] == 1 for g in summarize(fields)))

    def test_leakage_guards(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(
                list(
                    release_cases(root, [{"split": "train"}, {"split": "validation"}])
                ),
                [],
            )
            for seed, case in [("77", "1_2"), ("34", "9_101")]:
                with (root / "index.csv").open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["seed", "case"])
                    writer.writerow([seed, case])
                with self.assertRaises(ValueError):
                    list(native_cases(root, {"77"}))

    def test_mixed_partitions_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "index.csv").write_text("split\nprimary\nconfirmation\n")
            (root / "manifest.csv").write_text("seed\n77\n")
            with self.assertRaisesRegex(ValueError, "Mixed"):
                run(root, root, root, lambda *a: self.fail("Model must be isolated"))

    def test_no_extrapolation(self):
        ramp = np.arange(32 * 64, dtype=np.uint8).reshape(32, 64)
        self.assertTrue(np.array_equal(ramp, _same_pitch(ramp, 0.07, 0.07)))
        with self.assertRaises(ValueError):
            _same_pitch(ramp, 0.06, 0.07)
        with self.assertRaises(ValueError):
            _same_pitch(ramp, 0.08, 0.07)


if __name__ == "__main__":
    unittest.main()
