"""Image-only particle checks and stage registration for the V7 search loop."""

import csv
import json
import math
from pathlib import Path
import sys
import unittest
import zipfile
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sem_defect_hunt.v7 import particles

DATA = ROOT.parent / "v6"
SANDBOX = ROOT.parent / "v3" / "survey" / "out"
LOCATE, MEASURE = particles.experts.TASKS[:2]


class ParticleTests(unittest.TestCase):
    def test_no_result_without_evidence(self):
        gray = np.full((128, 128), 80, np.uint8)
        for task in (LOCATE, MEASURE):
            self.assertFalse(particles.detect(gray, 0.1, task)["accepted"])
            self.assertNotIn("value", particles.detect(gray, 0.1, task))
            self.assertEqual(
                particles.windows([dict(gray=gray, pixel_um=2.0)], task), []
            )

    def test_invalid_request(self):
        a = np.zeros((32, 32), np.uint8)
        for pitch, task in (
            (float("nan"), LOCATE),
            (0.0, MEASURE),
            (0.1, "short_circuit"),
        ):
            with self.assertRaises(ValueError):
                particles.detect(a, pitch, task)

    def test_centres_and_duplicate_merging(self):
        frames = [
            dict(x_um=0.0, y_um=y, pixel_um=2.5, gray=np.zeros((384, 512), np.uint8))
            for y in (150.0, -150.0)
        ]
        # Mock detector outputs for geometry only. No generated training data.
        proposals = [[(215.5, 251.5, 0.9), (215.7, 251.6, 0.8)], [(215.5, 131.5, 0.9)]]
        with patch.object(particles, "_caps", side_effect=proposals):
            targets = particles.windows(frames, LOCATE)
        self.assertEqual(len(targets), 1)
        self.assertAlmostEqual(targets[0][0], 100.0)
        self.assertAlmostEqual(targets[0][1], 0.0)

    @unittest.skipUnless(
        (DATA / "confirmation/index.csv").exists(), "Needs V6 evaluation frames"
    )
    def test_archived_detail_checks(self):
        for group in ("positives", "confirmation"):
            with (DATA / group / "index.csv").open() as file:
                for row in csv.DictReader(file):
                    if row["task"] not in ("1", "2"):
                        continue
                    a = cv2.imread(
                        str(DATA / group / row["file"]), cv2.IMREAD_GRAYSCALE
                    )
                    p = float(row["pixel_um"])
                    ans = particles.detect(a, p, row["task_name"])
                    self.assertTrue(ans["accepted"])
                    dx = ans["x"] - float(row["x_px"])
                    dy = ans["y"] - float(row["y_px"])
                    self.assertLess(
                        p * math.hypot(dx, dy), 0.25 * float(row["size_um"])
                    )
                    if row["task"] == "2":
                        self.assertEqual(ans["unit"], "um")
                        self.assertLess(
                            abs(ans["value"] / float(row["value"]) - 1), 0.05
                        )
                    else:
                        self.assertNotIn("value", ans)

    @unittest.skipUnless(
        (DATA / "two_surveys/task_01/frames.json").exists(), "Needs V6 surveys"
    )
    def test_two_survey_archive(self):
        for i, task in enumerate((LOCATE, MEASURE), 1):
            directory = DATA / "two_surveys" / f"task_{i:02d}"
            rows = json.loads((directory / "frames.json").read_text())
            pair = [
                dict(
                    gray=cv2.imread(str(directory / (r["id"] + ".png")), 0),
                    pixel_um=r["pixel_um"],
                    x_um=r["x_um"],
                    y_um=r["y_um"],
                )
                for r in rows[:2]
            ]
            windows = particles.windows(pair, task)
            self.assertTrue(windows)
            x, y, width = windows[0]
            self.assertLess(
                math.hypot(x - rows[2]["x_um"], y - rows[2]["y_um"]), 0.1 * width
            )
            self.assertEqual(windows, particles.windows(pair[::-1], task))

    @unittest.skipUnless(
        (SANDBOX / "SEM_Training_Data.zip").exists(), "Needs reviewed sandbox crops"
    )
    def test_sandbox_diameter_agreement(self):
        # Reference values are outline-derived measurements, not server verdicts.
        with (SANDBOX / "SEM_Crop_Index.csv").open(encoding="utf-8-sig") as file:
            rows = [
                r
                for r in csv.DictReader(file)
                if r["use"] == "measure" and r["label"] == "particle"
            ]
        self.assertGreater(len(rows), 0)
        with zipfile.ZipFile(SANDBOX / "SEM_Training_Data.zip") as z:
            for row in rows:
                name = "SEM_Training_Data/frames/" + row["frame"] + ".png"
                a = cv2.imdecode(
                    np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_GRAYSCALE
                )
                d = particles.detect(a, float(row["pixel_nm"]) / 1000.0, MEASURE)
                self.assertTrue(d["accepted"])
                self.assertLess(abs(d["value"] / float(row["diameter_um"]) - 1.0), 0.05)
