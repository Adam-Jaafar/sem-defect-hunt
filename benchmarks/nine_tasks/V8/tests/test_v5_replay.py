"""Offline policy checks. Fixtures are arithmetic test arrays only."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sem_defect_hunt.v5 import replay


class Stub:
    threshold = 0.1
    peak_threshold = 0.6

    def __init__(self):
        self.received = []

    def predict(self, tile):
        self.received.append(tile)
        return tile.astype(np.float32) / 255


class TestReplay(unittest.TestCase):
    def test_cover_and_permutations(self):
        for i in range(75):
            covered = np.zeros((768, 1024), dtype=bool)
            tiles, orders = replay.plan(covered.shape, np.random.default_rng(i))
            self.assertEqual(len(set(tiles)), 12)
            for x, y in tiles:
                window = covered[y : y + 288, x : x + 384]
                self.assertEqual(window.shape, (288, 384))
                window[:] = True
            self.assertTrue(covered.all())
            self.assertEqual([a[0] for a in orders], list(range(12)))
            for order in orders:
                self.assertEqual(sorted(order), list(range(12)))

    def test_no_shared_seed_across_splits(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "split.csv"
            with path.open("w") as stream:
                csv.writer(stream).writerows(
                    [
                        ["target_id", "specimen_seed", "split"],
                        ["a", 9, "train"],
                        ["b", 9, "test"],
                    ]
                )
            with self.assertRaises(ValueError):
                replay.manifest(path, "test")

    def test_image_only_and_threshold(self):
        u, j = Stub(), Stub()
        gray = np.zeros((768, 1024), dtype=np.uint8)
        gray[302, 218] = 120  # above segmentation cutoff, below peak cutoff
        gray[625, 720] = 234
        records = replay.infer(gray, [(124, 200), (610, 480)], u, j)
        for model in (u, j):
            self.assertEqual(len(model.received), 2)
            np.testing.assert_array_equal(model.received[0], gray[200:488, 124:508])
            self.assertFalse(np.shares_memory(model.received[0], gray))
        choices = {
            name: replay.choose(frames, [[0, 1], [1, 0]])
            for name, frames in records.items()
        }
        for episodes, best in choices.values():
            self.assertEqual(best, 1)
            self.assertEqual([e["acquisitions"] for e in episodes], [2, 1])
            self.assertEqual([e["order"] for e in episodes], ["0 1", "1"])
            self.assertEqual([(e["x"], e["y"]) for e in episodes], [(720, 625)] * 2)
        info = dict(target_id="a", specimen_seed="s")
        for right, hits in ((False, 0), (True, 2)):
            mask = np.zeros_like(gray, dtype=bool)
            mask[625, 720] = right
            mask[625, 721] = True
            metrics = replay.metrics(*replay.evaluate(mask, records, choices, info))
            for m in metrics.values():
                self.assertEqual(m["hits"], hits)
                self.assertEqual(m["false_alarm_rate"], 0)
                self.assertEqual(m["mean_acquisitions"], 1.5)
                self.assertEqual(m["negative_windows"], 1)

    def test_first_crossing_and_abstention(self):
        frames = [
            dict(score=0.91, alarm=True, infer_ms=0.4),
            dict(score=0.95, alarm=True, infer_ms=0.6),
        ]
        episodes, best = replay.choose(frames, [[0, 1]])
        self.assertEqual(best, 1)
        self.assertEqual(episodes[0]["selected_tile"], 0)
        self.assertEqual(episodes[0]["infer_ms"], 0.4)
        for f in frames:
            f.update(alarm=False)
        episodes, _ = replay.choose(frames, [[1, 0]])
        self.assertIsNone(episodes[0]["selected_tile"])
        self.assertEqual(episodes[0]["infer_ms"], 1.0)

    def test_paired_statistics_keep_linked_views(self):
        episodes = [
            dict(
                target_id=i,
                specimen_seed=i,
                view=view,
                start=start,
                method=method,
                hit=int(method == "fusion"),
                acquisitions=12 - int(method == "jepa"),
            )
            for i in [0, 1, 2]
            for view in replay.VIEWS
            for start in [0, 1]
            for method in replay.METHODS
        ]
        outcome = replay.paired(episodes)
        self.assertEqual(
            outcome["jepa_minus_unet"]["acquisitions"]["seed_ci95"], [-1.0, -1.0]
        )
        self.assertEqual(outcome["fusion_minus_unet"]["hit"]["difference"], 1.0)
