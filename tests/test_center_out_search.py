"""Unit tests for CenterOutExplorer, overview ROI discovery, and DefectHuntAgent wiring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt import DefectHuntAgent  # noqa: E402
from sem_defect_hunt.center_out_search import CenterOutExplorer, discover_roi_waypoints  # noqa: E402


class TestCenterOutSearch(unittest.TestCase):
    def test_center_out_explorer_spiral_and_roi_metalens_discovery(self) -> None:
        exp = CenterOutExplorer(overlap=0.25)
        wps = exp.generate_spiral_waypoints(mag=250.0)
        self.assertEqual((wps[0].x_m, wps[0].y_m, wps[0].ring), (0.0, 0.0, 0))
        agent = DefectHuntAgent(explorer=exp)
        self.assertIs(agent.explorer, exp)

        # Synthetic 120x overview showing textured metalens circle centered near (512, 384)
        rng = np.random.default_rng(3)
        h, w = 384, 512
        yy, xx = np.mgrid[0:h, 0:w]
        disk = (xx - 256) ** 2 + (yy - 192) ** 2 <= 120 ** 2
        frame = np.where(
            disk,
            130.0 + 40.0 * np.sin(2.0 * np.pi * xx / 6.0) * np.cos(2.0 * np.pi * yy / 6.0),
            60.0,
        )
        frame += rng.normal(0.0, 2.0, size=(h, w))
        roi_wps = discover_roi_waypoints(
            np.clip(frame, 0, 255).astype(np.uint8),
            mag_120x=120.0,
            brief="Find the centre of a square on the metalens where both the film and the pillars are missing.",
            coarse_mag=250.0,
        )
        self.assertIsNotNone(roi_wps)
        assert roi_wps is not None
        self.assertEqual(len(roi_wps), 1)
        self.assertAlmostEqual(roi_wps[0].x_m * 1e6, 0.0, delta=25.0)
        self.assertAlmostEqual(roi_wps[0].y_m * 1e6, 0.0, delta=25.0)


if __name__ == "__main__":
    unittest.main()
