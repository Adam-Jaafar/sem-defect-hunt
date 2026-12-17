"""Unit tests for CenterOutExplorer, overview ROI discovery, and DefectHuntAgent wiring."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt import DefectHuntAgent  # noqa: E402
from sem_defect_hunt.center_out_search import (  # noqa: E402
    CenterOutExplorer,
    discover_roi_waypoints,
    image_rotation,
    pixel_to_stage_delta_rotated,
)
from sem_defect_hunt.kinematics import pixel_size_m  # noqa: E402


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

    def test_generic_overview_prunes_empty_corners_and_ranks_anomaly_first(self) -> None:
        h, w = 384, 512
        yy, xx = np.mgrid[0:h, 0:w]
        # Asymmetric active L-chip in upper-left/center with bright anomaly at (180, 140)
        frame = np.full((h, w), 50.0, dtype=np.float64)
        chip = (xx >= 90) & (xx <= 330) & (yy >= 70) & (yy <= 280)
        tex = 120.0 + 25.0 * np.sin(2.0 * np.pi * xx / 5.0) * np.cos(2.0 * np.pi * yy / 5.0)
        frame = np.where(chip, tex, frame)
        anom = (xx - 165) ** 2 + (yy - 135) ** 2 <= 9 ** 2
        frame = np.where(anom, 245.0, frame)
        wps = discover_roi_waypoints(
            np.clip(frame, 0, 255).astype(np.uint8),
            mag_120x=120.0,
            brief="Find the defect",
            coarse_mag=350.0,
        )
        self.assertIsNotNone(wps)
        assert wps is not None
        self.assertGreaterEqual(len(wps), 2)
        self.assertLessEqual(len(wps), 12)
        # First waypoint must sit near the anomalously bright quadrant (+dx > 0, +dy > 0 since u=165<256, v=135<192)
        self.assertGreater(wps[0].x_m, 0.0)
        self.assertGreater(wps[0].y_m, 0.0)

    def test_rotation_compensation_and_readout_lookup(self) -> None:
        def _img_shift(dx: float, dy: float, mag: float, rot_rad: float) -> tuple[float, float]:
            px = pixel_size_m(mag)
            c, s = np.cos(rot_rad), np.sin(rot_rad)
            return (c * dx - s * dy) / px, (s * dx + c * dy) / px

        dx, dy = pixel_to_stage_delta_rotated(712.0, 444.0, mag=1000.0, srot_rad=-0.665020312583)
        su, sv = _img_shift(dx, dy, 1000.0, -0.665020312583)
        self.assertAlmostEqual(su, -200.0, delta=1.0)
        self.assertAlmostEqual(sv, -60.0, delta=1.0)

        class _Live:
            def get(self) -> dict:
                return {"srot": -0.665, "mag": 910.0}

        self.assertAlmostEqual(image_rotation(_Live(), {"mag": 910.0, "stage": {"rot": 0.612}}), -0.053)
        self.assertEqual(image_rotation(object(), {}), 0.0)


if __name__ == "__main__":
    unittest.main()
