"""Image rotation (scan rotation srot + stage rotation rot), checked against sandbox measurements
(mems, 2026-12-15)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt import pixel_size_m, pixel_to_stage_delta  # noqa: E402
from sem_defect_hunt.agent import _image_rotation  # noqa: E402


def image_shift(dx: float, dy: float, mag: float, rotation: float) -> tuple[float, float]:
    """Measured model: a stage step (dx, dy) moves the image content by R(rotation) (dx, dy) / pixel."""
    px = pixel_size_m(mag)
    c, s = math.cos(rotation), math.sin(rotation)
    return (c * dx - s * dy) / px, (s * dx + c * dy) / px


class TestImageRotation(unittest.TestCase):
    def test_model_matches_sandbox_steps(self) -> None:
        # mag 1000, 60 px steps. srot 0, rot 0.612: +X -> (49, 34) px, +Y -> (-34, 49) px.
        step = 60 * pixel_size_m(1000.0)
        for (dx, dy), (u, v) in (((step, 0.0), (49.0, 34.0)), ((0.0, step), (-34.0, 49.0))):
            su, sv = image_shift(dx, dy, 1000.0, 0.611518718088)
            self.assertAlmostEqual(su, u, delta=1.0)
            self.assertAlmostEqual(sv, v, delta=1.0)
        # mag 2000, srot 0.8, rot 0: +Y step of 3.72 um -> (-43.2, +41.9) px.
        su, sv = image_shift(0.0, 60 * pixel_size_m(2000.0), 2000.0, 0.8)
        self.assertAlmostEqual(su, -43.2, delta=1.5)
        self.assertAlmostEqual(sv, 41.9, delta=1.5)

    def test_sandbox_closed_loop_srot(self) -> None:
        # mag 1000, srot -0.665, rot 0: feature at (712, 444). The corrected step moved the image
        # by (-200, -60) px in the sandbox, i.e. the feature landed at the centre.
        dx, dy = pixel_to_stage_delta(712.0, 444.0, mag=1000.0, srot_rad=-0.665020312583)
        su, sv = image_shift(dx, dy, 1000.0, -0.665020312583)
        self.assertAlmostEqual(su, -200.0, delta=1.0)
        self.assertAlmostEqual(sv, -60.0, delta=1.0)

    def test_centring_is_consistent_for_any_rotation(self) -> None:
        for rotation in (-3.13, -1.87, -0.665, 0.0, 0.445, 2.35):
            dx, dy = pixel_to_stage_delta(672.0, 324.0, mag=1000.0, srot_rad=rotation)
            su, sv = image_shift(dx, dy, 1000.0, rotation)
            self.assertAlmostEqual(160.0 + su, 0.0, places=6)
            self.assertAlmostEqual(-60.0 + sv, 0.0, places=6)

    def test_rotation_reads_srot_from_controls_and_rot_from_readouts(self) -> None:
        class Live:
            def get(self):
                return {"srot": -0.665, "mag": 910.0}

        live_readouts = {"mag": 910.0, "stage": {"x": 0.0, "y": 0.0, "rot": 0.612}}
        self.assertAlmostEqual(_image_rotation(Live(), live_readouts), -0.053)
        self.assertAlmostEqual(_image_rotation(Live(), {"srot": 0.3}), 0.3)
        self.assertEqual(_image_rotation(object(), {}), 0.0)


if __name__ == "__main__":
    unittest.main()
