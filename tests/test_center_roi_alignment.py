"""Unit tests for CenterROICalibrator and its drop-in compatibility with DefectHuntAgent."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt import DefectHuntAgent  # noqa: E402
from sem_defect_hunt.center_roi_alignment import CenterROICalibrator, roi_sharpness_objective  # noqa: E402


class _MockAlignSession:
    def __init__(self, true_focus: float = 0.0101, true_sx: float = 0.05, true_sy: float = -0.04) -> None:
        self.true_focus = true_focus
        self.true_sx = true_sx
        self.true_sy = true_sy
        self.controls: dict = {
            "focus": 0.0098,
            "stigX": 0.0,
            "stigY": 0.0,
            "contrast": 50.0,
            "brightness": 0.0,
            "detector": "etd",
            "mag": 2000.0,
            "res": "512x384",
        }
        yy, xx = np.mgrid[0:192, 0:256]
        self._base = 128.0 + 45.0 * np.sin(2.0 * np.pi * xx / 16.0) * np.cos(2.0 * np.pi * yy / 16.0)

    def get(self) -> dict:
        return dict(self.controls)

    def set(self, **kw) -> dict:
        self.controls.update(kw)
        return {"ok": True}

    def wait(self, sec: float) -> dict:
        return {"ok": True}

    def readouts(self) -> dict:
        return {"stage": {"x": 0.0, "y": 0.0, "wd": self.true_focus}, "lowVac": False}

    def acquire(self):
        df = abs(float(self.controls["focus"]) - self.true_focus) / 0.1e-3
        sx = abs(float(self.controls["stigX"]) - self.true_sx)
        sy = abs(float(self.controls["stigY"]) - self.true_sy)
        sigma_x = max(0.3, 0.8 * df + 2.5 * sx)
        sigma_y = max(0.3, 0.8 * df + 2.5 * sy)
        blurred = ndimage.gaussian_filter(self._base, sigma=(sigma_y, sigma_x))
        return np.clip(blurred, 0, 255).astype(np.uint8), self.readouts()


class TestCenterROIAlignment(unittest.TestCase):
    def test_center_roi_calibrator_recovers_focus_and_plugs_into_baseline_agent(self) -> None:
        cal = CenterROICalibrator(focus_span_m=0.35e-3, stig_span=0.5, focus_points=7, stig_points=5)
        sess = _MockAlignSession(true_focus=0.01012)
        res = cal.align_column(sess, init_readouts=sess.readouts())
        self.assertLess(abs(res.focus_m - 0.01012), 0.12e-3)
        self.assertGreater(res.sharpness_score, 0.0)
        # Drop-in injection compatibility with baseline DefectHuntAgent constructor
        agent = DefectHuntAgent(calibrator=cal)
        self.assertIs(agent.calibrator, cal)

    def test_roi_sharpness_directional_axes(self) -> None:
        yy, xx = np.mgrid[0:128, 0:128]
        stripes_x = (128.0 + 60.0 * np.sin(2.0 * np.pi * xx / 8.0)).astype(np.uint8)
        self.assertGreater(roi_sharpness_objective(stripes_x, axis="x"), roi_sharpness_objective(stripes_x, axis="y"))


if __name__ == "__main__":
    unittest.main()
