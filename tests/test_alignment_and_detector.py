"""Unit tests for Stage 1 alignment, Stage 2 spiral explorer, and Stage 3 detection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt import (  # noqa: E402
    CoarseExplorer,
    ColumnCalibrator,
    DefectDetector,
    DefectHuntAgent,
    HuntConfig,
    WD_MIN_SAFE_M,
    load_sem_grayscale,
)
from sem_defect_hunt.detector import select_detector_for_brief  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


class _SyntheticSEMSession:
    """Offline mock session with physical defocus/astigmatism blur and a hidden defect."""

    def __init__(self, target_x_m: float = 120e-6, target_y_m: float = -85e-6) -> None:
        self.challenge = None
        self.target_x = target_x_m
        self.target_y = target_y_m
        self.true_focus = 0.00992
        self.true_sx = 0.175
        self.true_sy = 0.375
        self.controls: dict[str, float | str] = {
            "mag": 250.0,
            "focus": 0.01018,  # +260 um defocused start
            "stigX": -0.45,
            "stigY": 0.65,
            "contrast": 50.0,
            "brightness": 0.0,
            "stageX": 0.0,
            "stageY": 0.0,
            "detector": "etd",
            "res": "256x192",
            "dwell": 1e-6,
            "srot": 0.0,
        }
        self.submitted: dict[str, float] | None = None

    def set(self, **kwargs: float | str) -> None:
        self.controls.update(kwargs)

    def wait(self, seconds: float) -> None:
        return None

    def acquire(self) -> tuple[np.ndarray, dict[str, float | str]]:
        res = str(self.controls.get("res", "256x192"))
        w, h = (int(x) for x in res.split("x"))
        mag = float(self.controls["mag"])
        hfw = 0.127 / mag
        px = hfw / w
        sx = float(self.controls["stageX"])
        sy = float(self.controls["stageY"])

        # Background periodic texture + bright 2 um particle defect at (target_x, target_y)
        yy, xx = np.mgrid[0:h, 0:w]
        img = 110.0 + 18.0 * np.sin(2.0 * np.pi * xx / max(8.0, 20.0 * w / 1024.0))

        u_t = (w / 2.0) - (self.target_x - sx) / px
        v_t = (h / 2.0) - (self.target_y - sy) / px
        r_px = max(2.0, 1.5e-6 / px)
        spot = np.exp(-((xx - u_t) ** 2 + (yy - v_t) ** 2) / (2.0 * r_px * r_px))
        img = img + 125.0 * spot

        # Apply physical blur proportional to focus and stigmation error
        df_mm = abs(float(self.controls["focus"]) - self.true_focus) * 1000.0
        dsx = abs(float(self.controls["stigX"]) - self.true_sx)
        dsy = abs(float(self.controls["stigY"]) - self.true_sy)
        sigma_x = 0.2 + 8.0 * df_mm + 3.0 * dsx
        sigma_y = 0.2 + 8.0 * df_mm + 3.0 * dsy
        img = ndimage.gaussian_filter(img, sigma=(sigma_y, sigma_x))
        return np.clip(img, 0, 255).astype(np.uint8), dict(self.controls)

    def submit(self, **kwargs: float) -> dict[str, object]:
        raise AssertionError("No practice run may call submit()")


class TestAlignmentAndDetector(unittest.TestCase):
    def test_resist_bridge_localization_on_real_sample(self) -> None:
        gray = load_sem_grayscale(SAMPLES_DIR / "resist_bridge.png")
        detector = DefectDetector()
        cand, _ = detector.detect(gray, mag=20000.0)

        self.assertEqual(cand.method, "periodic_shift_residual")
        self.assertEqual(cand.pitch_px, 160)
        self.assertGreater(cand.snr, 15.0)
        self.assertAlmostEqual(cand.u, 443.0, delta=4.0)
        self.assertAlmostEqual(cand.v, 557.0, delta=6.0)

    def test_isolated_smiley_uses_local_residual_not_periodic(self) -> None:
        gray = load_sem_grayscale(SAMPLES_DIR / "mems_smiley_etd.png")
        detector = DefectDetector()
        cand, _ = detector.detect(gray, mag=25000.0)

        self.assertEqual(cand.method, "local_background_residual")
        self.assertIsNone(cand.pitch_px)
        self.assertGreater(cand.snr, 10.0)
        self.assertAlmostEqual(cand.u, 512.0, delta=35.0)
        self.assertAlmostEqual(cand.v, 384.0, delta=35.0)

    def test_detector_brief_selection_and_explorer(self) -> None:
        self.assertEqual(select_detector_for_brief("Locate 100 nm gold nanocube"), "bse")
        self.assertEqual(select_detector_for_brief("Find collapsed cantilever"), "etd")

        wps = CoarseExplorer(overlap=0.15).generate_spiral_waypoints(mag=250.0)
        self.assertGreater(len(wps), 5)
        self.assertEqual((wps[0].x_m, wps[0].y_m), (0.0, 0.0))
        for wp in wps:
            self.assertLessEqual(abs(wp.x_m), 600e-6 + 1e-12)
            self.assertLessEqual(abs(wp.y_m), 600e-6 + 1e-12)

    def test_column_calibrator_recovers_focus_and_respects_wd_guard(self) -> None:
        sess = _SyntheticSEMSession()
        cal = ColumnCalibrator(focus_span_m=0.45e-3, golden_iters=7)
        res = cal.align_column(sess)

        self.assertGreaterEqual(res.focus_m, WD_MIN_SAFE_M)
        self.assertLess(abs(res.focus_m - sess.true_focus), 6e-5)

    def test_end_to_end_agent_localizes_without_submitting(self) -> None:
        sess = _SyntheticSEMSession(target_x_m=120e-6, target_y_m=-85e-6)
        agent = DefectHuntAgent(config=HuntConfig(coarse_mag=250.0, verify_mag=6000.0, max_search_tiles=20))
        result = agent.run_locate_task(sess, brief="Locate the particle defect on MEMS shuttle")

        self.assertFalse(result.submitted)
        self.assertIsNone(result.submission_response)
        self.assertIsNone(sess.submitted)
        self.assertIsNotNone(result.candidate)
        self.assertTrue(result.passes_quality_check)
        self.assertLess(abs(result.stage_x_m - 120e-6), 5e-6)
        self.assertLess(abs(result.stage_y_m - (-85e-6)), 5e-6)

    def test_rejects_challenge_and_unknown_sessions_before_any_control(self) -> None:
        agent = DefectHuntAgent()
        for marker in ("practice-1", {"id": "locate"}, {}, "", False, 0, ...):
            with self.subTest(challenge=marker):
                sess = _SyntheticSEMSession(0.0, 0.0)
                if marker is ...:
                    del sess.challenge
                else:
                    sess.challenge = marker
                before = sess.controls.copy()
                with self.assertRaises(PermissionError):
                    agent.run_locate_task(sess)
                self.assertEqual(sess.controls, before)
                self.assertIsNone(sess.submitted)


if __name__ == "__main__":
    unittest.main()
