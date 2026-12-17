"""Tests for metrology measurements, charging guards, void/crack detection, and Gemini VLM fallback."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt.detection_void import VoidAndDefectDetector  # noqa: E402
from sem_defect_hunt.metrics import load_sem_grayscale  # noqa: E402
from sem_defect_hunt.metrology import measure_feature  # noqa: E402
from sem_defect_hunt.session_utils import (  # noqa: E402
    RetryingSession,
    SessionCapabilities,
    compatible_detector,
    ensure_uncharged,
)
from sem_defect_hunt.vlm_gemini import GeminiSEMVerifier  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


class _ChargingMockSession:
    def __init__(self) -> None:
        self.controls = {"hv": 15000.0, "lowVac": False, "detector": "etd"}
        self.charging = True

    def schema(self) -> dict:
        return {
            "controls": [{"key": k} for k in ("hv", "lowVac", "pres", "detector")],
            "actions": ["clearHistory"],
        }

    def set(self, **kw) -> dict:
        self.controls.update(kw)
        if float(self.controls.get("hv", 15000.0)) <= 2000.0 or bool(self.controls.get("lowVac", False)):
            self.charging = False
        return {"ok": True}

    def act(self, name: str) -> dict:
        return {"ok": True}

    def acquire(self):
        return np.zeros((32, 32), dtype=np.uint8), {
            "charging": self.charging,
            "lowVac": self.controls["lowVac"],
            "detector": self.controls["detector"],
        }


class TestMetrologyAndVLM(unittest.TestCase):
    def test_measure_pitch_on_real_resist_sample(self) -> None:
        gray = load_sem_grayscale(SAMPLES_DIR / "resist_bridge.png")
        res = measure_feature(gray, mag=20000.0, brief="Measure the grating pitch in metres")
        self.assertEqual(res.kind, "pitch_horizontal")
        self.assertAlmostEqual(res.value_m * 1e6, 0.992, delta=0.02)

    def test_measure_particle_diameter_on_real_smiley(self) -> None:
        gray = load_sem_grayscale(SAMPLES_DIR / "mems_smiley_etd.png")
        res = measure_feature(gray, mag=25000.0, brief="Measure the diameter of the gold particle")
        self.assertEqual(res.kind, "diameter")
        self.assertGreater(res.value_m * 1e6, 0.5)
        self.assertLess(res.value_m * 1e6, 1.3)

    def test_charging_recovery_drops_hv_and_enforces_detector_compat(self) -> None:
        sess = _ChargingMockSession()
        caps = SessionCapabilities.from_session(sess)
        ro, mitigated = ensure_uncharged(sess, caps, {"charging": True, "lowVac": False}, preferred_detector="etd")
        self.assertTrue(mitigated)
        self.assertFalse(ro["charging"])
        self.assertEqual(sess.controls["hv"], 1500.0)
        self.assertEqual(compatible_detector("etd", low_vac=True), "lvd")
        self.assertEqual(compatible_detector("bse", low_vac=True), "bse")
        self.assertEqual(compatible_detector("lvd", low_vac=False), "etd")

    def test_gemini_verifier_graceful_fallback_without_key(self) -> None:
        vlm = GeminiSEMVerifier(api_key="")
        self.assertFalse(vlm.available)
        plan = vlm.parse_brief("Measure the diameter of the large loose particle", answer_hint="measure")
        self.assertEqual(plan.answer_mode, "measure")
        self.assertFalse(plan.used_gemini)

        choice = vlm.choose_best_candidate([np.zeros((32, 32), dtype=np.uint8), np.ones((32, 32), dtype=np.uint8)], "find")
        self.assertEqual(choice.best_index, 0)
        self.assertFalse(choice.used_gemini)

    def test_measure_unetched_square_and_detect_smooth_void(self) -> None:
        rng = np.random.default_rng(7)
        h, w = 256, 256
        yy, xx = np.mgrid[0:h, 0:w]
        tex = 120.0 + 55.0 * np.sin(2.0 * np.pi * xx / 8.0) * np.cos(2.0 * np.pi * yy / 8.0)
        tex += rng.normal(0.0, 5.0, size=(h, w))
        tex[78:178, 98:198] = 135.0
        frame = np.clip(tex, 0, 255).astype(np.uint8)

        cand, _ = VoidAndDefectDetector().detect(
            frame,
            mag=1800.0,
            brief="Find the square on the metalens with no pillars",
        )
        self.assertEqual(cand.method, "smooth_patch_void")
        self.assertAlmostEqual(cand.u, 148.0 * (1024.0 / 256.0), delta=32.0)

        m_res = measure_feature(
            frame,
            mag=1800.0,
            brief="Measure the side length of the unetched square on the metalens in metres. Look for a flat film with no pillars.",
        )
        self.assertEqual(m_res.kind, "square_side")
        self.assertAlmostEqual(m_res.pixel_span, 100.0, delta=6.0)

    def test_retrying_session_recovers_from_503(self) -> None:
        class _BusyError(Exception):
            status = 503

        class _Flaky:
            def __init__(self) -> None:
                self.calls = 0

            def readouts(self) -> dict:
                self.calls += 1
                if self.calls < 3:
                    raise _BusyError("server busy")
                return {"t": 1.0}

        proxy = RetryingSession(_Flaky(), max_attempts=4, base_delay_s=0.01)
        self.assertEqual(proxy.readouts()["t"], 1.0)

    def test_detect_pad_crack_ignores_outer_pad_border(self) -> None:
        h, w = 256, 256
        img = np.full((h, w), 40.0, dtype=np.float64)
        img[48:208, 48:208] = 210.0
        img[118:124, 110:150] = 65.0
        frame = img.astype(np.uint8)

        cand, _ = VoidAndDefectDetector().detect(
            frame,
            mag=600.0,
            brief="Find the middle of a narrow crack in a gold contact pad",
        )
        self.assertEqual(cand.method, "pad_interior_crack")
        self.assertAlmostEqual(cand.u, 130.0 * (1024.0 / 256.0), delta=25.0)
        self.assertAlmostEqual(cand.v, 121.0 * (768.0 / 256.0), delta=25.0)

    def test_retrying_session_flushes_frame_after_set(self) -> None:
        class _LiveMock:
            clock = {"mode": "simulated", "scale": 1.0}

            def __init__(self) -> None:
                self.waits: list[float] = []

            def set(self, **kw) -> dict:
                return {"ok": True}

            def readouts(self) -> dict:
                return {"frameTime": 0.5, "t": 1.0}

            def wait(self, sec: float) -> dict:
                self.waits.append(sec)
                return {"readouts": {"frameTime": 0.5, "t": 1.0 + sec}}

            def image(self) -> np.ndarray:
                return np.ones((8, 8), dtype=np.uint16)

            def acquire(self):
                raise AssertionError("should use wait(2*ft+0.35)+image when dirty")

        raw = _LiveMock()
        proxy = RetryingSession(raw)
        img, _ = proxy.acquire()
        self.assertEqual(img.shape, (8, 8))
        self.assertAlmostEqual(raw.waits[-1], 1.35, places=6)
        self.assertAlmostEqual(proxy.last_readouts["t"], 2.35, places=6)

    def test_detect_dark_void_patch_etched_and_rejects_outer_rim(self) -> None:
        rng = np.random.default_rng(19)
        h, w = 256, 320
        yy, xx = np.mgrid[0:h, 0:w]
        pillars = 180.0 + 35.0 * np.sin(2.0 * np.pi * xx / 7.0) * np.cos(2.0 * np.pi * yy / 7.0)
        pillars += rng.normal(0.0, 12.0, size=(h, w))
        disk = (xx - 165) ** 2 + (yy - 128) ** 2 <= 105 ** 2
        img = np.where(disk, pillars, 105.0 + rng.normal(0.0, 10.0, size=(h, w)))
        img[108:152, 168:212] = 112.0 + rng.normal(0.0, 8.0, size=(44, 44))
        frame = np.clip(img, 0, 255).astype(np.uint8)

        cand, _ = VoidAndDefectDetector().detect(
            frame,
            mag=900.0,
            brief="Find the centre of a square on the metalens where both the film and the pillars are missing.",
        )
        self.assertEqual(cand.method, "smooth_patch_void")
        self.assertAlmostEqual(cand.u, 190.0 * (1024.0 / w), delta=25.0)
        self.assertAlmostEqual(cand.v, 130.0 * (768.0 / h), delta=25.0)

    def test_detect_and_measure_bright_unetched_square(self) -> None:
        rng = np.random.default_rng(23)
        h, w = 384, 512
        yy, xx = np.mgrid[0:h, 0:w]
        pillars = 21000.0 + 3500.0 * np.sin(2.0 * np.pi * xx / 7.0) * np.cos(2.0 * np.pi * yy / 7.0)
        pillars += rng.normal(0.0, 2000.0, size=(h, w))
        disk = (xx - 256) ** 2 + (yy - 192) ** 2 <= 165 ** 2
        img = np.where(disk, pillars, 10000.0 + rng.normal(0.0, 1500.0, size=(h, w)))
        img[130:250, 196:316] = 61000.0 + rng.normal(0.0, 2000.0, size=(120, 120))
        frame = np.clip(img, 0, 65535).astype(np.uint16)

        brief = "Measure the side length of the unetched square on the metalens in metres. Look for a flat film with no pillars."
        cand, _ = VoidAndDefectDetector().detect(frame, mag=900.0, brief=brief)
        self.assertEqual(cand.method, "smooth_patch_void")
        self.assertAlmostEqual(cand.u, 256.0 * (1024.0 / w), delta=15.0)
        self.assertAlmostEqual(cand.v, 192.0 * (768.0 / h), delta=15.0)

        m_res = measure_feature(frame, mag=900.0, brief=brief)
        self.assertEqual(m_res.kind, "square_side")
        self.assertAlmostEqual(m_res.pixel_span, 120.0, delta=2.0)


if __name__ == "__main__":
    unittest.main()
