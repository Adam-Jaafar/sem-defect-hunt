"""Unit tests for SEM kinematics and no-reference image quality metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt import (  # noqa: E402
    STAGE_LIMIT_M,
    WD_MIN_SAFE_M,
    analyze_image_quality,
    hfw_from_mag,
    load_sem_grayscale,
    pixel_size_m,
    pixel_to_stage_delta,
    safe_wd_guard,
    stage_to_pixel,
)
from sem_defect_hunt.kinematics import default_score, estimate_active_scan_time_s  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


class TestKinematicsAndMetrics(unittest.TestCase):
    def test_hfw_and_pixel_roundtrip(self) -> None:
        mag = 20000.0
        self.assertAlmostEqual(hfw_from_mag(mag), 6.35e-6, places=10)
        self.assertAlmostEqual(pixel_size_m(mag), 6.35e-6 / 1024.0, places=12)

        dx, dy = pixel_to_stage_delta(443.0, 557.0, mag=mag)
        self.assertAlmostEqual(dx * 1e6, 69.0 * 6.35 / 1024.0, places=6)
        self.assertAlmostEqual(dy * 1e6, -173.0 * 6.35 / 1024.0, places=6)

        u, v = stage_to_pixel(dx, dy, 0.0, 0.0, mag=mag)
        self.assertAlmostEqual(u, 443.0, places=5)
        self.assertAlmostEqual(v, 557.0, places=5)

    def test_wd_safety_guard_and_scoring(self) -> None:
        self.assertGreaterEqual(safe_wd_guard(2.5e-3), WD_MIN_SAFE_M)
        self.assertEqual(default_score(q=1.0, t_s=0.0), 1000.0)
        self.assertEqual(default_score(q=1.0, t_s=0.0, attempt=2, touch_alarms=1), 850.0)
        self.assertAlmostEqual(estimate_active_scan_time_s(128, 96, 0.5e-6), 0.006144, places=7)
        self.assertEqual(STAGE_LIMIT_M, 600e-6)

    def test_real_cpu_misaligned_vs_aligned_sharpness(self) -> None:
        mis = load_sem_grayscale(SAMPLES_DIR / "cpu_misaligned.png")
        aln = load_sem_grayscale(SAMPLES_DIR / "cpu_aligned.png")
        rep_mis = analyze_image_quality(mis, crop_hud=False)
        rep_aln = analyze_image_quality(aln, crop_hud=False)

        self.assertEqual(mis.shape, (768, 1024))
        self.assertGreater(rep_aln.tenengrad / rep_mis.tenengrad, 2.2)
        self.assertGreater(rep_aln.hf_fft_fraction / rep_mis.hf_fft_fraction, 3.0)
        self.assertGreater(rep_aln.grad_p95 / rep_mis.grad_p95, 2.0)

    def test_rgba_alpha_does_not_corrupt_grayscale(self) -> None:
        rgba = np.zeros((16, 16, 4), dtype=np.uint8)
        rgba[:, :, 3] = 255
        rep = analyze_image_quality(rgba, crop_hud=False)
        self.assertAlmostEqual(rep.mean, 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
