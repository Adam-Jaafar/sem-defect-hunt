"""Tests for AnalyticLineBank oriented operators and charging metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt import analyze_image_quality, load_sem_grayscale  # noqa: E402
from sem_defect_hunt.line_operators import AnalyticLineBank, compute_line_response_map  # noqa: E402

SAMPLES_DIR = Path(__file__).resolve().parents[1] / "data" / "samples"


class TestLineOperatorsAndCharging(unittest.TestCase):
    def test_analytic_line_bank_zero_dc_and_unit_energy(self) -> None:
        bank = AnalyticLineBank(n_angles=8, kernel_size=17, learnable=False)
        k = bank.kernels().squeeze(1)
        self.assertEqual(tuple(k.shape), (32, 17, 17))
        dc = k.sum(dim=(-2, -1)).abs().max().item()
        l2 = torch.sqrt((k * k).sum(dim=(-2, -1)))
        self.assertLess(dc, 1e-5)
        self.assertTrue(torch.allclose(l2, torch.ones_like(l2), atol=1e-4))

    def test_line_bank_extracts_cpu_grain_edges(self) -> None:
        gray = load_sem_grayscale(SAMPLES_DIR / "cpu_aligned.png")[::2, ::2]
        resp = compute_line_response_map(gray)
        self.assertEqual(resp.shape, gray.shape)
        self.assertGreater(float(resp.max()), 3.0 * float(resp.mean()))

    def test_charging_mitigation_on_real_dielectric_and_optics(self) -> None:
        d15 = analyze_image_quality(load_sem_grayscale(SAMPLES_DIR / "dielectric_15kv_charging.png"), crop_hud=False)
        d1p5 = analyze_image_quality(load_sem_grayscale(SAMPLES_DIR / "dielectric_1p5kv_clean.png"), crop_hud=False)
        self.assertGreater(d15.saturated_pct, 25.0)
        self.assertLess(d1p5.saturated_pct, 5.0)
        self.assertGreater(d1p5.hf_fft_fraction, 4.0 * d15.hf_fft_fraction)

        o_etd = analyze_image_quality(load_sem_grayscale(SAMPLES_DIR / "optics_5kv_etd_charging.png"), crop_hud=False)
        o_lvd = analyze_image_quality(load_sem_grayscale(SAMPLES_DIR / "optics_5kv_lvd_clean.png"), crop_hud=False)
        self.assertGreater(o_etd.saturated_pct, 60.0)
        self.assertLess(o_lvd.saturated_pct, 1.0)
        self.assertGreater(o_lvd.tenengrad, 3.0 * o_etd.tenengrad)


if __name__ == "__main__":
    unittest.main()
