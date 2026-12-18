"""Particle-size correction (nj_particle.corrected_size): off by default, gated by the final magnification."""
import pytest

from lab.policies.nj_particle import DEFAULTS, corrected_size


def test_defaults_leave_size_unchanged():
    assert corrected_size(5.0e-6, 1500.0, DEFAULTS) == 5.0e-6


def test_k_over_d_above_the_gate():
    p = {**DEFAULTS, "size_k_um2": 1.6, "size_corr_above_mag": 1150.0}
    assert corrected_size(4.0e-6, 1700.0, p) == pytest.approx(4.4e-6)
    assert corrected_size(8.0e-6, 900.0, p) == 8.0e-6          # at or below the gate: unchanged
    assert corrected_size(8.0e-6, 1150.0, p) == 8.0e-6


def test_add_and_ungated():
    p = {**DEFAULTS, "size_add_um": 0.23}
    assert corrected_size(10.0e-6, 700.0, p) == pytest.approx(10.23e-6)
