"""Numerical checks for the local, detector-only stigmation routine."""

from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from sem_defect_hunt.v8 import taper


def test_ring_orientation_and_weak_direction():
    assert taper.direction([1.0] * 6) is None
    assert taper.direction([3.0, 3.1, 3.2, 3.1, 3.0, 3.0]) is None
    for i, target in enumerate(taper.RING):
        samples = [1.0] * 6
        samples[i] = 10.0
        got = taper.direction(samples)
        assert np.allclose(got, target * 0.335 / 0.32)
    got = taper.direction([8.0, 1.0, 1.0, 1.0, 1.0, 8.0])
    assert got[0] > 0 and got[1] < 0
    for bad in [[np.nan] * 6, [-1.0] * 6, [1.0] * 7]:
        with pytest.raises(ValueError):
            taper.direction(bad)


def test_peak_step_and_distance_limit():
    start = np.array([0.23, -0.18])
    target = start + np.array([0.019, -0.008])
    h = 0.060
    z = np.exp(-90.0 * np.sum((start + h * taper.AXES - target) ** 2, axis=1))
    np.testing.assert_allclose(taper.peak_step(start, z, h), target)
    np.testing.assert_array_equal(taper.peak_step(start, np.ones(5), h), start)
    assert (
        np.linalg.norm(taper.peak_step(start, [1, 4, 2, 1, 1], h) - start) <= h + 1e-12
    )
    with pytest.raises(ValueError):
        taper.peak_step(start, [0] * 5, -0.05)


def test_flat_frame_restores_initial_coils():
    cam = SimpleNamespace(
        _wd=0.010,
        _stig=dict(stigX=0.12, stigY=-0.10),
        acquire=Mock(return_value={"gray": np.zeros((64, 64), np.uint8)}),
    )
    frames = []

    def record(f, role, specimen, task):
        assert (role, specimen, task) == ("alignment", "metalens", "pillar_taper")
        frames.append((f, cam._stig.copy()))
        return dict(f, id=f"F{len(frames):03}")

    log = SimpleNamespace(record=record)
    steps = []
    previous = cam._stig.copy()
    taper.align(cam, log, "metalens", (25.0, -82.0, 5.6), steps)
    assert cam._stig == previous
    assert cam._focus == pytest.approx(0.010 - 82.32e-6)
    assert cam.acquire.call_count == len(steps) == 6
    assert steps[-1]["alignment_status"] == "No directional contrast"
    for idx, step in enumerate(steps, 1):
        assert step["frame"] == f"F{idx:03}"
        assert step["response"] == 0.0
        assert step["stigmator"] == list(frames[idx - 1][1].values())
    for task, site in [("mems", (0, 0, 5.6)), ("metalens", (700, 0, 5.6))]:
        with pytest.raises(ValueError):
            taper.align(cam, log, task, site, steps)
    assert cam.acquire.call_count == 6
