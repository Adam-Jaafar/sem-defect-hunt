"""Protocol guards and image-driven alignment tests."""

import math
from unittest.mock import Mock
import pytest
import numpy as np
from sem_defect_hunt.v7 import assessment, controller, manual, sandbox
from sem_defect_hunt.v5.instrument import SandboxError

try:
    from test_v7_sandbox import camera
except ImportError:
    from tests.test_v7_sandbox import camera


def test_fresh_conditions():
    trials = [
        assessment.settings(i, 1720000 + rep * 100 + i)
        for rep in (1, 2, 3)
        for i in range(1, 10)
    ]
    assert len({x["seed32"] for x in trials}) == len(trials) == 27
    assert len({x["start"]["controls"]["stageX"] for x in trials}) == 27
    for q in trials:
        assert len(q["flaws"]) == 1 and not q["defects"][0]["prims"]
        assert set(assessment.LOCK) == set(q["lock"])
        assert len(q["lock"]) == 8
        assert q["start"]["controls"]["stigX"] == q["start"]["controls"]["stigY"] == 0
        assert q["start"]["controls"]["apX"] == q["start"]["controls"]["apY"] == 0
    assert "metrics" not in assessment.SETUP
    assert not callable(assessment.ColdOptics.prepare_taper)


def test_minimal_changes():
    a, b = controller.Agent, controller.RevisedAgent
    assert [n + 1 for n, (i, j) in enumerate(zip(a.modules, b.modules)) if i != j] == [
        4,
        8,
    ]
    assert a.angle_module == "edge_taper" and b.angle_module == "taper_calibrated"
    cam = Mock()
    with pytest.raises(ValueError):
        manual.ManualAgent(cam, Mock()).inspect("particle_diameter")
    cam.acquire.assert_not_called()


def test_manual_ambiguity():
    assert manual.corner(np.full((384, 512), 120, dtype=np.uint8)) is None
    assert manual.coarse([1.0] * 5) is None
    assert manual.coarse([None] * 5) is None
    assert manual.improve(np.zeros(2), [1] * 5, 0.085) is None
    assert np.allclose(
        manual.improve(np.array([0.2, -0.3]), [5, 4, 4, 3, 3], 0.085), [0.2, -0.3]
    )


@pytest.mark.parametrize(
    "seconds,rounded",
    [(0.423425, 0.45), (2.11887, 2.15), (0.16, 0.20), (1.95, 1.95), (60.0, 60.0)],
)
def test_round_sweep_up(seconds, rounded):
    assert sandbox.full_tick(seconds) == pytest.approx(rounded)
    assert sandbox.full_tick(seconds) >= seconds
    for bad in [math.inf, math.nan, 0.0, 60.1]:
        with pytest.raises(ValueError):
            sandbox.full_tick(bad)


def test_sync_preserves_guards():
    with camera(cls=sandbox.TickSandbox) as c:
        c.acquire(2, 4, 7, True)
        waits = [a for a in c.events if a["op"] == "wait"]
        assert waits[0]["requested_s"] == 1.95
        assert waits[-1]["clock_s"] - waits[0]["clock_s"] >= waits[0]["sweep_s"] + 0.05
        c._conn.corrupt = ("readouts", "touchAlarm", True)
        with pytest.raises(SandboxError):
            c.acquire(2, 4, 7, True)
        with pytest.raises(PermissionError):
            c._send("submit", {})


def test_bridge_requires_both_surveys(monkeypatch):
    from sem_defect_hunt.v7 import bridge_retry as retry

    monkeypatch.setattr(retry.wires, "windows", lambda *_: [])
    monkeypatch.setattr(retry, "edge", lambda f: f)
    a = (0.0, 0.0, 360.0)
    assert not retry.windows([a, None], "short_circuit")
    assert not retry.windows([a, (11.0, 0.0, 360.0)], "short_circuit")
    assert not retry.windows([a, a], "open_track")
    assert retry.windows([a, a], "short_circuit")
    monkeypatch.setattr(retry.wires, "windows", lambda *_: ["existing"])
    assert retry.windows([a, a], "short_circuit") == ["existing"]


def test_isolated_stigmator():
    assert set(assessment.StigOnly.locks) == set(assessment.LOCK) - {"autoStig"}
    assert "autoStig" in assessment.ColdOptics.locks
    assert assessment.ColdOptics.prepare_taper is None
    assert assessment.StigOnly.prepare_taper is assessment.LocalOptics.prepare_taper


def test_gap_profile_requires_structure_and_scale():
    from sem_defect_hunt.v7 import gap_profile

    blank = np.full((768, 1024), 128, np.uint8)
    assert gap_profile.residual(blank, 0.1) is None
    assert gap_profile.residual(blank, 7 / 1024) is None
    assert not gap_profile.detect(blank, 7 / 1024, "electrode_gap")["accepted"]
