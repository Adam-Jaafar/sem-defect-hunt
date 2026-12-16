"""Controller guard, cache and decision tests. No simulator or secret needed."""

import json
from pathlib import Path
import numpy as np
import cv2
import pytest
from sem_defect_hunt.v6 import agent, refined
from sem_defect_hunt.v5.experts import TASKS
from sem_defect_hunt.v5.policy import Recorder, stage


def fixture():
    return cv2.imread(str(Path(__file__).parent / "fixtures/v5_metalens_survey.png"), 0)


class Camera:
    def __init__(self):
        self._wd = 0.01
        self._focus = 0.00994
        self._stig = dict(stigX=0.0, stigY=0.0)
        self.calls = []

    def acquire(self, x_um, y_um, hfw_um, quality=False, tilt_deg=0):
        self.calls.append((x_um, y_um, hfw_um, quality, tilt_deg))
        a = fixture()
        return dict(
            gray=a,
            x_um=x_um,
            y_um=y_um,
            hfw_um=hfw_um,
            pixel_um=hfw_um / a.shape[1],
            wall_s=0.01,
            tilt_deg=tilt_deg,
            focus_mm=self._focus * 1000,
            readouts={},
        )


def test_reject_calibration_and_missing_pair():
    with pytest.raises(ValueError):
        agent.assess(fixture(), 0.05, "invalid")
    with pytest.raises(ValueError):
        agent.assess(fixture(), 0.05, TASKS[3], "bad")
    assert not refined.assess(fixture(), 0.05, TASKS[-1])["accepted"]


def test_region_history_and_no_unverified_accept(monkeypatch):
    pool = [dict(sx=10, sy=10, priority=0.8), dict(sx=20, sy=0, priority=0.4)]
    monkeypatch.setattr(agent, "next_action", lambda *args: ("accept", 0))
    action, index = agent.select_region(pool, [0.999, None], [(10, 10), None], 90, True)
    assert index == 1 and "overridden" in action
    assert agent.select_region(pool, [0.2, 0.3], [None, None], 90, True)[1] is None


def test_sample_scoped_cache(tmp_path):
    cam = Camera()
    a = refined.Agent(cam, Recorder(tmp_path / "trial"), method="geometry")
    a.sample = "metalens"
    z = dict(sx=1, sy=2)
    first, _ = a._view(TASKS[5], z, 116, True)
    other, reused = a._view(TASKS[6], dict(sx=3, sy=4), 116, True)
    assert reused and first is other and len(cam.calls) == 1
    _, reused = a._view(TASKS[6], dict(sx=19, sy=4), 116, True)
    assert not reused
    a.begin("metalens", (0, 0), stig=False)
    assert not a.shared and not a.maps
    assert len(a.log.frames) == 6


def test_tilt_repeated_image_cannot_pass_and_focus_restored(tmp_path):
    cam = Camera()
    a = refined.Agent(cam, Recorder(tmp_path / "trial"), method="geometry")
    a.sample = "metalens"
    trace = []
    before = cam._focus
    result = a._pair(TASKS[-1], dict(x_um=0, y_um=10), trace)
    assert not result["accepted"] and len(trace) == 2
    assert cam.calls[-1][1] == pytest.approx(70)
    assert cam._focus == before
    assert len(json.loads((tmp_path / "trial/frames.json").read_text())) == 2
    assert not a._pair(TASKS[-1], dict(x_um=0, y_um=590), [])["accepted"]
    assert len(cam.calls) == 2


def test_detected_locations_do_not_depend_on_truth():
    a = fixture()
    s = list(refined.overview_proposals(a, 2.48, TASKS[5]))
    assert all(0 <= x < a.shape[1] and 0 <= y < a.shape[0] for x, y, _, _ in s)
    with pytest.raises(ValueError):
        stage(dict(tilt_deg=30), 0, 0)


def test_recovery_on_development_frames():
    root = Path(__file__).resolve().parents[2] / "v6" / "positives"
    if not (root / "index.csv").is_file():
        pytest.skip("Needs the initial diagnostic set")
    import csv

    for row in csv.DictReader((root / "index.csv").open()):
        if row["task"] not in ["4", "6"]:
            continue
        a = cv2.imread(str(root / row["file"]), 0)
        p = float(row["pixel_um"])
        fit = refined.assess(a, p, row["task_name"])
        assert fit["accepted"]
        assert (
            p
            * np.hypot(
                fit["x"] + 0.5 - float(row["x_px"]), fit["y"] + 0.5 - float(row["y_px"])
            )
            < 0.25
        )


def test_selected_probe_scope_and_current_specimen(tmp_path):
    from sem_defect_hunt.v6.memory import Agent, reuse

    c = Camera()
    agent6 = Agent(c, Recorder(tmp_path / "probes"), method="geometry")
    agent6.begin("metalens", (0, 0), stig=False)
    f = agent6.saved
    assert f["selected"] and f["sample"] == "metalens"
    assert reuse(f, TASKS[3]) is None
    assert reuse({**f, "selected": False}, TASKS[6]) is None
    assert reuse({**f, "tilt_deg": 30}, TASKS[6]) is None
    agent6.begin("asic", (0, 0), stig=False)
    assert agent6.saved["id"] != f["id"]


def test_two_panel_coverage_and_reuse(tmp_path):
    from sem_defect_hunt.v6.coverage_trial import TwoPanel

    for sign in [-1, 1]:
        cam = Camera()
        a = TwoPanel(cam, Recorder(tmp_path / f"coverage{sign}"), method="geometry")
        a.begin("metalens", (32, sign))
        assert a.regions == 1
        assert {v[1] for v in cam.calls} == {-150, 150}
        assert len(cam.calls) == 2
        for y in (-600, 0, 600):
            assert any(abs(y - c[1]) < 0.375 * c[2] for c in cam.calls)
