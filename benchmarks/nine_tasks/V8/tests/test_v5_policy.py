import json
from unittest.mock import patch

import numpy as np
import pytest

from sem_defect_hunt.v5.experts import TASKS
from sem_defect_hunt.v5.planner import GROUPS, WIDTHS, choose
from sem_defect_hunt.v5.policy import Agent, Recorder, stage


def sample():
    return dict(
        gray=np.zeros((384, 512), dtype=np.uint8),
        pixel_um=0.2,
        hfw_um=102.4,
        x_um=10.0,
        y_um=30.0,
        wall_s=0.1,
        tilt_deg=0.0,
        focus_mm=10.0,
    )


def test_stage_projection_and_tilt():
    f = sample()
    assert stage(f, 256, 192) == (10.0, 30.0)
    assert stage(f, 266, 182) == (8.0, 32.0)
    f["tilt_deg"] = 30
    with pytest.raises(ValueError):
        stage(f, 256, 192)


def test_briefs_present():
    assert sorted(x for g in GROUPS.values() for x in g) == sorted(TASKS)
    assert len(WIDTHS) == 9
    for widths in WIDTHS.values():
        assert list(widths) == sorted(widths, reverse=True)


def test_wrong_credential_never_sent(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "invalid")
    with patch("http.client.HTTPSConnection", side_effect=AssertionError):
        assert choose(TASKS[5], [{}, {}], True) == (0, "local_unconfigured")
        assert choose(TASKS[0], [{}, {}], False) == (0, "local")


def test_planner_cannot_emit_commands(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api00-" + "X" * 32)
    options = [dict(neural=0.5, structure=0.25, morphology=0.75, marker="PRIVATE")] * 2
    with patch("http.client.HTTPSConnection") as conn:
        r = conn.return_value.getresponse.return_value
        r.status = 200

        def response(txt):
            r.read.return_value = json.dumps({"content": [{"text": txt}]}).encode()
            return choose(TASKS[2], options, True)

        assert response("1") == (1, "claude")
        assert response("1 /actions") == (0, "local_fallback")
        assert response("2") == (0, "local_fallback")
        assert "PRIVATE" not in str(conn.return_value.request.call_args)


def test_real_retry_and_no_duplicate_acquisition(tmp_path):
    class Cam:
        count = 0

        def acquire(self, x, y, w, **kwargs):
            self.count += 1
            return dict(sample(), x_um=x, y_um=y, hfw_um=w)

    cam = Cam()
    run = Recorder(tmp_path / "run")
    a = Agent(cam, run, "geometry", max_retries=1)
    a.sample = "mems"
    a.survey = run.record(sample(), "survey", "mems")
    a.rank = lambda *args: ([dict(sx=5.0, sy=10.0), dict(sx=25.0, sy=12.0)], {})
    for task in TASKS[:2]:
        answer = a.inspect(task)
        assert not answer["result"]["accepted"]
        assert len(answer["steps"]) == 3
    assert cam.count == 2
    assert run.results[1]["new_frames"] == 0
    assert len(list(run.folder.glob("*.png"))) == 3
    assert len(json.loads((run.folder / "tasks.json").read_text())) == 2


def test_missing_image_cannot_become_answer(tmp_path):
    from sem_defect_hunt.v5.instrument import FrameRejected, SandboxError

    class Cam:
        count = 0

        def acquire(self, *args, **kwargs):
            self.count += 1
            if self.count == 1:
                raise FrameRejected("Invalid raster")
            return sample()

    cam = Cam()
    run = Recorder(tmp_path / "retry")
    agent = Agent(cam, run, "geometry", max_retries=1)
    agent.sample = "mems"
    agent.survey = run.record(sample(), "survey", agent.sample)
    agent.rank = lambda *args: ([dict(sx=5.0, sy=10.0), dict(sx=25.0, sy=12.0)], {})
    out = agent.inspect(TASKS[0])
    assert not out["result"]["accepted"] and cam.count == 2 and out["new_frames"] == 1
    assert out["steps"][0]["discarded_next"]["reason"] == "Invalid raster"
    agent.shared.clear()
    with patch.object(cam, "acquire", side_effect=SandboxError("invalid state")):
        with pytest.raises(SandboxError):
            agent.inspect(TASKS[0])


def test_fine_focus_selects_from_camera():
    from sem_defect_hunt.v5.instrument import Sandbox

    class Cam:
        _wd = 0.01

        def acquire(self, x, y, w, quality):
            return dict(sample(), focus_mm=self._focus * 1000)

    c = Cam()
    with patch(
        "sem_defect_hunt.v5.instrument._sharpness", side_effect=[1, 4, 2, 1, 2, 3]
    ):
        frames = Sandbox.fine_focus(c, 0.0, 0.0)
    assert (
        len(frames) == 6
        and frames[1]["selected"]
        and c._focus == pytest.approx(0.00992)
    )


def test_guided_search_has_one_overview_and_only_visits_requested_views():
    from sem_defect_hunt.v5.guided import inspect

    class CameraModel:
        seen = []
        peak_threshold = 0.8

        def predict(self, a):
            self.seen.append(a.shape)
            heat = np.zeros(a.shape, dtype=np.float32)
            if len(self.seen) == 1:
                heat[300, 450] = 1.0
            else:
                heat[40, 40] = 1.0
            return heat

    net = CameraModel()
    log, _, _ = inspect(np.zeros((768, 1024), np.uint8), [(0, 0), (640, 480)], net)
    assert len(log) == 1 and log[0]["tile"] == 1
    assert net.seen == [(384, 512), (288, 384)]


def test_detect_substrate_inside_wider_survey():
    """Regression for a broad square substrate that dominated a global threshold."""
    from pathlib import Path
    from PIL import Image
    from sem_defect_hunt.v5.policy import array_centers

    with Image.open(
        Path(__file__).parent / "fixtures" / "v5_metalens_survey.png"
    ) as im:
        a = np.asarray(im)
    assert not list(array_centers(np.full_like(a, 32)))
    initial = next(array_centers(a))
    assert 280 < initial["x"] < 310 and 210 < initial["y"] < 245
    # Test another native view of the survey without adding any pixels.
    translated = next(array_centers(a[30:, 60:]))
    assert (
        abs(translated["x"] + 60 - initial["x"]) < 10
        and abs(translated["y"] + 30 - initial["y"]) < 10
    )
