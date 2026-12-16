"""Unit checks for stage geometry, image reuse and separation from evaluation."""

from pathlib import Path
import json
import cv2
import pytest
from sem_defect_hunt.v7 import controller as c
from sem_defect_hunt.v5.policy import Recorder


class Camera:
    _wd = 0.01

    def __init__(self):
        self.calls = []
        self.image = cv2.imread(
            str(Path(__file__).parent / "fixtures/v5_metalens_survey.png"), 0
        )

    def acquire(self, x, y, width, quality, tilt_deg=0):
        self.calls.append((x, y, width, tilt_deg))
        return dict(
            x_um=x,
            y_um=y,
            hfw_um=width,
            focus_mm=1000 * self._focus,
            readouts={"stage": {"wd": self._wd}},
            pixel_um=width / self.image.shape[1],
            tilt_deg=tilt_deg,
            gray=self.image,
            wall_s=0.0,
        )


def test_pixel_centers_and_travel(tmp_path):
    a = c.Agent(Camera(), Recorder(tmp_path / "log"))
    a.begin("metalens")
    f = a.surveys[0]
    h, w = f["gray"].shape
    assert f["pixel_um"] == pytest.approx(1270 / w * (1 + 82e-6 / 0.04))
    assert c.centered(f, (w - 1) / 2, (h - 1) / 2) == pytest.approx((0.0, -150.0))
    assert c.centered(f, (w + 1) / 2, (h - 3) / 2) == pytest.approx(
        (-f["pixel_um"], -150.0 + f["pixel_um"])
    )
    with pytest.raises(ValueError):
        c.centered(dict(f, tilt_deg=30), 1, 1)
    with pytest.raises(ValueError):
        c.centered(f, 1, h)
    for x in [601.0, float("nan")]:
        with pytest.raises(ValueError):
            a.scan("missing_pillars", (x, 1, 116.0))
    assert len(a.camera.calls) == 2


def test_specimen_cache_and_focus(tmp_path):
    a = c.Agent(Camera(), Recorder(tmp_path / "log"))
    a.begin("metalens")
    f, reused = a.scan("missing_pillars", (9, 4, 116))
    assert not reused
    assert a.scan("unetched_film", (9.2, 4, 116))[0] is f
    assert not a.scan("unetched_film", (9, 4, 82))[1]
    a.camera._focus -= 0.000001
    assert not a.scan("unetched_film", (9, 4, 116))[1]
    a.begin("mems")
    assert not a.cache
    assert not a.scan("loose_particle", (9, 4, 116))[1]
    assert a.camera._focus == pytest.approx(0.009912)


def test_limit_and_logged_observations(tmp_path):
    path = tmp_path / "run"
    a = c.Agent(Camera(), Recorder(path), limit=1)
    a.begin("metalens")
    run = a.inspect("missing_pillars")
    assert run["new_frames"] <= 1 and len(a.camera.calls) <= 3
    for name in ("tasks.json", "frames.json"):
        s = (path / name).read_text()
        assert json.loads(s)
        assert all(
            k not in s for k in ('"seed"', '"truth"', '"site_x_um"', '"evaluator"')
        )
    bad = [dict(x, sample="mems") for x in a.surveys]
    with pytest.raises(ValueError):
        a.begin("metalens", previous=bad)


@pytest.mark.parametrize(
    "task,unit,value,accepted",
    [
        ("pillar_taper", "rad", 0.0, True),
        ("pillar_taper", "um", 0.2, False),
        ("particle_diameter", "um", 0.0, False),
        ("particle_diameter", "um", 2.1, True),
        ("unetched_film", "nm", 12.0, False),
        ("unetched_film", "um", float("nan"), False),
    ],
)
def test_measurement_units(task, unit, value, accepted):
    assert (
        c.validate(dict(accepted=True, unit=unit, value=value), task)["accepted"]
        == accepted
    )


def test_taper_alignment_and_guardrails():
    from sem_defect_hunt.v7.local import LocalOptics
    from unittest.mock import Mock

    cam = LocalOptics(".", "mems", 415)
    cam._page = Mock()
    cam._page.evaluate.return_value = {"stigX": -0.24, "stigY": 0.11}
    cam.prepare_taper()
    assert cam._stig == {"stigX": -0.24, "stigY": 0.11}
    script = cam._page.evaluate.call_args.args[0]
    assert "autoStig" in script and "metrics(" not in script
    cam._page.evaluate.return_value = {"stigX": -0.24, "stigY": 1.1}
    with pytest.raises(ValueError):
        cam.prepare_taper()
    assert cam._stig == {"stigX": -0.24, "stigY": 0.11}
