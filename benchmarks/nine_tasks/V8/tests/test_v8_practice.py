"""Offline V8 practice transport and manual adjustment regression tests.

All transport implementations are replaced by a local response queue before
the client is constructed. No user credentials or live services are used.
"""

import io
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from sem_defect_hunt.v8 import adjust
from sem_defect_hunt.v8 import practice as p

SID = "q" * 22
IDENTITY = {
    "operator": "example",
    "team": "unit",
    "kind": "agent",
    "competition": {"slug": "sem-defect-hunt"},
}
AXES = ("gtX", "gtY", "gsX", "gsY")


def brief(n=1, **changes):
    definition = {
        "id": p.IDS[n - 1],
        "title": "Practice (0 points) · " + p.LABELS[n - 1],
        "brief": "Practice only.",
        "specimen": p.SAMPLES[n - 1],
        "locked": sorted(p.AUTO),
        "budget": {"attempts": 3, "actions": 420, "time": 1200},
        "clock": {"mode": "simulated"},
        "answer": "measure" if n in (2, 7, 9) else "locate",
        "answer_format": {},
        "start": {},
        "timing": "wall",
        "restart": True,
        "status": "available",
        "tries": 0,
        "attempts_left": 3,
    }
    return {**definition, **changes}


def state(**changes):
    usage = {"actions_used": 0, "time_used": 0, "timing": "wall", "attempts_used": 0}
    return {
        "run": {**usage, **changes},
        "controls": dict.fromkeys(AXES, 0.0),
        "readouts": {
            "beam": True,
            "sampleLoaded": True,
            "stage": {"wd": 0.01},
            "gunTransmission": 0.99,
        },
    }


class Queue:
    def __init__(self):
        self.queue = []
        self.calls = []

    def request(self, method, path, payload, headers):
        self.calls.append((method, path))
        reply = self.queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        self.response = io.BytesIO(json.dumps(reply).encode())
        self.response.status = 201 if path.endswith("/start") else 200
        self.response.headers = {}

    def getresponse(self):
        return self.response

    def close(self):
        pass


@pytest.fixture
def camera(tmp_path, monkeypatch):
    transport = Queue()
    for cls in ("_CurlConnection", "_Connection", "_Persistent"):
        monkeypatch.setattr(p.base, cls, lambda: transport)
    monkeypatch.setattr(p.time, "sleep", lambda _: None)
    cam = p.Instrument(
        "z" * 43, 1, tmp_path, operator="example", team="unit", persistent=False
    )
    yield cam
    cam.shutdown()


@pytest.fixture
def opened(camera):
    c = camera
    c.http.queue.extend(
        [
            IDENTITY,
            brief(),
            {"id": SID, "challenge": brief(status="open", tries=1, session=SID)},
            state(),
        ]
    )
    c.open()
    assert c.http.calls == [
        ("GET", "/v1/me"),
        ("GET", "/v1/challenges/try-hunt-particle-find"),
        ("POST", "/v1/challenges/try-hunt-particle-find/start"),
        ("GET", f"/v1/sessions/{SID}/state"),
    ]
    assert SID not in json.dumps(c.events)
    assert "z" * 43 not in json.dumps(c.events)
    assert c._owner == p.digest(c.ident + SID)
    return c


def test_only_nine_zero_point_briefings(tmp_path):
    assert len(set(p.IDS)) == 9
    for n in range(1, 10):
        data = brief(n)
        assert p.check_brief(data, n)["id"].startswith("try-hunt-")
        with pytest.raises(PermissionError):
            p.check_brief(brief(n, id=data["id"][4:]), n)
    for bad in (0, 10, 18, True, 1.0, "1"):
        with pytest.raises(PermissionError):
            p.check_brief(brief(), bad)
        with pytest.raises(PermissionError):
            p.Instrument("z" * 43, bad, tmp_path)


@pytest.mark.parametrize(
    "changes",
    [
        {"title": "SEM Defect Hunt · Loose particle"},
        {"brief": "Scored run"},
        {"locked": sorted(p.AUTO - {"autoStig"})},
        {"specimen": "wrong"},
        {"timing": "simulated"},
        {"attempts_left": 2},
        {"budget": {"attempts": 1}},
        {"answer": "measure"},
        {"restart": False},
        {"clock": {"mode": "realtime"}},
        {"tries": 1, "status": "open", "session": SID},
        {"tries": 1, "status": "abandoned"},
    ],
)
def test_ineligible_start_never_writes(camera, changes):
    camera.http.queue.extend([IDENTITY, brief(**changes)])
    with pytest.raises(PermissionError):
        camera.open()
    assert [method for method, _ in camera.http.calls] == ["GET", "GET"]


@pytest.mark.parametrize(
    "wrong",
    [
        {"operator": "other"},
        {"kind": "human"},
        {"team": "other"},
        {"competition": {"slug": "other"}},
    ],
)
def test_wrong_operator_stops_after_identity(camera, wrong):
    camera.http.queue.append({**IDENTITY, **wrong})
    with pytest.raises(PermissionError):
        camera.open()
    assert camera.http.calls == [("GET", "/v1/me")]


def test_no_competition_answers_automatic_actions_or_restarts(opened):
    c = opened
    for op in [
        *p.AUTO,
        "submit",
        "score",
        "actions",
        "restart",
        "reveal",
        "start",
        "give-up",
        "close",
        "/v1/challenges/hunt-particle-find/start",
    ]:
        for packet in (None, {"name": "autoFocus"}):
            with pytest.raises(PermissionError):
                c._call(op, packet)
    assert len(c.http.calls) == 4
    c._sid = "w" * 22
    with pytest.raises(PermissionError):
        c.state()
    c.ident = "hunt-particle-find"
    with pytest.raises(PermissionError):
        c.briefing()
    assert len(c.http.calls) == 4


def test_start_is_single_use_and_does_not_retry_ambiguous_write(camera):
    with pytest.raises(PermissionError):
        camera._call("start")
    camera.http.queue.extend([IDENTITY, brief(), OSError("lost response")])
    with pytest.raises(RuntimeError):
        camera.open()
    with pytest.raises(PermissionError):
        camera._call("start")
    assert sum(method == "POST" for method, _ in camera.http.calls) == 1


def test_acquisition_controls_and_limits(opened):
    c = opened
    profile = dict.fromkeys(p.ALLOWED, 0.0)
    profile.update(
        p.RESET, mag=100, focus=0.009912, **p.optics.profile(c.settings, False)
    )
    assert c._route("set", {"values": profile}) == (
        "POST",
        f"/v1/sessions/{SID}/controls",
    )
    for extra in [
        {"stageY": 0.001},
        {"tilt": -1},
        {"hv": float("nan")},
        {"rot": 0.1},
        {"res": "invalid"},
        {"autoFocus": True},
    ]:
        with pytest.raises((PermissionError, ValueError)):
            c._call("set", {"values": {**profile, **extra}})
    for x in (-1.0, 0.0, 60.01):
        with pytest.raises(PermissionError):
            c._call("wait", {"seconds": x})
    for k, val in [("actions_used", 411), ("time_used", 1181)]:
        old = c.usage[k]
        c.usage[k] = val
        with pytest.raises(RuntimeError):
            c._send("image")
        c.usage[k] = old
    for invalid in [
        {"attempts_used": 1},
        {"timing": "simulated"},
        {"actions_used": 421},
    ]:
        with pytest.raises(PermissionError):
            c._track(state(**invalid))
    assert len(c.http.calls) == 4


def test_end_requires_verified_complete_owned_evidence(opened):
    c = opened
    folder = c.folder / "T01"
    folder.mkdir()

    def save(name, row):
        (folder / (name + ".json")).write_text(json.dumps(row))

    run = {"owner": c._owner, "challenge": c.ident, "usage": c.usage, "complete": True}
    save("frames", [{"id": "F001", "shape": [48, 64]}])
    save("tasks", [{"steps": [{"frame": "F001"}], "result": {"accepted": False}}])
    save("run", run)
    Image.new("L", (64, 48)).save(folder / "F001.png")
    p.verify_evidence(folder)
    with pytest.raises(PermissionError, match="disabled"):
        c.end_saved(folder)
    c._permit_end = True
    with pytest.raises(PermissionError, match="Unrelated"):
        c.end_saved(c.folder)
    for change in [
        {"owner": "other"},
        {"challenge": "scored"},
        {"complete": False},
        {"usage": {"attempts_used": 1}},
    ]:
        save("run", {**run, **change})
        with pytest.raises(PermissionError):
            c.end_saved(folder)
    save("run", run)
    save("frames", [{"id": "F002", "shape": [48, 64]}])
    with pytest.raises(PermissionError, match="Untraced"):
        c.end_saved(folder)
    save("frames", [{"id": "F001", "shape": [64, 48]}])
    with pytest.raises(ValueError, match="shape"):
        c.end_saved(folder)
    assert len(c.http.calls) == 4
    save("frames", [{"id": "F001", "shape": [48, 64]}])
    c.http.queue.extend([state(), {"status": "abandoned"}])
    assert c.end_saved(folder) == "abandoned"
    assert c.http.calls[-2:] == [
        ("GET", f"/v1/sessions/{SID}/state"),
        ("POST", f"/v1/sessions/{SID}/give-up"),
    ]
    assert c._sid is None
    with pytest.raises(PermissionError):
        c._call("give-up")


def test_source_fit_and_bounds(opened):
    c = opened
    origin = dict.fromkeys(AXES, 0.0)
    target = dict(zip(AXES, [0.16, -0.31, 0.27, -0.09]))

    def meter(v):
        return math.exp(-sum((target[k] - v[k]) ** 2 for k in AXES))

    c._meter = meter(origin)
    for k in AXES:
        for sign in (-1, 1):
            v = {**origin, k: 0.13 * sign}
            c.http.queue.extend(
                [{}, dict(state(), controls=v, readouts={"gunTransmission": meter(v)})]
            )
    c.http.queue.extend(
        [{}, dict(state(), controls=target, readouts={"gunTransmission": 1.0})]
    )
    r = c.align_source()
    assert r["settings"] == pytest.approx(target)
    assert r["after"] == 1.0 > r["before"]
    count = len(c.http.calls)
    assert c.align_source()["before"] == 1.0
    for v in (True, float("nan"), 1.1):
        with pytest.raises(ValueError):
            c._call("source", {"values": dict(origin, gtX=v)})
    assert len(c.http.calls) == count
    assert adjust.source_peak(0.8, 0.8, 0.8, 0.13) == 0.0
    for bad in (0, -0.1, float("inf"), 1.1):
        with pytest.raises(ValueError):
            adjust.source_peak(bad, 0.7, 0.8, 0.13)


def test_manual_tone_control_preserves_exposure_and_flat_fields(camera):
    blank = np.full((64, 64), 65, np.uint8)
    q = adjust.autocontrast(blank)
    assert (q["contrast"], q["brightness"]) == (28, -6)
    with pytest.raises(ValueError):
        adjust.autocontrast(blank.astype(float))
    dark = blank.copy()
    dark[:, 32:] = 80
    old = dict(camera.settings)
    adj = adjust.apply_tone(camera, dark)
    assert adj["contrast"] > 28 and adj["brightness"] > -6
    for k in ("survey_dwell_s", "detail_dwell_s", "spot", "hv"):
        assert camera.settings[k] == old[k]
    dark[:, 32:] = 255
    assert adjust.autocontrast(dark)["contrast"] < 28


def test_manual_focus_and_coils_reject_clipped_probe(monkeypatch):
    cam = SimpleNamespace(_focus=0.01, _stig={"stigX": 0.0, "stigY": 0.0})
    probes = []

    def capture(x, y, w, quality):
        assert (x, y, w, quality) == (1, 2, 20, False)
        probes.append((cam._focus, cam._stig.copy()))
        return {
            "id": f"F{len(probes):03}",
            "readouts": {},
            "gray": np.zeros((48, 64), np.uint8),
        }

    cam.acquire = capture

    def score(_):
        i = len(probes) - 1
        return {
            "score": [2, 4, 20, 5, 3, 4, 8][i],
            "edge_tiles": 4,
            "clipped_fraction": 0.3 if i == 2 else 0.0,
            "noise_proxy": 0.1,
        }

    monkeypatch.setattr(adjust, "optical_score", score)
    agent = SimpleNamespace(camera=cam, log=Mock(), sample="mems")
    steps = []
    result = adjust.optimize(agent, (1, 2, 20), "loose_particle", steps)
    assert result["selected"] == "F007"
    assert result["initial_score"] == 2 and result["selected_score"] == 8
    assert cam._focus == pytest.approx(0.01 - 1.1e-6)
    assert cam._stig == pytest.approx({"stigX": -0.21, "stigY": 0.21})
    assert len(steps) == len(probes) == agent.log.record.call_count == 7
    assert [s["frame"] for s in steps] == [f"F{i:03}" for i in range(1, 8)]
    assert "alignment_status" in steps[-1]
