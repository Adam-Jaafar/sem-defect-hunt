"""Offset retries only follow rejected taper detail frames."""

import pytest
from sem_defect_hunt.v8.controller import Agent, v7


def test_taper_detail_retries_once_at_neighbor(monkeypatch):
    calls = []

    def scan(self, task, where):
        calls.append(where)
        if len(calls) == 1:
            raise v7.FrameRejected("mixed")
        return {"id": "F020"}, False

    monkeypatch.setattr(v7.Agent, "scan", scan)
    policy = Agent(None, None)
    policy.corrections = {}
    policy.cache = {}
    assert policy.scan("pillar_taper", (0.0, 0.0, 5.6))[0]["id"] == "F020"
    assert calls == [(0.0, 0.0, 5.6), (14.0, 0.0, 5.6)]
    assert "taper_recovery" in policy.corrections


@pytest.mark.parametrize(
    "task,site",
    [
        ("particle_diameter", (0.0, 0.0, 5.6)),
        ("pillar_taper", (590.0, 0.0, 5.6)),
        ("pillar_taper", (20.0, 20.0, 116.0)),
    ],
)
def test_other_rejections_propagate(task, site, monkeypatch):
    calls = []

    def scan(self, *args):
        calls.append(args)
        raise v7.FrameRejected("mixed")

    monkeypatch.setattr(v7.Agent, "scan", scan)
    with pytest.raises(v7.FrameRejected):
        Agent(None, None).scan(task, site)
    assert len(calls) == 1
