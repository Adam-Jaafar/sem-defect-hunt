"""A hint can ask for a detail image but cannot certify an open track."""

import numpy as np
from sem_defect_hunt.v8 import track


def test_uniform_exposure():
    for pitch in (0.0176, 0.119):
        frame = np.full((768, 1024), 105, np.uint8)
        assert track.valley(frame, pitch) is None
        assert track.terminations(frame, pitch) is None
        assert not track.detect(frame, pitch, "open_track")["accepted"]


def test_hint_only(monkeypatch):
    monkeypatch.setattr(track.track_retry, "detect", lambda *a: dict(accepted=False))
    monkeypatch.setattr(track, "valley", lambda *a: (121, 222))
    hit = track.detect(None, 0.119, "open_track")
    assert hit["refine"] and not hit["accepted"]
    assert (hit["x"], hit["y"]) == (121, 222)
