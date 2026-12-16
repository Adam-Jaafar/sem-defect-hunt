"""Tests on native V7 snapshots. Replayed cases were used in detector development."""

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from sem_defect_hunt.v7 import soi
from sem_defect_hunt.v7.controller import calibrate, centered
from sem_defect_hunt.v8 import gap

ROOT = Path(os.environ.get("SEM_STRESS_RECORDS", "/home/agent/semreview"))
ARCHIVE = Path(os.environ.get("SEM_V7_ARCHIVE", "/tmp/v7data/runs"))


def test_retain_survey_and_reject_unsupported_fields():
    assert gap.windows is soi.windows
    blank = np.full((384, 512), 128, np.uint8)
    with pytest.raises(ValueError):
        gap.detect(blank, 0, soi.GAP)
    with pytest.raises(ValueError):
        gap.detect(np.nan, 0.1, soi.GAP)
    with pytest.raises(ValueError):
        gap.detect(blank, 0.1, "unknown")
    for pitch in [7 / 512, 5 / 512, 125 / 512]:
        det = gap.detect(blank, pitch, soi.GAP)
        assert not det["accepted"] and not det.get("refine")


def _frames(folder):
    records = json.loads((folder / "frames.json").read_text())
    for frame in records:
        if frame["role"] != "detail":
            continue
        frame["gray"] = cv2.imread(str(folder / (frame["id"] + ".png")), 0)
        assert frame["gray"] is not None
        yield calibrate(frame)


def _run(folder):
    """Compare candidate to the reference only after inferring from pixels."""
    meta = json.loads((folder / "evaluator.json").read_text())
    target = [-meta["site_x_um"], -meta["site_z_um"]]
    hits, negatives = 0, 0
    for f in _frames(folder):
        gray, p = f["gray"], f["pixel_um"]
        answer = gap.detect(gray, p, soi.GAP)
        dx, dy = target[0] - f["x_um"], target[1] - f["y_um"]
        h, w = gray.shape
        if abs(dx) > p * w / 2 or abs(dy) > p * h / 2:
            negatives += 1
            assert not (answer["accepted"] or answer.get("refine"))
        if answer["accepted"]:
            assert 6.7 < p * w < 7.3
            estimate = centered(f, answer["x"], answer["y"])
            # Practice T08 specifies 0.45 µm. No official sharpness grade here.
            assert math.dist(estimate, target) <= 0.45
            hits += 1
    return hits, negatives


@pytest.mark.skipif(
    not (ROOT / "gaptest/R12/T08/evaluator.json").exists(),
    reason="Requires unpacked SEM V7 stress-test records",
)
def test_retrospective_gap_replay():
    hits = []
    negatives = 0
    for rep in range(1, 13):
        group = "baseline" if rep <= 3 else "extra" if rep <= 6 else "gaptest"
        count, missed = _run(ROOT / group / f"R{rep:02}/T08")
        negatives += missed
        if count:
            hits.append(rep)
    assert negatives == 34
    assert hits == [2, 3, 4, 5, 6, 7, 9, 10, 11, 12]


@pytest.mark.skipif(
    not (ROOT / "offsite/R12/T08/frames.json").exists(),
    reason="Requires neighboring electrode fields",
)
def test_offsite_replay():
    count = 0
    for folder in sorted((ROOT / "offsite").glob("R??/T08")):
        for f in _frames(folder):
            count += 1
            a = f["gray"].astype(np.uint16) << 8
            answer = gap.detect(a, f["pixel_um"], soi.GAP)
            assert not (answer["accepted"] or answer.get("refine"))
    assert count == 12


@pytest.mark.skipif(
    not (ARCHIVE / "R10/T08/evaluator.json").exists(),
    reason="Requires prepared V7 detector records",
)
def test_prepared_fields():
    trial = [_run(ARCHIVE / f"R{n:02}/T08") for n in range(1, 11)]
    # R02 has no original detail exposure. A request to refine is not a pass.
    assert [a for a, _ in trial] == [1, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    assert sum(n for _, n in trial) == 18
