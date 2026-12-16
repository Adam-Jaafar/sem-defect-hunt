"""Native archive checks for the local short-circuit fallback."""

import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from sem_defect_hunt.v7 import bridge_retry, wires
from sem_defect_hunt.v7.controller import calibrate, centered
from sem_defect_hunt.v8 import short_retry

ROOT = Path(os.environ.get("SEM_STRESS_RECORDS", "/home/agent/semreview"))
ARCHIVE = Path(os.environ.get("SEM_V7_ARCHIVE", "/tmp/v7data/runs"))
GUIDED = (
    Path(os.environ.get("SEM_V6_RESULTS", Path(__file__).resolve().parents[2] / "v6"))
    / "positives"
)


def test_unchanged_short_circuit_search():
    assert short_retry.windows is bridge_retry.windows
    blank = np.full((384, 512), 100, np.uint8)
    assert not short_retry.detect(blank, 25 / 512, "short_circuit")["accepted"]
    with pytest.raises(ValueError):
        short_retry.detect(blank, 0, "short_circuit")


def _check(folder):
    records = json.loads((folder / "frames.json").read_text())
    meta = json.loads((folder / "evaluator.json").read_text())
    target = (-meta["site_x_um"], -meta["site_z_um"])
    for frame in records:
        if frame["role"] != "detail" or frame["hfw_um"] > 27:
            continue
        frame["gray"] = cv2.imread(str(folder / (frame["id"] + ".png")), 0)
        f = calibrate(frame)
        result = short_retry.detect(f["gray"], f["pixel_um"], "short_circuit")
        if result["accepted"]:
            yield math.dist(centered(f, result["x"], result["y"]), target)
        else:
            yield None


@pytest.mark.skipif(
    not (ROOT / "bridge/R03/T05/evaluator.json").exists(),
    reason="Requires V7 stress test",
)
def test_archived_short_retry():
    d = ROOT / "bridge/R03/T05"
    a = cv2.imread(str(d / "F006.png"), 0)
    assert not wires.detect(a, 25 / 1024, "short_circuit")["accepted"]
    errors = list(_check(d))
    assert len(errors) == 1 and errors[0] < 0.1


@pytest.mark.skipif(
    not (ARCHIVE / "R10/T05/evaluator.json").exists(), reason="Requires V7 archive"
)
def test_no_archived_offsite_confirmation():
    assert [r for f in sorted(ARCHIVE.glob("R??/T05")) for r in _check(f)] == [None] * 4


@pytest.mark.skipif(
    not (GUIDED / "index.csv").exists(), reason="Requires V6 guided examples"
)
def test_existing_guided_confirmations():
    tested = 0
    with (GUIDED / "index.csv").open() as stream:
        for item in csv.DictReader(stream):
            if item["task"] != "5":
                continue
            tested += 1
            a = cv2.imread(str(GUIDED / item["file"]), 0)
            p = float(item["pixel_um"])
            result = short_retry.detect(a, p, "short_circuit")
            assert result["accepted"]
            assert (
                math.dist(
                    (result["x"] + 0.5, result["y"] + 0.5),
                    (float(item["x_px"]), float(item["y_px"])),
                )
                * p
                < 0.6
            )
    assert tested == 2
