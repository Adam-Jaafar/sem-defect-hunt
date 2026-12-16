"""Regression checks on the original V7 SOI replay. There are no new exposures."""

import csv
import math
import os
from pathlib import Path

import cv2
import pytest

from sem_defect_hunt.v7 import gap_retry, soi

ROOT = Path(os.getenv("SEM_V7_ARCHIVE", "/tmp/v7data/runs"))


def test_unchanged_survey_and_input_guards():
    assert gap_retry.windows is soi.windows
    with pytest.raises(ValueError):
        gap_retry.detect(None, 0, soi.GAP)


@pytest.mark.skipif(
    not (ROOT / "checks.csv").exists(), reason="Requires paired V7 detector replay"
)
def test_archived_requests_and_confirmations():
    with (ROOT / "checks.csv").open() as stream:
        rows = [
            row
            for row in csv.DictReader(stream)
            if 1 <= int(row["rep"]) <= 10
            and row["task"] == "8"
            and row["role"] == "detail"
        ]
    blocked = 0
    requested = []
    verified = []
    for r in rows:
        rep = int(r["rep"])
        a = cv2.imread(str(ROOT / f"R{rep:02d}" / "T08" / (r["frame"] + ".png")), 0)
        assert a is not None
        p = float(r["pixel_um"])
        result = gap_retry.detect(a, p, soi.GAP)
        ask = result.get("refine", False)
        if r["intersects"] == "False":
            blocked += 1
            assert not (ask or result["accepted"])
        if ask or result["accepted"]:
            error = p * math.hypot(
                result["x"] + 0.5 - float(r["target_column"]),
                result["y"] + 0.5 - float(r["target_row"]),
            )
            assert error <= 0.25
            if ask:
                assert p > 0.035 and not result["accepted"]
                requested.append(rep)
            else:
                assert p <= 0.035
                verified.append(rep)
    assert blocked == 18
    assert sorted(requested) == list(range(1, 11))
    # An unacquired follow-up must not earn a retrospective pass.
    assert sorted(verified) == [1, *range(3, 11)]
