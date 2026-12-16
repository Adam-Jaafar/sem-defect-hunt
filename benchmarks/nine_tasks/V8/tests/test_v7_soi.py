"""SOI controller regressions from previously acquired native detector fields."""

import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from sem_defect_hunt.v7.soi import GAP, PAD, detect, windows

ROOT = Path(__file__).resolve().parents[1]
ARCH = Path(os.getenv("SEM_V6_EVIDENCE", ROOT.parent / "v6"))
DEV = Path(os.getenv("SEM_V7_SOI_DEV", "/tmp/v7data/soidev"))


def test_fail_closed():
    a = cv2.imread(str(ROOT / "tests/fixtures/v5_metalens_survey.png"), 0)
    for task in [GAP, PAD]:
        assert not windows([], task)
        for pitch in (0, -1, float("nan")):
            with pytest.raises(ValueError):
                detect(a, pitch, task)
        with pytest.raises(ValueError):
            detect(a[:, :, None], 0.13, task)
    with pytest.raises(ValueError):
        detect(a, 0.13, "unknown")
    with pytest.raises(ValueError):
        windows([], "unknown")


@pytest.mark.parametrize("task,n", [(PAD, 3), (GAP, 8)])
def test_location_inferred_from_survey_and_stage(task, n):
    folder = ARCH / f"two_surveys/task_{n:02d}"
    if not (folder / "frames.json").is_file():
        pytest.skip("Requires V6 paired surveys")
    inputs = json.loads((folder / "frames.json").read_text())[:2]
    for f in inputs:
        f["gray"] = cv2.imread(str(folder / (f["id"] + ".png")), 0)
    visits = windows(inputs, task)
    assert 2 <= len(visits) <= 7
    shifted = windows(
        [{**f, "x_um": f["x_um"] + 8, "y_um": f["y_um"] - 4} for f in inputs], task
    )
    assert np.allclose(np.asarray(visits) + [8, -4, 0], shifted)
    ref = json.loads((folder / "evaluator.json").read_text())
    assert any(
        abs(x + ref["site_x_um"]) < w / 2 and abs(y + ref["site_z_um"]) < 0.375 * w
        for x, y, w in visits
    )


@pytest.mark.parametrize("task,n", [(PAD, 3), (GAP, 8)])
def test_development_fields(task, n):
    if not (DEV / f"{n}_1_3.json").exists():
        pytest.skip("Requires the native SOI development set")
    for index in (0, 1):
        for view in (0, 3):
            stem = DEV / f"{n}_{index}_{view}"
            a = cv2.imread(str(stem.with_suffix(".png")), 0)
            m = json.loads(stem.with_suffix(".json").read_text())
            p = m["pixel_um"]
            r = detect(a, p, task)
            if task == GAP and view == 0:
                assert r.get("refine") and not r["accepted"]
            else:
                assert r["accepted"]
            assert math.hypot(r["x"] + 0.5 - m["px"], r["y"] + 0.5 - m["py"]) * p < 0.25


def test_recheck_existing_native_closeups():
    folder = ARCH / "positives"
    if not (folder / "index.csv").exists():
        pytest.skip("Requires V6 original guided data")
    with (folder / "index.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["task_name"] not in (PAD, GAP):
                continue
            image = cv2.imread(str(folder / row["file"]), -1)
            result = detect(image, float(row["pixel_um"]), row["task_name"])
            assert result["accepted"]


def test_native_search_fields_and_empty_neighbors():
    if not (DEV / "3_1_r2.png").is_file():
        pytest.skip("Requires native SOI routed development fields")
    for stem in sorted(DEV.glob("?_?_r*.json")):
        a = cv2.imread(str(stem.with_suffix(".png")), 0)
        m = json.loads(stem.read_text())
        p = m["pixel_um"]
        task = GAP if stem.name.startswith("8") else PAD
        r = detect(a, p, task)
        if not (0 <= m["px"] < a.shape[1] and 0 <= m["py"] < a.shape[0]):
            assert not (r["accepted"] or r.get("refine"))
        else:
            assert r.get("refine") if task == GAP else r["accepted"]
            assert math.hypot(r["x"] + 0.5 - m["px"], r["y"] + 0.5 - m["py"]) * p < 0.25
