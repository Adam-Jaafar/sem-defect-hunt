"""Local-only checks for the ungraded, standalone practice reviewer."""

from pathlib import Path
import base64
import io
import json
import pytest
from PIL import Image
from sem_defect_hunt.v8 import viewer


def _save(folder, key, obj):
    folder.mkdir(exist_ok=True)
    (folder / f"{key}.json").write_text(json.dumps(obj))


def _fixture(folder: Path):
    frames = []
    for i, role in enumerate(("survey", "alignment", "detail"), 1):
        fid = f"F{i:03}"
        item = dict(
            id=fid,
            sample="mems",
            shape=[48, 64],
            role=role,
            stage="not-public",
            x_um=0.0,
            y_um=float(i),
            focus_mm=10.00025,
            pixel_um=1.0,
            hfw_um=64.0,
            tilt_deg=0.0,
            readouts=dict(
                stage=dict(wd=0.01),
                focus=0.01000025,
                contrast=28,
                brightness=-6,
                stigX=0.1,
                stigY=-0.15,
            ),
        )
        frames.append(item)
        _save(folder, "frames", frames)
        Image.new("L", (64, 48), i).save(folder / (fid + ".png"))
    _save(
        folder,
        "tasks",
        [
            dict(
                task="loose_particle",
                specimen="mems",
                result=dict(accepted=False, reason="</script>"),
                steps=[
                    dict(frame="F001", action="Survey"),
                    dict(frame="F003", action="Check"),
                    dict(frame="F003", action="Measure", reused=True),
                ],
            )
        ],
    )
    _save(
        folder,
        "brief",
        dict(
            brief="Test briefing",
            answer_format=dict(tolerance=2e-6, tolerance_unit="m"),
        ),
    )
    _save(
        folder,
        "run",
        dict(
            total_s=1.0,
            owner="private-owner",
            usage=dict(attempts_used=0, actions_used=6, time_used=0.9, timing="wall"),
        ),
    )
    _save(folder, "evaluator", dict(truth="unread-truth"))


def test_all_scans_and_no_private_metadata(tmp_path):
    _fixture(tmp_path / "T01")
    data, images = viewer.collect(tmp_path)
    assert len(images) == 3
    case = data["cases"][0]
    assert case["attempts_used"] == 0 and case["tolerance"] == "2 µm"
    assert case["brief"] == "Test briefing"
    assert len(case["frames"][2]["checks"]) == 2
    probe = case["frames"][1]
    assert probe["checks"] == []
    assert (probe["stigX"], probe["stigY"], probe["contrast"], probe["brightness"]) == (
        0.1,
        -0.15,
        28,
        -6,
    )
    out = tmp_path / "review.html"
    assert viewer.build(tmp_path, out) == 3
    text = out.read_text()
    assert text.lower().count("</script>") == 1
    assert (
        "not-public" not in text
        and "private-owner" not in text
        and "unread-truth" not in text
    )
    assert "Unsubmitted" in text and "connect-src 'none'" in text
    assert "Task wall time" in text and "Stigmator X, Y" in text
    payloads = json.JSONDecoder().raw_decode(text.split(" pictures=", 1)[1])[0]
    assert len(payloads) == 3
    for raw in payloads:
        with Image.open(io.BytesIO(base64.b64decode(raw))) as img:
            assert img.size == (64, 48)
            img.verify()


def test_partial_records_and_ungraded_only(tmp_path):
    _fixture(tmp_path / "T01")
    (tmp_path / "T01/tasks.json").unlink()
    _save(tmp_path / "T09", "run", dict(status="open"))
    data, images = viewer.collect(tmp_path)
    assert len(images) == 3
    assert [x["n"] for x in data["cases"]] == [1, 9]
    assert data["cases"][0]["result"] == {}
    assert not data["cases"][1]["frames"]
    _save(tmp_path / "T01", "run", dict(usage=dict(attempts_used=1)))
    with pytest.raises(ValueError, match="no submissions"):
        viewer.collect(tmp_path)


def test_bad_ids_and_incomplete_evidence(tmp_path):
    with pytest.raises(ValueError, match="No practice"):
        viewer.collect(tmp_path)
    _fixture(tmp_path / "T01")
    (tmp_path / "T01/F003.png").unlink()
    with pytest.raises(FileNotFoundError):
        viewer.collect(tmp_path)
    _save(tmp_path / "T01", "frames", [dict(id="../private")])
    with pytest.raises(ValueError, match="frame ID"):
        viewer.collect(tmp_path)


def test_preliminary_answer_and_transmission(tmp_path):
    _fixture(tmp_path / "T01")
    _save(
        tmp_path / "T01",
        "run",
        dict(
            complete=False, source=dict(before=0.31, after=0.98, settings=dict(gsX=0.1))
        ),
    )
    data, _ = viewer.collect(tmp_path)
    case = data["cases"][0]
    assert case["result"] == {}
    assert case["source"] == dict(before=0.31, after=0.98)
