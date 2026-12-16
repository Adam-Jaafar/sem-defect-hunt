"""Check 16-bit detector arrays, exact pixel slices, grouping and coordinates."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def digest(a):
    return hashlib.sha256(a).hexdigest()


def read(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def check(root):
    frames = read(root / "frames.jsonl")
    crops = read(root / "crops.jsonl")
    points = list(csv.DictReader((root / "pillar_tops.csv").open()))
    groups = defaultdict(set)
    rows = defaultdict(list)
    for r in crops + points:
        rows[r["frame"]].append(r)
    assert set(rows).issubset({f["id"] for f in frames})
    assert set(range(1, 10)) == {t for r in crops for t in r["tasks"]}
    assert len({f["pixel_sha256"] for f in frames}) == len(frames)
    seen = set()
    visited = set()
    for f in frames:
        groups[(f["sample"], f["seed"])].add(f["split"])
        p = root / "frames" / (f["id"] + ".png")
        assert digest(p.read_bytes()) == f["sha256"], p
        a = np.asarray(Image.open(p))
        assert a.dtype == np.uint16 and a.shape == (768, 1024)
        assert digest(a.tobytes()) == f["pixel_sha256"]
        for r in rows[f["id"]]:
            assert r["split"] in (f["split"], "review")
            if "patch" in r:
                x, y, u, v = [int(r[n]) for n in ("x0", "y0", "x1", "y1")]
                assert (
                    int(r["x_px"]) == (x + u - 1) // 2
                    and int(r["y_px"]) == (y + v - 1) // 2
                )
                path = r["patch"]
                expected = r["pixel_sha256"]
            else:
                x, y, u, v = r["box"]
                path = r["path"]
                expected = r["crop_pixel_sha256"]
                assert r["defect_truth"] == "unknown"
                assert (
                    bool(r["mask"]) == bool(r["diameter_um"]) == (r["use"] == "measure")
                )
                if r["mask"]:
                    m = Image.new("L", (u - x, v - y))
                    ImageDraw.Draw(m).polygon(
                        [(round(i - x), round(j - y)) for i, j in r["polygon"]],
                        fill=255,
                    )
                    assert np.array_equal(
                        np.asarray(m), np.asarray(Image.open(root / r["mask"]))
                    )
            assert 0 <= x < u <= 1024 and 0 <= y < v <= 768
            b = np.asarray(Image.open(root / path))
            assert b.dtype == np.uint16 and np.array_equal(a[y:v, x:u], b), path
            assert expected == digest(b.tobytes()) and expected not in seen
            seen.add(expected)
            visited.add(path)
    assert all(len(s) == 1 for s in groups.values())
    assert visited == {
        p.relative_to(root).as_posix()
        for sub in ["crops", "pillar_tops"]
        for p in (root / sub).rglob("*.png")
    }
    print(
        len(frames),
        "frames",
        len(groups),
        "sample-seed groups",
        len(crops),
        "region crops",
        len(points),
        "pillar patches",
    )
    print(Counter(r["use"] for r in crops))
    print(Counter(r["split"] for r in crops))
    print("Verified raw pixels and hashes, masks, grouping, and all nine task indices.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    check(Path(sys.argv[1]))
