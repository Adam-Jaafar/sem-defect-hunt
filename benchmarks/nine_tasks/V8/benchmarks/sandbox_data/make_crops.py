"""Extract real SEM crops, registered masks and reproducible split manifests."""

import argparse
import csv
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

TASKS = [
    "",
    "Loose particle",
    "Particle diameter",
    "Cracked pad",
    "Open track",
    "Short circuit",
    "Missing pillars",
    "Unetched film",
    "Electrode gap",
    "Pillar taper",
]


def rows(f):
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()]


def export(dst, stem, arr):
    with (dst / (stem + ".jsonl")).open("w") as f:
        for row in arr:
            print(json.dumps(row, allow_nan=False), file=f)
    if arr:
        keys = list(dict.fromkeys(k for row in arr for k in row if k != "polygon"))
        with (dst / (stem + ".csv")).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(arr)


def area(z):
    return max(0, z[2] - z[0]) * max(0, z[3] - z[1])


def overlap(a, b):
    xy = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return area(xy) / min(area(a), area(b))


def windows(b, rng, particle, neighbors=()):
    x, y, u, v = map(int, b)
    assert 0 <= x < u <= 1024 and 0 <= y < v <= 768, b
    width, height = u - x, v - y
    if particle:
        # Shift the enclosing crop without resizing, rotating or moving the particle.
        side = min(768, max(56, math.ceil(1.62 * max(width, height) / 16) * 16))
        xx, yy = (x + u) // 2, (y + v) // 2
        x = max(0, min(xx - side // 2, 1024 - side))
        y = max(0, min(yy - side // 2, 768 - side))
        w = [x, y, x + side, y + side]
        if w[0] > b[0] or w[1] > b[1] or w[2] < b[2] or w[3] < b[3]:
            return
        yield w
    else:
        side = min(128, width, height)
        if side < 64:
            return
        boxes = []
        for _ in range(200):
            a = rng.randint(x, u - side)
            d = rng.randint(y, v - side)
            box = [a, d, a + side, d + side]
            if any(overlap(box, k) > 0.18 for k in boxes):
                continue
            yield box
            boxes.append(box)
            if len(boxes) >= 24:
                break


def extract(root, seed=462071):
    frames = {x["id"]: x for x in rows(root / "frames.jsonl")}
    regions = rows(root / "regions.jsonl")
    record = []
    seen = set()
    ledger = {}
    for sub in ["masks", "crops", "tasks"]:
        (root / sub).mkdir(exist_ok=True)
    for key, f in frames.items():
        parts = [r for r in regions if r["frame"] == key]
        if not parts:
            continue
        raw = np.asarray(Image.open(root / "frames" / (key + ".png")))
        assert raw.shape == (768, 1024) and raw.dtype == np.uint16
        for j, r in enumerate(parts):
            particle = r["label"] == "particle"
            use = "context" if r["quality"] == "high" else "review"
            if particle:
                use = "review"
                if r.get("location_quality", r["quality"]) == "high":
                    use = "location"
                if r.get("diameter_quality", r["quality"]) == "high" and f["mag"] > 300:
                    use = "measure"
            tasks = (
                [1, 2]
                if particle and f["mag"] > 300
                else [1]
                if particle
                else r["tasks"]
            )
            poly = r.get("polygon", [])
            diameter = r.get("diameter_um") if use == "measure" else None
            for k, b in enumerate(
                windows(r["box"], random.Random(f"{seed}_{key}_{j}"), particle)
            ):
                if not particle and any(
                    overlap(b, z) > 0.35 for z in ledger.get(key, [])
                ):
                    continue
                x, y, u, v = b
                a = raw[y:v, x:u].copy()
                h = hashlib.sha256(a.tobytes()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                ledger.setdefault(key, []).append(b)
                ident = f"{key}_r{j + 1:02d}_c{k + 1:02d}"
                path = f"crops/{f['source']}/{r['label']}/{ident}.png"
                (root / path).parent.mkdir(exist_ok=True, parents=True)
                Image.fromarray(a).save(root / path, compress_level=1)
                mask = None
                if use == "measure" and poly:
                    m = Image.new("L", (u - x, v - y), 0)
                    ImageDraw.Draw(m).polygon(
                        [(round(px - x), round(py - y)) for px, py in poly], fill=255
                    )
                    mask = "masks/" + ident + ".png"
                    m.save(root / mask)
                p = {
                    d: f[d]
                    for d in (
                        "source",
                        "sample",
                        "seed",
                        "split",
                        "mag",
                        "tilt_deg",
                        "pixel_nm",
                        "stage_x_um",
                        "stage_y_um",
                    )
                }
                p["split"] = "review" if use == "review" else p["split"]
                p.update(
                    id=ident,
                    frame=key,
                    path=path,
                    tasks=tasks,
                    label=r["label"],
                    use=use,
                    box=b,
                    region=r["box"],
                    polygon=poly,
                    diameter_um=diameter,
                    mask=mask,
                    note=r["note"],
                    crop_pixel_sha256=h,
                    defect_truth="unknown",
                )
                if particle:
                    p["object_box_in_crop"] = [
                        r["box"][0] - x,
                        r["box"][1] - y,
                        r["box"][2] - x,
                        r["box"][3] - y,
                    ]
                if abs(f["tilt_deg"]) < 1e-6:
                    p.update(
                        center_x_um=round(
                            p["stage_x_um"]
                            + (512 - (x + u) * 0.5) * p["pixel_nm"] / 1000,
                            6,
                        ),
                        center_y_um=round(
                            p["stage_y_um"]
                            + (384 - (y + v) * 0.5) * p["pixel_nm"] / 1000,
                            6,
                        ),
                    )
                record.append(p)
    export(root, "crops", record)
    summary = []
    for t, name in enumerate(TASKS[1:], 1):
        sub = [q for q in record if t in q["tasks"]]
        export(root / "tasks", f"{t:02}_" + name.lower().replace(" ", "_"), sub)
        Counter((q["source"], q["use"]) for q in sub)
        summary.append(
            {
                "task": t,
                "name": name,
                "frames": len({q["frame"] for q in sub}),
                "fresh_frames": len(
                    {q["frame"] for q in sub if q["source"] == "fresh"}
                ),
                "fresh_crops": sum(q["source"] == "fresh" for q in sub),
                "archive_crops": sum(q["source"] == "archive" for q in sub),
                "location_or_measure": sum(
                    q["use"] in ("location", "measure") for q in sub
                ),
                "context": sum(q["use"] == "context" for q in sub),
                "review": sum(q["use"] == "review" for q in sub),
                "official_labels": 0,
            }
        )
    export(root, "task_counts", summary)
    print("crop count", len(record), Counter((q["source"], q["use"]) for q in record))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    extract(ap.parse_args().root)
