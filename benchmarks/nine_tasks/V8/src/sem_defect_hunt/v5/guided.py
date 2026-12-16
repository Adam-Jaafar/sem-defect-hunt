"""Exploratory overview-guided route using native held-out detector pixels.

A 2x2 mean of the stored detector samples substitutes for a survey. This cannot
model the true dose, focus, raster transfer time, or motion of a separate scan.
The policy sees only the survey, tile bounds, and the tiles it requests next.
"""

import argparse
import csv
import json
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .jepa import JEPADetector
from .replay import HEIGHT, VIEWS, WIDTH, _read, manifest, plan
from .vision import UNetDetector


def rank(overview, tiles):
    # Prioritize the strongest response within each footprint. Favor candidates
    # away from a tile boundary so that the detail image contains useful context.
    y, x = np.indices((HEIGHT, WIDTH), dtype="f")
    border = np.minimum(np.minimum(x, WIDTH - 1 - x), np.minimum(y, HEIGHT - 1 - y))
    confidence = 0.7 + 0.3 * np.minimum(border / 40.0, 1.0)
    weights = [
        float((overview[y : y + HEIGHT, x : x + WIDTH] * confidence).max())
        for x, y in tiles
    ]
    return sorted(range(len(tiles)), key=lambda j: -weights[j]), weights


def inspect(gray, tiles, detector):
    begin = time.perf_counter()
    coarse = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    heat = detector.predict(coarse)
    order, weights = rank(cv2.resize(heat, (gray.shape[1], gray.shape[0])), tiles)
    elapsed = time.perf_counter() - begin
    visited = []
    for j in order:
        x, y = tiles[j]
        t = time.perf_counter()
        z = detector.predict(gray[y : y + HEIGHT, x : x + WIDTH].copy())
        u, v = np.unravel_index(z.argmax(), z.shape)
        visited.append(
            dict(
                tile=j,
                priority=weights[j],
                x=x + int(v),
                y=y + int(u),
                score=float(z[u, v]),
                elapsed_ms=1000 * (time.perf_counter() - t),
            )
        )
        if z[u, v] >= detector.peak_threshold:
            break
    return visited, elapsed * 1000, (time.perf_counter() - begin) * 1000


def run(data, out, split):
    cv2.setNumThreads(1)
    nets = {"unet": UNetDetector(), "jepa": JEPADetector()}
    rows = manifest(data / "SEM_Seed_Splits.csv", split)
    rng = np.random.default_rng(50931)
    summaries, steps = [], []
    with zipfile.ZipFile(data / "SEM_Defect_Hunt_500_Targets.zip") as z:
        for row in rows:
            for view in VIEWS:
                image = _read(z, row[view + "_image"])
                tiles, _ = plan(image.shape, rng)
                traces = {k: inspect(image, tiles, model) for k, model in nets.items()}
                mask = _read(z, row[view + "_mask"])
                for k, (trace, survey, elapsed) in traces.items():
                    last = trace[-1]
                    accepted = last["score"] >= nets[k].peak_threshold
                    hit = bool(accepted and mask[last["y"], last["x"]])
                    common = dict(
                        target_id=row["target_id"],
                        specimen_seed=row["specimen_seed"],
                        view=view,
                        method=k,
                    )
                    summaries.append(
                        dict(
                            **common,
                            accepted=int(accepted),
                            hit=int(hit),
                            acquisitions=1 + len(trace),
                            survey_ms=survey,
                            elapsed_ms=elapsed,
                        )
                    )
                    for t, entry in enumerate(trace):
                        x, y = tiles[entry["tile"]]
                        steps.append(dict(**common, step=t + 1, x0=x, y0=y, **entry))
    out.mkdir(parents=True, exist_ok=True)
    for k, content in [("fields", summaries), ("steps", steps)]:
        with (out / (k + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(content[0]))
            w.writeheader()
            w.writerows(content)
    result = {}
    for k in nets:
        rr = [r for r in summaries if r["method"] == k]
        result[k] = dict(
            fields=len(rr),
            hits=sum(r["hit"] for r in rr),
            wrong_stops=sum(r["accepted"] - r["hit"] for r in rr),
            abstentions=sum(1 - r["accepted"] for r in rr),
            mean_views_including_overview=float(
                np.mean([r["acquisitions"] for r in rr])
            ),
            mean_analysis_ms=float(np.mean([r["elapsed_ms"] for r in rr])),
        )
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    a = p.parse_args()
    run(a.data, a.out, a.split)
