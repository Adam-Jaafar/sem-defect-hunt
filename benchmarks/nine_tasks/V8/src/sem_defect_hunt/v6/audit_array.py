"""Compare frozen V5/V6 image checks on archived digital-twin frames.

Run with --archive v3/hunt_ui/release --low v3/hunt_ui/low --split validation
--out v6/array. Labels are available to the evaluator only. Each native control
is the larger left/right strip disjoint from the entire annotated context box,
capped at half the field width. That strip can contain unlabelled anomalies.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from ..v5 import experts
from . import array

TASKS = {6: "missing_pillars", 7: "unetched_film"}
SITE_SIDE_FRACTION = {6: 0.10, 7: 0.10}
FILM_ERROR_FRACTION = 0.03


def inspect(method, gray, pitch, task):
    start = time.perf_counter()
    options = method.propose(gray, pitch, task)
    split = time.perf_counter()
    result = (
        method.verify(gray, pitch, task, options[0].x, options[0].y)
        if options
        else {"accepted": False, "reason": "no proposal"}
    )
    stop = time.perf_counter()
    return dict(
        proposals=len(options),
        rank_ms=(split - start) * 1000,
        verify_ms=(stop - split) * 1000,
        total_ms=(stop - start) * 1000,
        accepted=result["accepted"],
        reason=result["reason"],
        x=result.get("x"),
        y=result.get("y"),
        score=options[0].score if options else None,
        value=result.get("value"),
        unit=result.get("unit"),
    )


def control_x(row, width):
    left, right = int(row["crop_left"]), int(row["crop_right"])
    if not 0 <= left < right <= width:
        raise ValueError("invalid exclusion box")
    if left >= width - right:
        return 0, min(left, width // 2)
    return max(right, width // 2), width


def evaluate(archive, gain, split):
    with (archive / "manifest.csv").open(encoding="utf-8-sig") as f:
        manifest = [r for r in csv.DictReader(f) if int(r["task"]) in TASKS]
    splits = {}
    for row in manifest:
        if splits.setdefault(row["seed"], row["split"]) != row["split"]:
            raise ValueError("seed leakage across splits")
    for row in manifest:
        if row["split"] != split:
            continue
        index = int(row["task"])
        pitch = float(row["effective_pixel_um"])
        path = archive / row["full_frame"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256_png"]:
            raise ValueError(f"Input digest mismatch in {row['uid']}")
        original = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if original.dtype != np.uint16 or original.ndim != 2:
            raise ValueError("expected original single-channel uint16 frame")
        a = (original >> 8).astype(np.uint8)
        for case in ("full", "off_target"):
            start, end = (
                (0, a.shape[1]) if case == "full" else control_x(row, a.shape[1])
            )
            field = np.ascontiguousarray(a[:, start:end])
            for name, model in [("v5", experts), ("v6", array)]:
                result = inspect(model, field, pitch, TASKS[index])
                # The archived coordinate convention is centred at (0.5, 0.5).
                # Proposals use integer zero-based pixel centres.
                error, correct, relative = None, None, None
                tolerance = SITE_SIDE_FRACTION[index] * float(row["scale_value_um"])
                if case == "full":
                    if result["x"] is not None:
                        error = pitch * math.hypot(
                            result["x"] + 0.5 - float(row["center_x_px"]),
                            result["y"] + 0.5 - float(row["center_y_px"]),
                        )
                    correct = result["accepted"] and error <= tolerance
                    if index == 7:
                        if result["accepted"] and result["unit"] == "um":
                            relative = abs(
                                result["value"] / float(row["target_value"]) - 1
                            )
                        correct = (
                            correct
                            and relative is not None
                            and relative <= FILM_ERROR_FRACTION
                        )
                yield dict(
                    uid=row["uid"],
                    seed=row["seed"],
                    task=index,
                    gain=gain,
                    split=split,
                    method=name,
                    case=case,
                    left_px=start,
                    right_px=end,
                    pixel_um=pitch,
                    tolerance_um=tolerance,
                    film_relative_error=relative,
                    center_error_um=error,
                    hit=correct,
                    **result,
                )


def summarize(rows):
    groups = []
    for gain in sorted({r["gain"] for r in rows}):
        for task in (*TASKS, "all"):
            for method in ("v5", "v6"):
                panel = [
                    r
                    for r in rows
                    if r["gain"] == gain
                    and r["method"] == method
                    and (r["task"] == task or task == "all")
                ]
                full = [r for r in panel if r["case"] == "full"]
                off = [r for r in panel if r["case"] == "off_target"]
                errors = [r["center_error_um"] for r in full if r["accepted"]]
                relative = [
                    r["film_relative_error"]
                    for r in full
                    if r["film_relative_error"] is not None
                ]
                groups.append(
                    dict(
                        gain=gain,
                        task=task,
                        method=method,
                        n=len(full),
                        proposed=sum(r["proposals"] > 0 for r in full),
                        accepted=len(errors),
                        hits=sum(r["hit"] for r in full),
                        median_error_um=statistics.median(errors) if errors else None,
                        film_median_abs_pct=100 * statistics.median(relative)
                        if relative
                        else None,
                        film_max_abs_pct=100 * max(relative) if relative else None,
                        off_target_n=len(off),
                        off_target_alarms=sum(r["accepted"] for r in off),
                        median_full_ms=statistics.median(r["total_ms"] for r in full),
                        median_off_ms=statistics.median(r["total_ms"] for r in off),
                    )
                )
    return groups


def audit_tilt(folder, out):
    """Run both pair methods on new, registered detector images, using no labels."""
    from . import taper

    with (folder / "index.csv").open(encoding="utf-8-sig") as fp:
        rows = [row for row in csv.DictReader(fp) if row["task"] == "9"]
    records = []
    for case in sorted({r["case"] for r in rows}):
        by_angle = {float(r["tilt_deg"]): r for r in rows if r["case"] == case}
        for angles in ((15.0, 30.0), (30.0, 45.0)):
            if not all(a in by_angle for a in angles):
                continue
            pair = [by_angle[a] for a in angles]
            if pair[0]["seed"] != pair[1]["seed"]:
                raise ValueError("Mixing specimens in a tilt pair")
            frames = []
            for row in pair:
                path = folder / row["file"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError("Image hash mismatch")
                raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                if raw.dtype != np.uint16 or raw.ndim != 2:
                    raise ValueError("Expected single-channel native detector")
                frames.append((raw >> 8).astype(np.uint8))
            pitches = tuple(float(row["pixel_um"]) for row in pair)
            t = time.perf_counter()
            # V5 requires the centre of the proposed site. Use the image
            # midpoint for both, without exposing any label coordinates.
            h, w = frames[0].shape
            old = experts.verify_taper(
                *frames,
                statistics.mean(pitches),
                (w - 1) / 2,
                (h - 1) / 2,
                tilts_deg=angles,
            )
            u = time.perf_counter()
            new = taper.verify_pair(*frames, pitches, tilts_deg=angles)
            stop = time.perf_counter()
            records.append(
                dict(
                    case=case,
                    tilts_deg=angles,
                    files=[r["file"] for r in pair],
                    pixel_um=pitches,
                    v5_ms=(u - t) * 1000,
                    v6_ms=(stop - u) * 1000,
                    v5=old,
                    v6=new,
                )
            )
    if not records:
        raise ValueError("No complete tilt pair")
    summary = dict(
        n_cases=len({r["case"] for r in records}),
        n_pairs=len(records),
        pairs=records,
        v5_accepted=sum(r["v5"]["accepted"] for r in records),
        v6_accepted=sum(r["v6"]["accepted"] for r in records),
        code_sha256=hashlib.sha256(Path(taper.__file__).read_bytes()).hexdigest(),
        interpretation="Each registered array is repeated at two angle pairs. "
        "V6 requires the 0.60 µm axial projection plus both end radii "
        "and three matched opposed wall pairs before reporting an angle.",
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / "taper_pairs.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--low", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="validation"
    )
    parser.add_argument(
        "--tilts", type=Path, help="Optional native tilted detector set with index.csv"
    )
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.tilts is not None:
        audit_tilt(args.tilts, args.out)
    rows = list(evaluate(args.archive, "standard", args.split))
    if args.low:
        low = list(evaluate(args.low, "reduced", args.split))
        if {(r["uid"], r["seed"]) for r in rows} != {
            (r["uid"], r["seed"]) for r in low
        }:
            raise ValueError("mismatched gain pairs")
        rows.extend(low)
    if not rows:
        raise ValueError("empty split")
    summary = summarize(rows)
    args.out.mkdir(exist_ok=True, parents=True)
    for label, records in [("frames", rows), ("summary", summary)]:
        with (args.out / f"{args.split}_{label}.csv").open("w", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=records[0].keys())
            w.writeheader()
            w.writerows(records)
    hashes = {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in (experts, array)
    }
    data = dict(
        split=args.split,
        code_sha256=hashes,
        n_specimens=len({r["seed"] for r in rows}),
        site_side_fraction=SITE_SIDE_FRACTION,
        film_error_fraction=FILM_ERROR_FRACTION,
        definition="Top proposal accepted within 10% of square side. Film side must also be within 3%.",
        interpretation=(
            "Archived, target-guided digital-twin fields. No stage navigation. "
            "Controls omit the annotated context box, not guaranteed clean. "
            "Both gains share specimens. Timings exclude image I/O."
        ),
        panels=summary,
    )
    (args.out / f"{args.split}.json").write_text(json.dumps(data, indent=2) + "\n")
    for z in summary:
        print(
            z["gain"],
            z["task"],
            z["method"],
            z["hits"],
            "/",
            z["n"],
            "off",
            z["off_target_alarms"],
            "median ms",
            round(z["median_full_ms"], 2),
        )


if __name__ == "__main__":
    main()
