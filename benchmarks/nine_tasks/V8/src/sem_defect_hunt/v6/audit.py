"""Frozen image-only comparison on two independent sets of guided SEM fields.

The algorithm receives uint8 detector data, public pitch, task string and optional
30/45-degree detector views. One final candidate is scored per field, never the
nearest of multiple proposals. No filenames, reference positions, measurements,
seeds or quality flags enter assess(). Negative strips exclude the entire
annotated context, but can still contain incidental unlabelled anomalies.

Both archives use pixel-edge coordinates. This audit subtracts 0.5 to report
truth and predictions in zero-based pixel-centre coordinates. Times cover the
local assess() call alone including any first-use overhead. The release set
has no tilt pairs, so the full denominator counts its taper tasks as misses.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..v5.experts import TASKS

# Fixed diagnostic thresholds, not derived from scores or competition verdicts.
LIMITS = {
    1: "center ≤ 0.25 diameter",
    2: "center ≤ 0.25 diameter and diameter error ≤ 5%",
    3: "center ≤ 2 µm",
    4: "center ≤ 1 µm",
    5: "center ≤ 0.5 µm",
    6: "center ≤ 0.1 side",
    7: "center ≤ 0.1 side and side error ≤ 3%",
    8: "center ≤ 0.25 µm",
    9: "calibrated 30° and 45° views and absolute error ≤ 0.02 rad",
}


@dataclass(frozen=True)
class Field:
    dataset: str
    task: int
    case: str
    file: str
    seed: str
    gray: np.ndarray
    pitch: float
    x: float
    y: float
    size: float
    value: float | None = None
    tilts: tuple | None = None
    tilt_files: str = ""
    strip: tuple | None = None


def _table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _load(root, name, sha, expected):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Input image escapes the dataset")
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != sha:
        raise ValueError(f"Digest mismatch: {name}")
    with Image.open(io.BytesIO(blob), formats=("PNG",)) as image:
        x = np.asarray(image)
    if x.shape != expected or x.dtype != np.uint16:
        raise ValueError(f"Expected native 16-bit grayscale: {name}")
    return (x >> 8).astype(np.uint8)


def _same_pitch(image, source, target):
    """Resample the slightly wider tilted scans to the normal field's pitch.

    The camera's focus adjustment changes its effective pixel size by <0.1%.
    Use only supported interior coordinates, with no extrapolated pixels.
    """
    if not 0 < target <= source <= 1.01 * target:
        raise ValueError("Incompatible detector calibration")
    if source == target:
        return image
    y, x = np.indices(image.shape, dtype=np.float32)
    cx, cy = (image.shape[1] - 1) / 2, (image.shape[0] - 1) / 2
    return cv2.remap(
        image,
        (x - cx) * (target / source) + cx,
        (y - cy) * (target / source) + cy,
        interpolation=cv2.INTER_LINEAR,
    )


def native_cases(root, forbidden_seeds):
    groups = {}
    for row in _table(root / "index.csv"):
        if row["seed"] in forbidden_seeds or int(row["case"].split("_")[1]) > 100:
            raise ValueError("Native seed conflicts with development or archive")
        group = groups.setdefault(row["case"], {})
        tilt = int(row["tilt_deg"])
        if tilt in group:
            raise ValueError("Duplicate view")
        group[tilt] = row
    if len({g[0]["seed"] for g in groups.values()}) != len(groups):
        raise ValueError("Duplicate native seed")
    for case, group in groups.items():
        row = group[0]
        task, pitch = int(row["task"]), float(row["pixel_um"])
        if set(group) != ({0, 15, 30, 45} if task == 9 else {0}):
            raise ValueError(f"Incomplete set of views: {case}")
        frames = {}
        for angle, view in group.items():
            if any(
                view[k] != row[k]
                for k in ("task", "seed", "site_x_um", "site_z_um", "value", "unit")
            ):
                raise ValueError("Views do not share a native site")
            frames[angle] = _load(root, view["file"], view["sha256"], (768, 1024))
        tilts, files = None, ""
        if task == 9:
            # Two predetermined tilts, never the best of the available pairs.
            tilts = tuple(
                _same_pitch(frames[a], float(group[a]["pixel_um"]), pitch)
                for a in (30, 45)
            )
            files = "|".join(group[a]["file"] for a in (30, 45))
        yield Field(
            "native",
            task,
            case,
            row["file"],
            row["seed"],
            frames[0],
            pitch,
            float(row["x_px"]) - 0.5,
            float(row["y_px"]) - 0.5,
            float(row["size_um"]),
            float(row["value"]) if row["value"] else None,
            tilts,
            files,
        )


def strip_bounds(left, right, width):
    """Largest side strip excluded by the annotation, capped at half-width."""
    if not 0 <= left < right <= width:
        raise ValueError("Invalid crop")
    if left >= width - right:
        return 0, min(left, width // 2)
    return max(right, width - width // 2), width


def release_cases(root, rows):
    for row in rows:
        if row["split"] != "test":
            continue
        image = _load(root, row["full_frame"], row["sha256_png"], (384, 512))
        x, y = float(row["center_x_px"]) - 0.5, float(row["center_y_px"]) - 0.5
        task = int(row["task"])
        strip = None
        # All visible pillars share the same taper, so there is no off-target site.
        if task != 9:
            lft, right = int(row["crop_left"]), int(row["crop_right"])
            strip = strip_bounds(lft, right, image.shape[1])
            if strip[1] - strip[0] < 64 or not lft <= x + 0.5 < right:
                raise ValueError("Invalid off-target strip")
        yield Field(
            "release",
            task,
            row["uid"],
            row["full_frame"],
            row["seed"],
            image,
            float(row["effective_pixel_um"]),
            x,
            y,
            float(row["scale_value_um"]),
            float(row["target_value"]) if row["target_value"] else None,
            strip=strip,
        )


def _number(v):
    return float(v) if v is not None and math.isfinite(float(v)) else None


def grade(field, version, result, elapsed, off=False):
    t = field.task
    left, right = field.strip if off else (0, field.gray.shape[1])
    accepted = bool(result["accepted"])
    x, y = _number(result.get("x")), _number(result.get("y"))
    v = _number(result.get("value"))
    if x is not None:
        x += left
    located = (
        x is not None
        and y is not None
        and left - 0.5 <= x < right - 0.5
        and -0.5 <= y < field.gray.shape[0] - 0.5
    )
    dist = (
        math.hypot(x - field.x, y - field.y) * field.pitch
        if located and not off
        else None
    )
    tol = {
        1: 0.25 * field.size,
        2: 0.25 * field.size,
        3: 2,
        4: 1,
        5: 0.5,
        6: 0.1 * field.size,
        7: 0.1 * field.size,
        8: 0.25,
    }.get(t)
    unit = {2: "um", 7: "um", 9: "rad"}.get(t, "")
    same_unit = result.get("unit") == unit
    eligible = t != 9 or field.tilts is not None
    relative = angle = None
    hit = accepted and dist is not None and tol is not None and dist <= tol + 1e-10
    if t in (2, 7):
        if v is not None and same_unit and not off:
            relative = abs(v - field.value) / field.value * 100
        hit = hit and relative is not None and relative <= (5 if t == 2 else 3) + 1e-10
    if t == 9:
        if v is not None and same_unit:
            angle = abs(v - field.value)
        hit = accepted and eligible and angle is not None and angle <= 0.02 + 1e-12
    return {
        "dataset": field.dataset,
        "version": version,
        "task": t,
        "task_name": TASKS[t - 1],
        "case": field.case,
        "file": field.file,
        "kind": "off_target" if off else "full",
        "seed": field.seed,
        "left_px": left,
        "right_px": right,
        "pixel_um": field.pitch,
        "truth_x_px": None if off else field.x,
        "truth_y_px": None if off else field.y,
        "pred_x_px": x,
        "pred_y_px": y,
        "size_um": None if off else field.size,
        "truth_value": None if off else field.value,
        "pred_value": v,
        "unit": unit,
        "location_error_um": dist,
        "relative_error_pct": relative,
        "angle_error_rad": angle,
        "tolerance_um": None if off else tol,
        "accepted": int(accepted),
        "hit": int(not accepted if off else hit),
        "reason": result.get("reason", ""),
        "infer_ms": elapsed,
        "tilt_files": field.tilt_files,
        "evaluable": int(eligible),
        "pred_unit": result.get("unit", ""),
    }


def inspect(field, assess, flip=False):
    versions = ("v6", "v5") if flip else ("v5", "v6")
    for off in [False, True] if field.strip else [False]:
        bounds = slice(*field.strip) if off else slice(None)
        for version in versions:
            # Copy before timing so an in-place method cannot influence its pair.
            gray = field.gray[:, bounds].copy()
            tilts = (
                tuple(a.copy() for a in field.tilts)
                if field.tilts is not None
                else None
            )
            start = time.perf_counter()
            result = assess(
                gray, field.pitch, TASKS[field.task - 1], version=version, tilts=tilts
            )
            ms = 1000 * (time.perf_counter() - start)
            yield grade(field, version, result, ms, off)


def summarize(rows):
    output = []
    for dataset in ("native", "release"):
        for version in ("v5", "v6"):
            for task in ("all", *range(1, 10)):
                group = [
                    r
                    for r in rows
                    if r["dataset"] == dataset
                    and r["version"] == version
                    and (task == "all" or r["task"] == task)
                ]
                full = [r for r in group if r["kind"] == "full"]
                if not full:
                    continue
                off = [r for r in group if r["kind"] == "off_target"]
                times = [r["infer_ms"] for r in full]
                hits = sum(r["hit"] for r in full)
                accepted = sum(r["accepted"] for r in full)
                output.append(
                    {
                        "dataset": dataset,
                        "version": version,
                        "task": task,
                        "n": len(full),
                        "hits": hits,
                        "accepted": accepted,
                        "wrong_accepts": accepted - hits,
                        "abstained": len(full) - accepted,
                        "evaluable_n": sum(r["evaluable"] for r in full),
                        "off_target_n": len(off),
                        "off_target_alarms": sum(r["accepted"] for r in off),
                        "total_ms": sum(times),
                        "median_ms": statistics.median(times),
                        "off_target_ms": sum(r["infer_ms"] for r in off),
                    }
                )
    return output


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(native, release, out, assess):
    start = time.perf_counter()
    archive = _table(release / "manifest.csv")
    partitions = {r.get("split", "primary") for r in _table(native / "index.csv")}
    if len(partitions) != 1 or not partitions <= {"primary", "confirmation"}:
        raise ValueError("Mixed or empty native split")
    partition = partitions.pop()
    if len({r["seed"] for r in archive}) != len(archive):
        raise ValueError("A source specimen is repeated in the release")
    rows = []
    for cases in (
        native_cases(native, {r["seed"] for r in archive}),
        release_cases(release, archive),
    ):
        for i, field in enumerate(cases):
            rows.extend(inspect(field, assess, flip=bool(i % 2)))
    summary = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "fields.csv", rows)
    _write_csv(out / "summary.csv", summary)
    meta = {
        "assessor": assess.__module__,
        "native_partition": partition,
        "index_sha256": hashlib.sha256((native / "index.csv").read_bytes()).hexdigest(),
        "archive_sha256": hashlib.sha256(
            (release / "manifest.csv").read_bytes()
        ).hexdigest(),
        "criteria": LIMITS,
        "groups": summary,
        "wall_s": time.perf_counter() - start,
        "units": "µm for locations and sizes, radians for angles. Zero-based pixel centres.",
        "timing": "Calls only. Excludes disk, image calibration, tilt regridding and acquisition.",
        "controls": "Widest full-height side strip disjoint from target context, up to half-width. "
        "Controls are target-excluded, not certified pristine. Control hit = abstention.",
        "views": "Each native taper case uses the normal image and two pitch-matched 30/45 views. "
        "The 15-degree diagnostic is checked for integrity only. Release lacks tilt pairs.",
    }
    (out / "summary.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("v6/positives"))
    parser.add_argument("--release", type=Path, default=Path("v3/hunt_ui/release"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--refined", action="store_true", help="Compare frozen V6.1 and V5"
    )
    args = parser.parse_args()
    if args.refined:
        from .refined import assess
    else:
        from .agent import assess
    if args.out is None:
        args.out = Path("v6/confirm_audit" if args.refined else "v6/audit")

    cv2.setNumThreads(1)
    for item in run(args.native, args.release, args.out, assess):
        if item["task"] == "all":
            print(item)


if __name__ == "__main__":
    main()
