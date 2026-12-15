"""Inspect unmodified regions of four unscored sandbox specimens.

Run in a V3 data directory containing results/source_fields.json, results/cuts.csv,
weights/ and checkpoints/. SEMTWIN_KEY is read by live_routes.Sandbox only.
The output directory must be new. Examples for a full run and a short pilot:

    python v3_camera.py --sandbox fixed --out live_fixed
    python v3_camera.py --sandbox fixed --out pilot --tasks 1 2 --quick-mems

Arm fixed uses V3 checks and early stopping at fixed zoom. Arm V3 also enables
learned zoom on eligible tasks. U and V2 are two-field baselines. A survey
can span two tasks, and the contact pad task requires two surveys. Use the
actual frame ledger rather than the replay estimate for acquisition totals.
The model's step times include camera callbacks. Never add them to camera time.
The optional quick survey applies only to the MEMS overview. All detail frames
retain 1024 x 768 samples and 1.15 us dwell. The test patch for taper is an
unscored navigation example. No live specimen has a reference answer.
"""

import argparse
import json
import math
from pathlib import Path
from time import perf_counter as clock

START = clock()

import numpy as np
from PIL import Image

import live_routes as live
from final_cases import KIND, SCALE, patch
from v3_policy import STOP, A, Inspector, J, U

ARMS = {"fixed": STOP, "U": U, "V2": J, "V3": A}
TIP = (-266, 88, 18300)


def fields_for(task, fields):
    if task == 9:
        return [
            {"source": "test", "u": u, "v": v, "transpose": False, "scale": 0.012}
            for v in (235, 535)
            for u in (315, 709)
        ]
    return fields[4 * (task - 1) : 4 * task]


def field_map(path):
    fields = json.loads(Path(path).read_text())
    if len(fields) != 32:
        raise ValueError("Expected 32 registered survey fields")
    for sample, tasks in live.TASKS.items():
        for task in tasks:
            if task == 9:
                continue
            for i, f in enumerate(fields_for(task, fields), 1):
                if not (
                    f["task"] == task
                    and f["field"] == i
                    and f["source"] in live.SURVEYS[sample]
                    and 0 <= f["u"] < 1024
                    and 0 <= f["v"] < 768
                    and f["scale"] == SCALE[KIND[task - 1]]
                    and isinstance(f["transpose"], bool)
                ):
                    raise ValueError("Unexpected survey map")
    return fields


def stage_position(field, ro, x=47.5, y=47.5):
    """Convert a point in a 96 px oriented field to stage micrometers.

    The server may return a 1024-column PNG even for 512 raster samples.
    Locations use fractions of the calibrated horizontal field width.
    """
    center = live.center(field, {**ro, "pixel": ro["hfw"] / 1024})
    dx, dy = (x - 47.5) * field["scale"], (y - 47.5) * field["scale"]
    if field["transpose"]:
        dx, dy = dy, dx
    return float(center[0] - dx), float(center[1] - dy)


def tile(image, ro, scale, u=512, v=384, transpose=False):
    h, w = image.shape
    pixel = ro["hfw"] * 1e6 / w
    arr = patch(image, u * w / 1024, v * h / 768, scale / pixel)
    return arr.T.copy() if transpose else arr


def check_position(ro, target, expected_tilt, wait_s):
    stage = ro["stage"]
    actual = [ro["mag"], stage["x"], stage["y"], ro["dwell"]]
    planned = [target[k] for k in ("mag", "stageX", "stageY", "dwell")]
    if not np.allclose(actual, planned, rtol=1e-5, atol=1e-10):
        raise ValueError("Unexpected stage, magnification or dwell")
    if ro["hfw"] <= 0 or not 0 < ro["frameTime"] <= wait_s:
        raise ValueError("Invalid field width or a wait shorter than a frame")
    if not math.isclose(
        stage.get("tilt", 0), math.radians(expected_tilt), abs_tol=1e-5
    ):
        raise ValueError("Unexpected tilt")


class Camera:
    """One shared survey cache per specimen, with an auditable sequence of callbacks."""

    def __init__(self, client, folder, sample, quick, fields):
        self.client = client
        self.folder = folder
        self.sample = sample
        self.quick = quick
        self.fields = fields
        self.images = {}

    def frame(self, tag, stage, role, *, tilt=None, tip=False, quick=False, **extra):
        x, y, mag = stage
        start = clock()
        client = self.client
        client.frame = tag
        if quick and (tag != "mems" or self.sample != "mems" or role != "survey"):
            raise ValueError("Quick mode is only available on the MEMS overview")
        target = live.quick_controls() if quick else live.controls(x, y, mag, tip)
        wait = 0.65 if quick else 1.95
        row = {
            "id": tag,
            "role": role,
            "task": self.task,
            "sample": self.sample,
            "target": target,
            "tilt_deg": tilt,
            "wait_sim_s": wait,
            **extra,
        }
        client.log(op="planned", **row)
        if tilt is not None and client._send("tilt", tilt).get("errors"):
            raise RuntimeError("Tilt rejected")
        change = (
            client._send("quick_scan")
            if quick
            else client._send("scan", x, y, mag, tip)
        )
        if change.get("errors"):
            raise RuntimeError("Scan control rejected")
        response = client._send("quick_wait" if quick else "wait")
        raw = response.get("readouts", response)
        if not all(
            key in raw for key in ("stage", "hfw", "pixel", "mag", "dwell", "frameTime")
        ):
            raw = client._send("readouts")
        ro = live.readout(raw)
        angle = tilt or (30 if self.task == 9 and role == "detail" else 0)
        check_position(ro, target, angle, wait)
        image = client._send("image")
        row.update(
            read=ro, wall_without_save_s=clock() - start, shape=list(image.shape)
        )
        dest = self.folder / "captures" / tag
        with dest.with_suffix(".png").open("xb") as stream:
            Image.fromarray(image).save(stream, format="PNG")
        live.write_json(dest.with_suffix(".json"), row)
        row["wall_s"] = clock() - start
        self.case["frames"].append(row)
        client.log(op="frame", **row)
        low, high = np.percentile(image, [1.0, 99.7])
        if high <= low:
            raise ValueError("Flat image")
        return np.clip(34 + (image.astype("f") - low) * 133 / (high - low), 0, 239), ro

    def preview(self):
        panels = []
        for i, f in enumerate(self.locations, 1):
            key = f["source"]
            if key not in self.images:
                xyz = TIP if key == "test" else live.SURVEYS[self.sample][key]
                self.images[key] = self.frame(
                    key,
                    xyz,
                    "survey",
                    tip=key == "test",
                    quick=self.quick and key == "mems",
                )
            image, ro = self.images[key]
            arr = tile(image, ro, f["scale"], f["u"], f["v"], f["transpose"])
            panels.append(arr.reshape(48, 2, 48, 2).mean((1, 3)))
            self.case["fields"].append(
                {"field": i, "center_um": stage_position(f, ro), **f}
            )
        self.low = np.uint8(np.clip(panels, 0, 255))
        np.save(self.folder / "inputs" / f"T{self.task}_preview.npy", self.low)
        return self.low

    def detail(self, field, pose, second_angle):
        if not 0 <= field < 4 or (second_angle and self.task != 9):
            raise ValueError("Unexpected field or tilt request")
        f = self.locations[field]
        ro = self.images[f["source"]][1]
        x, y, zoom = pose
        xy = stage_position(f, ro, x, y)
        scale = f["scale"] / zoom
        mag = round(127000 * 0.75 / (scale * 96))
        n = len(self.case["detail_ids"]) + 1
        tag = f"T{self.task}_D{n}"
        tip = self.task == 9
        tilt = 45 if second_angle else 30 if tip and n == 1 else None
        im, ro = self.frame(
            tag,
            (*xy, mag),
            "second_angle" if second_angle else "detail",
            tilt=tilt,
            tip=tip,
            field=field + 1,
            source=f["source"],
            local_pose=pose,
            center_um=xy,
            scale_um=scale,
        )
        detail = np.uint8(
            np.clip(tile(im, ro, scale, transpose=f["transpose"]), 0, 255)
        )
        self.case["detail_ids"].append(tag)
        np.save(self.folder / "inputs" / f"{tag}.npy", detail)
        return detail

    def inspect(self, model, case):
        self.case = case
        self.task = case["task"]
        self.locations = fields_for(self.task, self.fields)
        begin = clock()
        try:
            row, times = model.inspect(self.task, self.preview, self.detail)
            # A predicted replay count assumes exactly one survey for every task.
            row["replay_scan_estimate"] = row.pop("scans")
            f = self.locations[row["tile"] - 1]
            ro = self.images[f["source"]][1]
            location = (
                None if self.task == 9 else stage_position(f, ro, row["x"], row["y"])
            )
            decision = {
                k: None if isinstance(v, float) and not math.isfinite(v) else v
                for k, v in row.items()
            }
            if location and not all(map(math.isfinite, location)):
                location = None
            case.update(decision=decision, candidate_um=location, steps_ms=times)
        finally:
            case.update(
                wall_s=clock() - begin,
                acquisition_s=sum(r["wall_s"] for r in case["frames"]),
                acquired=len(case["frames"]),
            )
        self.client.log(op="result", task=self.task, decision=decision, steps_ms=times)
        print(
            model.method,
            self.task,
            row["order"],
            row["tile"],
            round(case["wall_s"], 3),
            flush=True,
        )


def run(client, folder, model, fields, tasks, quick, report):
    for sample, numbers in live.TASKS.items():
        requested = [task for task in numbers if task in tasks]
        if not requested:
            continue
        session = {"sample": sample, "opened": False, "closed": False}
        report["sessions"].append(session)
        before = clock()
        try:
            with client.session(sample):
                session.update(opened=True, open_s=clock() - before)
                failure = None
                try:
                    camera = Camera(client, folder, sample, quick, fields)
                    for task in requested:
                        case = {
                            "task": task,
                            "fields": [],
                            "frames": [],
                            "detail_ids": [],
                        }
                        report["cases"].append(case)
                        camera.inspect(model, case)
                except Exception as exc:  # noqa: BLE001 - re-raised after session closes
                    # Preserve a successful close even when a capture failed.
                    failure = exc
                finally:
                    closing = clock()
            session["closed"] = True
            if failure is not None:
                raise failure
        finally:
            if session["opened"]:
                session["close_elapsed_s"] = clock() - closing
            else:
                session["open_s"] = clock() - before


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sandbox", action="store_true", required=True)
    parser.add_argument("arm", choices=list(ARMS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--tasks", nargs="+", type=int, choices=range(1, 10), default=list(range(1, 10))
    )
    parser.add_argument("--quick-mems", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Repeated task numbers")
    folder = args.out
    fields = field_map("results/source_fields.json")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "captures").mkdir()
    (folder / "inputs").mkdir()
    report = {
        "method": ARMS[args.arm],
        "seed": live.SEED,
        "tasks": args.tasks,
        "quick_mems": args.quick_mems,
        "sessions": [],
        "cases": [],
        "complete": False,
        "startup_s": clock() - START,
    }
    client = None
    try:
        before = clock()
        model = Inspector(ARMS[args.arm])
        report["load_s"] = clock() - before
        client = live.Sandbox(folder / "trace.jsonl")
        run(client, folder, model, fields, args.tasks, args.quick_mems, report)
        report["complete"] = True
    except Exception as exc:
        report["error_type"] = type(exc).__name__
        raise
    finally:
        if client is not None:
            client.finish()
            report.update(requests=client.requests, connections=client._conn.count)
        report.update(
            total_s=clock() - START,
            acquired=sum(len(c["frames"]) for c in report["cases"]),
        )
        live.write_json(folder / "report.json", report)


if __name__ == "__main__":
    main()
