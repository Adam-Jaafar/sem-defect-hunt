"""Inspect unmodified regions of four unscored sandbox specimens.

Run in a V3 data directory containing results/source_fields.json, results/cuts.csv,
weights/ and checkpoints/. SEMTWIN_KEY is read by live_routes.Sandbox only.
The output directory must be new. Examples for a full run and a short pilot:

    python v3_camera.py --sandbox fixed --out live_fixed
    python v3_camera.py --sandbox fixed --out pilot --tasks 1 2 --quick-mems
    python v3_camera.py --sandbox fixed --out shared --tasks 1 2 --efficient

Arm fixed uses V3 checks and early stopping at fixed zoom. Arm V3 also enables
learned zoom on eligible tasks. U and V2 are two-field baselines. A survey
can span two tasks, and the contact pad task requires two surveys. Use the
actual frame ledger rather than the replay estimate for acquisition totals.
The model's step times include camera callbacks. Never add them to camera time.
The optional quick survey applies only to the MEMS overview. All newly acquired
detail frames retain 1024 x 768 samples and 1.15 us dwell. The experimental
--efficient option can supply detail inputs from earlier captures in the same
session, including sufficiently sampled survey crops. The test patch for taper is an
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
from scipy import ndimage as ndi

import live_routes as live
from final_cases import KIND, SCALE, patch
from particle_policy import proposals
from scenes import X, Y
from v3_policy import CENTER, STOP, A, Inspector, J, U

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


def survey_tile(image, ro, field, filtered):
    """Match final_cases.patch while sharing its full-frame filter per survey scale."""
    h, w = image.shape
    ratio = field["scale"] / (ro["hfw"] * 1e6 / w)
    key = field["source"], field["scale"]
    if key not in filtered:
        blur = (ratio**2 - 1) ** 0.5 * 0.38 if ratio > 1 else 0.0
        filtered[key] = ndi.gaussian_filter(image, blur) if blur else image
    u, v = field["u"] * w / 1024, field["v"] * h / 768
    arr = ndi.map_coordinates(
        filtered[key],
        [v + (Y - 47.5) * ratio, u + (X - 47.5) * ratio],
        order=1,
        mode="nearest",
    )
    return arr.T.copy() if field["transpose"] else arr


def survey_detail(image, ro, field, pose, crop=None):
    """Return an untilted, fully sampled centered crop, or request a new scan."""
    if tuple(pose) != CENTER or ro["stage"].get("tilt", 0) != 0:
        return None
    h, w = image.shape
    pixel = ro["hfw"] * 1e6 / w
    # A server-upscaled PNG does not create extra raster samples.
    scale = field["scale"]
    if scale / max(pixel, ro["pixel"] * 1e6) < 1.4:
        return None
    u, v = field["u"], field["v"]
    x, y = u * w / 1024, v * h / 768
    half = 48 * scale / pixel
    if min(x, w - x, y, h - y) < half:
        return None
    if crop is None:
        crop = tile(image, ro, scale, u, v, field["transpose"])
    return np.uint8(np.clip(crop, 0, 255))


def particle_fields(image, ro, fields):
    """Choose four disjoint detail footprints on the current 100× survey."""
    if ro["mag"] != 100:
        raise ValueError("Particle proposals require a 100x MEMS survey")
    # The server delivers 1024 columns even at the lower sampling resolution.
    # proposals() uses the original 16-bit gray levels, before V3 normalization.
    raw = image.astype("f") * 257 if image.dtype == np.uint8 else image
    candidates = proposals(raw)
    if not candidates:
        low, high = np.percentile(raw, [1, 99.7])
        if high > low:
            candidates = proposals(np.clip((raw - low) / (high - low), 0, 1) * 65535)

    scale = float(SCALE[0])
    pixel = ro["hfw"] * 1e6 / 1024
    mag = round(127000 * 0.75 / (scale * 96))
    width = 127000 / mag / pixel
    height = width * 0.75
    kept = []
    for c in candidates + fields_for(1, fields) + fields_for(2, fields):
        u, v = c["u"], c["v"]
        if not (
            width / 2 <= u <= 1024 - width / 2 and height / 2 <= v <= 768 - height / 2
        ):
            continue
        if any(abs(u - p["u"]) < width and abs(v - p["v"]) < height for p in kept):
            continue
        item = {
            "source": "mems",
            "u": u,
            "v": v,
            "transpose": c.get("transpose", False),
            "scale": scale,
            "origin": "rim" if "geom" in c else "registered",
        }
        if "geom" in c:
            item["rim"] = {key: c[key] for key in ("r", "geom", "arc")}
        if any(abs(a) > 600 for a in stage_position(item, ro)):
            continue
        kept.append(item)
        if len(kept) == 4:
            return kept
    raise ValueError("Insufficient disjoint MEMS fields")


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

    def __init__(self, client, folder, sample, quick, fields, efficient=False):
        self.client = client
        self.folder = folder
        self.sample = sample
        self.quick = quick
        self.fields = fields
        self.images = {}
        self.filtered_surveys = {}
        self.efficient = efficient
        self.dynamic_particles = efficient and sample == "mems"
        # This Camera lives for one open, unmodified specimen session only.
        self.particle_details = {}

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
        if self.dynamic_particles and role == "survey":
            self.particle_fields = particle_fields(image, ro, self.fields)
        return np.clip(34 + (image.astype("f") - low) * 133 / (high - low), 0, 239), ro

    def survey(self, key):
        if key not in self.images:
            xyz = TIP if key == "test" else live.SURVEYS[self.sample][key]
            self.images[key] = self.frame(
                key,
                xyz,
                "survey",
                tip=key == "test",
                quick=self.quick and key == "mems",
            )
        return self.images[key]

    def preview(self):
        if self.dynamic_particles:
            self.survey("mems")
            self.locations = [
                dict(f, task=self.task, field=i)
                for i, f in enumerate(self.particle_fields, 1)
            ]
        panels = []
        self.preview_crops = []
        for i, f in enumerate(self.locations, 1):
            image, ro = self.survey(f["source"])
            if self.efficient:
                arr = survey_tile(image, ro, f, self.filtered_surveys)
                self.preview_crops.append(arr)
            else:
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
        image, ro = self.images[f["source"]]
        x, y, zoom = pose
        xy = stage_position(f, ro, x, y)
        scale = f["scale"] / zoom
        mag = round(127000 * 0.75 / (scale * 96))
        n = len(self.case["detail_ids"]) + 1
        tag = f"T{self.task}_D{n}"
        tip = self.task == 9
        tilt = 45 if second_angle else 30 if tip and n == 1 else None
        if self.dynamic_particles:
            key = (field, tuple(pose), xy, mag, scale, f["transpose"], tilt)
            if self.task == 2 and key in self.particle_details:
                original, detail = self.particle_details[key]
                self.case["detail_ids"].append(original)
                self.case["reused_detail_ids"].append(original)
                self.client.log(
                    op="reuse",
                    task=self.task,
                    id=original,
                    field=field + 1,
                    local_pose=pose,
                )
                return detail.copy()
        if self.efficient and 3 <= self.task <= 8 and not second_angle:
            detail = survey_detail(image, ro, f, pose, self.preview_crops[field])
            if detail is not None:
                tag += "_from_" + f["source"]
                np.save(self.folder / "inputs" / f"{tag}.npy", detail)
                self.case["detail_ids"].append(tag)
                self.case["survey_detail_ids"].append(tag)
                self.client.log(
                    op="survey_detail",
                    task=self.task,
                    id=tag,
                    source=f["source"],
                    field=field + 1,
                    local_pose=pose,
                )
                return detail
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
        if self.dynamic_particles and self.task == 1:
            self.particle_details[key] = tag, detail.copy()
        return detail

    def inspect(self, model, case):
        self.case = case
        self.task = case["task"]
        self.locations = fields_for(self.task, self.fields)
        if self.efficient:
            case["reused_detail_ids"] = []
            case["survey_detail_ids"] = []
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


def run(client, folder, model, fields, tasks, quick, report, efficient=False):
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
                    camera = Camera(client, folder, sample, quick, fields, efficient)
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
    parser.add_argument(
        "--efficient",
        action="store_true",
        help="fixed only: propose MEMS fields, reuse T1 views for T2 and crop eligible T3–8 surveys",
    )
    args = parser.parse_args(argv)
    if args.efficient and args.arm != "fixed":
        parser.error("--efficient requires the fixed arm")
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
        "efficient": args.efficient,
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
        run(
            client,
            folder,
            model,
            fields,
            args.tasks,
            args.quick_mems,
            report,
            args.efficient,
        )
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
