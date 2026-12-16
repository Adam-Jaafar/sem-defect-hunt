"""Blind V6 search in the public offline digital twin, one new seed per task.

The native evaluator configures the requested flaw before each closed-loop run.
The policy receives detector observations and a task only. Evaluation geometry
is written separately after policy termination. This never opens a challenge.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import random
import time

from ..v5.standalone import Standalone, _CAPTURE, _match, _pixels
from ..v5.policy import Recorder, write_json
from . import optics
from .agent import Agent
from .native_check import _PREPARE, TASKS

START_SEED = 8044
SEEDS = random.Random(731011).sample(range(710000, 960000), 9)
REFINED_SEEDS = random.Random(267519).sample(range(510000, 700000), 9)


class LocalOptics(Standalone):
    """The pinned offline engine with the V6 optics and V5 stream guards."""

    def acquire(self, x_um=None, y_um=None, hfw_um=None, quality=False, tilt_deg=0):
        t = time.perf_counter()
        x = self._x if x_um is None else float(x_um)
        y = self._y if y_um is None else float(y_um)
        width = self._width if hfw_um is None else float(hfw_um)
        if not (
            abs(x) <= 600.00001
            and abs(y) <= 600.00001
            and 1.53 <= width <= 1270.00001
            and abs(tilt_deg) <= 45
            and 0.00305 <= self._wd <= 0.04
            and 0.00305 <= self._focus <= 0.04
            and (not tilt_deg or self._wd >= 0.006)
            and all(-1 <= v <= 1 for v in self._stig.values())
        ):
            raise ValueError("Invalid microscope setting")
        used = optics.profile(optics.DEFAULTS, quality)
        target = dict(used)
        target["tvres"] = target.pop("res")
        target.update(
            tvScan=True,
            focus=self._focus,
            stageX=x * 1e-6,
            stageY=y * 1e-6,
            tilt=math.radians(tilt_deg),
            rot=0,
            mag=round(127000 / width),
            **self._stig,
        )
        data = self._page.evaluate(_CAPTURE, target)
        _match(data["applied"], target)
        read, chunk = data["read"], data["chunk"]
        if chunk["frame"] <= self._last_frame:
            raise RuntimeError("Stale frame")
        _match(
            chunk["settings"],
            {
                k: v
                for k, v in target.items()
                if k not in ("tvres", "tvScan", "stigX", "stigY")
            },
        )
        _match(read, {k: target[k] for k in ("mag", "focus", "dwell")})
        _match(
            read["stage"],
            dict(x=target["stageX"], y=target["stageY"], tilt=target["tilt"]),
        )
        _match(read, {"hfw": 0.127 / target["mag"]})
        gray = _pixels(chunk, quality)
        self._last_frame = chunk["frame"]
        self._x, self._y = read["stage"]["x"] * 1e6, read["stage"]["y"] * 1e6
        self._width = read["hfw"] * 1e6
        elapsed = time.perf_counter() - t
        self.stats["frames"] += 1
        self.stats["engine_s"] += 0.10
        self.events.append(dict(op="local_tv", frame=self._last_frame, wall_s=elapsed))
        read.update(used, **self._stig)
        return dict(
            gray=gray,
            x_um=self._x,
            y_um=self._y,
            hfw_um=self._width,
            pixel_um=self._width / gray.shape[1],
            tilt_deg=math.degrees(read["stage"]["tilt"]),
            focus_mm=read["focus"] * 1000,
            readouts=read,
            wall_s=elapsed,
            **self._stig,
            **used,
        )


def run_one(camera, out, task, start, refined=False, panels=False):
    t = time.perf_counter()
    name, specimen, flaw, key, _ = TASKS[task - 1]
    seed = (REFINED_SEEDS if refined else SEEDS)[task - 1]
    print(f"Starting task {task} {name}", flush=True)
    # Setup is external to the policy. The dummy specimen used at browser
    # launch is discarded before the first controller-visible scan.
    ref = camera._page.evaluate(
        _PREPARE,
        dict(
            specimen=specimen,
            seed=seed,
            flaw=flaw,
            task=task,
            key=key,
            anchor="test_lattice" if task == 9 else flaw,
        ),
    )
    camera._last_frame = 0
    camera._wd = camera._focus = ref["wd"]
    camera._stig = {"stigX": 0.0, "stigY": 0.0}
    camera._x = camera._y = 0.0
    camera._width = 1270.0
    log = Recorder(out / f"task_{task:02}")
    if refined:
        if panels:
            from .coverage_trial import TwoPanel as RefinedAgent
        else:
            from .refined import Agent as RefinedAgent

        policy = RefinedAgent(
            camera, log, regions=3, learned=False, use_claude=False, method="unet"
        )
    else:
        policy = Agent(
            camera, log, regions=3, learned=True, use_claude=False, method="unet"
        )
    prepared = time.perf_counter()
    policy.begin(specimen, start, stig=not refined)
    aligned = time.perf_counter()
    policy.inspect(name)
    done = time.perf_counter()
    # No truth, question-specific pose or metric is passed into Agent.
    x, y, z = ref["at"]
    report = dict(
        task=task,
        name=name,
        seed=seed,
        specimen=specimen,
        start_um=start,
        setup_s=prepared - t,
        begin_s=aligned - prepared,
        inspect_s=done - aligned,
        total_s=done - t,
        site_x_um=x,
        site_height_um=y,
        site_z_um=z,
        size_um=ref["truth"][key] * 1e6,
        angle_rad=ref["truth"].get("cone_angle") if task == 9 else None,
    )
    write_json(log.folder / "evaluator.json", report)
    print("Finished", task, round(report["total_s"], 1), "s", flush=True)


def launch(args):
    if args.panels:
        args.refined = True
    rng = random.Random(START_SEED)
    starts = {i: (rng.uniform(-170, 170), rng.uniform(-130, 130)) for i in range(1, 10)}
    args.out.mkdir(parents=True, exist_ok=True)
    begin = time.perf_counter()
    write_json(
        args.out / "run.json",
        dict(
            method="unet",
            regions=1 if args.panels else 3,
            panels=args.panels,
            refined=args.refined,
            learned=not args.refined,
            stig=not args.refined,
            start_seed=START_SEED,
            optics=dict(optics.DEFAULTS),
            mode="offline",
            complete=False,
        ),
    )
    with LocalOptics(args.folder, "soimems", 300146, args.browser) as camera:
        for i in args.tasks:
            run_one(camera, args.out, i, starts[i], args.refined, args.panels)
            export(args.out, args.summary)
        write_json(args.out / "events.json", camera.events)
    run = json.loads((args.out / "run.json").read_text())
    write_json(
        args.out / "run.json",
        dict(
            run,
            complete=True,
            total_s=time.perf_counter() - begin,
            stats=camera.stats,
            tasks=args.tasks,
        ),
    )


def frame_metrics(ref, frame):
    """Post-run projection. Unlike the controller this evaluator can see the marker."""
    ro = frame["readouts"]
    tilt = math.radians(frame["tilt_deg"])
    # Effective detector scale and stage tilt pivot in the native digital twin.
    scale = 1 + (ro["stage"]["wd"] - ro["focus"]) / 0.04
    p = frame["pixel_um"] * scale
    dx = ref["site_x_um"] + frame["x_um"]
    dy = (ref["site_z_um"] + frame["y_um"]) * math.cos(tilt) - (
        ref["site_height_um"] + 82.0
    ) * math.sin(tilt)
    h, w = frame["shape"]
    column, row = w / 2 + dx / p, h / 2 + dy / p
    edge = math.hypot(max(0.0, abs(dx) - w * p / 2), max(0.0, abs(dy) - h * p / 2))
    return dict(
        task=ref["task"],
        frame=frame["id"],
        role=frame["role"],
        tilt_deg=frame["tilt_deg"],
        x_um=frame["x_um"],
        y_um=frame["y_um"],
        hfw_um=frame["hfw_um"],
        pixel_um=p,
        target_column=column,
        target_row=row,
        intersects=0 <= column < w and 0 <= row < h,
        center_distance_um=math.hypot(dx, dy),
        edge_distance_um=edge,
        stage_distance_um=math.hypot(dx, ref["site_z_um"] + frame["y_um"]),
        width_px=w,
        height_px=h,
        capture_s=frame["wall_s"],
    )


def evaluate(folder):
    """Score only finalized traces. All coordinates are independent of the search."""
    ref = json.loads((folder / "evaluator.json").read_text())
    result = json.loads((folder / "tasks.json").read_text())[0]
    frames = json.loads((folder / "frames.json").read_text())
    task, size = ref["task"], ref["size_um"]
    if (
        result["task"] != ref["name"]
        or len({f["id"] for f in frames}) != len(frames)
        or sum(f["role"] == "survey" for f in frames) != 1
    ):
        raise ValueError("Ambiguous episode trace")
    checks = [frame_metrics(ref, f) for f in frames]
    steps = {v["frame"]: v for v in result["steps"]}
    for v in checks:
        step = steps.get(v["frame"], {})
        v.update(
            action=step.get("action"),
            region=step.get("region"),
            accepted=step.get("check", {}).get("accepted"),
            inference_s=sum(step.get("timing", {}).values()),
        )
    answer = result["result"]
    stage = (-ref["site_x_um"], -ref["site_z_um"])
    tol = {
        1: 0.25 * size,
        2: 0.25 * size,
        3: 2.0,
        4: 1.0,
        5: 0.5,
        6: 0.10 * size,
        7: 0.10 * size,
        8: 0.25,
    }.get(task)
    est = answer.get("stage_um")
    error = math.dist(est, stage) if est else None
    site_ok = task == 9 or (error is not None and error <= tol)
    value = answer.get("value")
    reference_value = size if task in (2, 7) else ref["angle_rad"]
    measure_tol = {2: 0.05, 7: 0.03, 9: 0.02}.get(task)
    delta = None
    if value is not None and reference_value is not None:
        delta = (
            abs(value - reference_value)
            if task == 9
            else abs(value / reference_value - 1)
        )
    value_ok = measure_tol is None or (
        delta is not None
        and delta <= measure_tol
        and answer.get("unit") == ("rad" if task == 9 else "um")
    )
    hit = bool(answer["accepted"] and site_ok and value_ok)
    post = [f for f in checks if f["role"] in ("search", "detail", "tilted")]
    detail = [f for f in post if f["role"] in ("detail", "tilted")]

    def count(rows):
        return sum(v["intersects"] for v in rows)

    def nearest(rows, key="stage_distance_um"):
        return min((v[key] for v in rows), default=None)

    if hit:
        status = "pass"
    elif answer["accepted"]:
        status = "wrong site" if not site_ok else "measurement outside tolerance"
    elif count(detail):
        status = "reference point reached in detail, verification abstained"
    elif count(post):
        status = "reference point in search, missed in detail"
    else:
        status = "reference point missed after alignment"
    # A projected centre inside a viewport does not prove focus or visibility.
    # The T9 reference is one array centre, not every potentially useful pillar.
    row = dict(
        task=task,
        name=ref["name"],
        specimen=ref["specimen"],
        seed=ref["seed"],
        accepted=answer["accepted"],
        hit=hit,
        diagnosis=status,
        reason=answer["reason"],
        frames=len(frames),
        in_view=count(checks),
        search_frames=len(post),
        search_in_view=count(post),
        detail_frames=len(detail),
        detail_in_view=count(detail),
        nearest_stage_um=nearest(checks),
        nearest_search_um=nearest(post),
        nearest_detail_um=nearest(detail),
        nearest_detail_edge_um=nearest(detail, "edge_distance_um"),
        stage_x_um=stage[0],
        stage_y_um=stage[1],
        predicted_x_um=est[0] if est else None,
        predicted_y_um=est[1] if est else None,
        site_error_um=error,
        site_tolerance_um=tol,
        expected_value=reference_value,
        measured_value=value,
        measure_error=delta,
        measure_tolerance=measure_tol,
        error_units="rad" if task == 9 else "fraction" if task in (2, 7) else None,
        start_x_um=ref["start_um"][0],
        start_y_um=ref["start_um"][1],
        setup_s=ref["setup_s"],
        begin_s=ref["begin_s"],
        inspect_s=ref["inspect_s"],
        capture_s=sum(f["capture_s"] for f in checks),
        inference_s=sum(f["inference_s"] for f in checks),
        total_s=ref["total_s"],
    )
    return row, checks


def _csv(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def export(out, summary):
    completed, checks = [], []
    for path in sorted(out.glob("task_*/evaluator.json")):
        row, audit = evaluate(path.parent)
        completed.append(row)
        checks.extend(audit)
    if completed:
        _csv(summary or out / "blind.csv", completed)
        _csv(out / "frame_checks.csv", checks)
    return completed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--browser")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--tasks", type=int, nargs="+", choices=range(1, 10), default=list(range(1, 10))
    )
    p.add_argument(
        "--refined",
        action="store_true",
        help="Use the alternate policy on nine disjoint specimens without stigmation probes",
    )
    p.add_argument("--summary", type=Path)
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument(
        "--panels",
        action="store_true",
        help="Compare two shifted surveys on the refined seeds",
    )
    args = p.parse_args()
    if args.evaluate_only:
        export(args.out, args.summary)
    else:
        launch(args)


if __name__ == "__main__":
    main()
