"""Reconcile recorded V7 action, episode and end-to-end live timings.

Run python -m sem_defect_hunt.v7.export_times --root /tmp/v7data --out v7.
Only completed episodes and sandbox sessions are exported.

frame_times.csv has one row per action. acquisition_counted is true only at
the first reference to a scan, irrespective of controller_reused. The agent
marks both surveys reused because acquisition precedes inspection. Each later
reference adds no capture_s but retains analysis time. step_total_s comprises
capture_s plus processing_s. Processing is the sum of plan, verify, edge
measurement and other processing. Simulated scan periods are never added.

episode_times.csv covers runs, recheck, fixed and paired. Keep R00 and rechecks separate
from the independent holdouts. For preacquired episodes the measured total
includes the two earlier surveys and both setup intervals. Other overhead
includes survey loading and orchestration outside the narrower timers.

live_times.csv allocates startup and session opening to the first task,
switches and surveys to the first task per specimen, and residual group costs
to the final task on that specimen. The last task receives shutdown and
remaining run overhead. These are allocations in execution order. Summing
total_s by run exactly reproduces its run.json. Only HTTP open, initial state
and final close lie outside the timed groups. Never add network time to camera
time. All summary columns ending in _s except total_s are additive.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

TASKS = (
    "loose_particle",
    "particle_diameter",
    "cracked_pad",
    "open_track",
    "short_circuit",
    "missing_pillars",
    "unetched_film",
    "electrode_gap",
    "pillar_taper",
)
ID = ("run", "episode", "rep", "task", "name", "specimen", "seed")
COMPUTE = ("plan_s", "verify_s", "edge_measure_s", "stigmation_s", "other_processing_s")
COSTS = (
    "survey_s",
    "supplement_s",
    "survey_overhead_s",
    "detail_s",
    "tilted_s",
    *COMPUTE,
    "inspect_overhead_s",
)
RESULT = (
    "steps",
    "unique_scans_charged",
    "references_without_acquisition",
    "goal",
    "accepted",
    "value",
    "unit",
    "reason",
    "frame_sequence",
)
EPISODE = (
    *ID,
    "preacquired_surveys",
    "setup_s",
    *COSTS,
    "other_overhead_s",
    "total_s",
    *RESULT,
)
LIVE = (
    *ID,
    "execution_order",
    "client_setup_s",
    "open_http_s",
    "initial_state_http_s",
    "switch_s",
    *COSTS,
    "group_overhead_s",
    "close_http_s",
    "run_overhead_s",
    "total_s",
    *RESULT,
)
FRAME = (
    *ID,
    "step",
    "frame",
    "role",
    "action",
    "region",
    "controller_reused",
    "acquisition_counted",
    "preacquired_survey",
    "capture_s",
    *COMPUTE,
    "processing_s",
    "step_total_s",
    "check_accepted",
    "check_reason",
    "edge_rejection",
    "rejected_next_scan",
    "width_px",
    "height_px",
    "stage_x_um",
    "stage_y_um",
    "hfw_um",
    "tilt_deg",
    "focus_mm",
    "voltage_kv",
    "dwell_us",
    "simulated_scan_period_s",
)


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text(encoding="utf-8"))


def duration(v):
    x = float(v)
    if not math.isfinite(x) or x < 0:
        raise ValueError("Invalid recorded duration")
    return x


def remaining(total, *parts):
    value = duration(total) - math.fsum(map(duration, parts))
    if value < -1e-7:
        raise ValueError(f"Overlapping timing intervals by {-value:.9f} s")
    return max(value, 0.0)


def finish(row, header):
    row["total_s"] = math.fsum(
        duration(row[k]) for k in header if k.endswith("_s") and k != "total_s"
    )
    return row


def reconcile(actual, expected, folder):
    if not math.isclose(actual, expected, abs_tol=1e-6, rel_tol=1e-10):
        raise ValueError(f"Time mismatch for {folder}: {actual} vs {expected}")


def index(folder):
    frames = read(folder, "frames")
    by_id = {f["id"]: f for f in frames}
    if len(frames) != len(by_id):
        raise ValueError(f"Duplicate frames in {folder}")
    return by_id


def identifier(run, rep, t, seed):
    n = TASKS.index(t["task"]) + 1
    return dict(
        run=run,
        episode="/".join(filter(None, (run, rep, f"T{n:02}"))),
        rep=rep,
        task=n,
        name=t["task"],
        specimen=t["specimen"],
        seed=seed,
    )


def actions(key, t, by_id, seen, cached=False):
    rows = []
    for i, s in enumerate(t["steps"], 1):
        f = by_id[s["frame"]]
        if f["sample"] != key["specimen"] or f["role"] not in (
            "survey",
            "supplement",
            "detail",
            "tilted",
        ):
            raise ValueError(f"Unexpected frame in {key['episode']}")
        first = f["id"] not in seen
        seen.add(f["id"])
        times = {k: duration(v) for k, v in s.get("timing", {}).items()}
        proc = math.fsum(times.values())
        capture = duration(f["wall_s"]) if first else 0.0
        ro = f["readouts"]
        check = s.get("check") or {}
        rows.append(
            dict(
                **key,
                step=i,
                frame=f["id"],
                role=f["role"],
                action=s.get("action", ""),
                region=s.get("region"),
                controller_reused=s.get("reused"),
                acquisition_counted=first,
                preacquired_survey=cached and f["role"] in ("survey", "supplement"),
                capture_s=capture,
                plan_s=times.pop("plan", 0.0),
                verify_s=times.pop("verify", 0.0),
                edge_measure_s=times.pop("edge_measure", 0.0),
                stigmation_s=times.pop("stigmation", 0.0),
                other_processing_s=math.fsum(times.values()),
                processing_s=proc,
                step_total_s=capture + proc,
                check_accepted=check.get("accepted"),
                check_reason=check.get("reason"),
                edge_rejection=s.get("edge_rejection"),
                rejected_next_scan=(s.get("discarded_next") or {}).get("reason"),
                width_px=f["shape"][1],
                height_px=f["shape"][0],
                stage_x_um=f["x_um"],
                stage_y_um=f["y_um"],
                hfw_um=f["hfw_um"],
                tilt_deg=f["tilt_deg"],
                focus_mm=f["focus_mm"],
                voltage_kv=f["hv"] / 1000 if f.get("hv") is not None else None,
                dwell_us=ro["dwell"] * 1e6 if ro.get("dwell") is not None else None,
                simulated_scan_period_s=ro.get("frameTime"),
            )
        )
    return rows


def summary(key, t, steps, before, inspect):
    row = dict(key)
    for role in ("survey", "supplement", "detail", "tilted"):
        row[role + "_s"] = math.fsum(a["capture_s"] for a in steps if a["role"] == role)
    for k in COMPUTE:
        row[k] = math.fsum(a[k] for a in steps)
    row["survey_overhead_s"] = remaining(before, row["survey_s"], row["supplement_s"])
    row["inspect_overhead_s"] = remaining(
        inspect, row["detail_s"], row["tilted_s"], *(row[k] for k in COMPUTE)
    )
    ans = t["result"]
    count = sum(a["acquisition_counted"] for a in steps)
    row.update(
        steps=len(steps),
        unique_scans_charged=count,
        references_without_acquisition=len(steps) - count,
        goal=t.get("goal"),
        accepted=ans["accepted"],
        value=ans.get("value"),
        unit=ans.get("unit"),
        reason=ans.get("reason"),
        frame_sequence=" ".join(a["frame"] for a in steps),
    )
    return row


def offline(folder):
    by_id = index(folder)
    (t,) = read(folder, "tasks")
    ref = read(folder, "evaluator")
    run, rep, task = folder.parts[-3:]
    key = identifier(run, rep, t, ref["seed"])
    if (
        key["task"] != ref["task"]
        or ref["name"] != key["name"]
        or int(task[1:]) != key["task"]
    ):
        raise ValueError(f"Task mismatch in {folder}")
    cached = bool(ref.get("preacquired"))
    seen = set()
    steps = actions(key, t, by_id, seen, cached)
    if seen != set(by_id):
        raise ValueError(f"Unaccounted scan in {folder}")
    row = summary(key, t, steps, ref["begin_s"], ref["inspect_s"])
    row.update(
        setup_s=ref["setup_s"],
        preacquired_surveys=cached,
        other_overhead_s=remaining(
            ref["total_s"], ref["setup_s"], ref["begin_s"], ref["inspect_s"]
        ),
    )
    finish(row, EPISODE)
    reconcile(row["total_s"], ref["total_s"], folder)
    return steps, row


def transport(folder):
    events = read(folder, "transport")
    if not events or events[0]["op"] != "open" or events[-1]["op"] != "close":
        raise ValueError(f"Missing sandbox boundary events in {folder}")
    # A re-open during a specimen switch is already inside switch_s.
    before = {"open": 0.0, "state": 0.0}
    for event in events:
        if event["op"] not in before:
            break
        before[event["op"]] += duration(event["wall_s"])
    closing = 0.0
    for event in reversed(events):
        if event["op"] != "close":
            break
        closing += duration(event["wall_s"])
    return before["open"], before["state"], closing


def sandbox(folder, run):
    if run.get("mode") != "sandbox":
        raise ValueError(f"Expected sandbox metadata in {folder}")
    by_id = index(folder)
    tasks = read(folder, "tasks")
    opening, state, closing = transport(folder)
    groups = math.fsum(g["total_s"] for g in run["groups"])
    residual = remaining(
        run["total_s"], run["setup_s"], opening, state, groups, closing
    )
    seen, rows, frames = set(), [], []
    for g in run["groups"]:
        sample = g["sample"]
        subset = [t for t in tasks if t["specimen"] == sample]
        if not subset:
            raise ValueError(f"Missing tasks in {folder} for {sample}")
        before = remaining(g["before_search_s"], g["switch_s"])
        group_other = remaining(
            g["total_s"], g["before_search_s"], *(t["wall_s"] for t in subset)
        )
        # The V7 CLI assigns seed plus the specimen index.
        seed = run["seed"] + ("mems", "soimems", "asic", "metalens").index(sample)
        for j, t in enumerate(subset):
            order = len(rows) + 1
            key = identifier(folder.name, "", t, seed)
            steps = actions(key, t, by_id, seen)
            frames.extend(steps)
            row = summary(key, t, steps, before if j == 0 else 0.0, t["wall_s"])
            row.update(
                execution_order=order,
                client_setup_s=run["setup_s"] if order == 1 else 0.0,
                open_http_s=opening if order == 1 else 0.0,
                initial_state_http_s=state if order == 1 else 0.0,
                switch_s=g["switch_s"] if j == 0 else 0.0,
                group_overhead_s=group_other if j == len(subset) - 1 else 0.0,
                close_http_s=closing if order == len(tasks) else 0.0,
                run_overhead_s=residual if order == len(tasks) else 0.0,
            )
            rows.append(finish(row, LIVE))
    if len(rows) != len(tasks) or seen != set(by_id):
        raise ValueError(f"Incomplete task-to-frame mapping in {folder}")
    reconcile(math.fsum(r["total_s"] for r in rows), run["total_s"], folder)
    return frames, rows


def save(path, header, records):
    temp = None
    try:
        with NamedTemporaryFile(
            mode="w", dir=path.parent, delete=False, encoding="utf-8", newline=""
        ) as f:
            temp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=header)
            writer.writeheader()
            writer.writerows(records)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def export(root: Path, out: Path):
    frames, episodes, live = [], [], []
    for source in ("runs", "recheck", "fixed", "paired"):
        for p in sorted((root / source).glob("R[0-9][0-9]/T[0-9][0-9]/evaluator.json")):
            steps, episode = offline(p.parent)
            episodes.append(episode)
            frames.extend(steps)
    for source in ("release", "live_final", "live", "opticcheck"):
        folder = root / source
        if not (folder / "run.json").exists():
            continue
        run = read(folder, "run")
        if not run.get("complete") or not (folder / "transport.json").exists():
            print(f"Skipped unfinished {source}")
            continue
        steps, rows = sandbox(folder, run)
        print(f"{source}: {len(rows)} tasks, {sum(x['total_s'] for x in rows):.6f} s")
        frames.extend(steps)
        live.extend(rows)
    out.mkdir(parents=True, exist_ok=True)
    save(out / "frame_times.csv", FRAME, frames)
    save(out / "episode_times.csv", EPISODE, episodes)
    save(out / "live_times.csv", LIVE, live)
    print(
        f"{len(frames)} actions, {len(episodes)} offline episodes, {len(live)} live tasks"
    )
    return frames, episodes, live


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/tmp/v7data"))
    parser.add_argument("--out", type=Path, default=Path("v7"))
    args = parser.parse_args()
    export(args.root, args.out)


if __name__ == "__main__":
    main()
