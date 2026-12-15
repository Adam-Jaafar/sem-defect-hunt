"""Run controlled replays, evaluate locked choices and separately time uncached decisions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import infer
from scenes import KIND, MEAS, SCALE, TASKS, TOL
from v3_policy import (
    CENTER,
    MAIN,
    MODES,
    G,
    Inspector,
    J,
    Navigator,
    U,
    crop_pose,
    cuts_all,
    decide,
    pair,
)

ROOT = Path("results")
PANELS = ("rotation", "sandbox", "legacy")


def task_for(panel, idx):
    if panel in ("rotation", "confirm"):
        return int(idx // 200 + 1)
    if panel == "sandbox":
        return int(idx // 40 + 1)
    return int(idx % 9 + 1)


def inputs(panel):
    with np.load(f"work/{panel}.npz") as data:
        return {k: data[k] for k in ("lo", "hi", "kind", "alt")}


def visual_pairs(panel):
    if panel == "sandbox":
        return {}
    if panel == "legacy":
        df = pd.read_csv(ROOT / "visual.csv")
        df["idx"] = df.task - 1 + (df.split == "untouched") * 9
        assert sorted(df.idx) == list(range(17))
    else:
        df = pd.concat([pd.read_csv(ROOT / f"blind_{letter}.csv") for letter in "abc"])
        df = pd.read_csv(ROOT / "mapping.csv").merge(
            df, on=["task", "card"], validate="one_to_one"
        )
        assert sorted(df.idx) == list(range(1800))
        assert all(df.idx // 200 + 1 == df.task)
    picks = {
        int(r.idx): [int(a) - 1 for a in r.order.split("-")] for r in df.itertuples()
    }
    for v in picks.values():
        pair(v)
    return picks


def standard_arrays(panel, group):
    acc = {}
    for s in (17, 29, 43):
        with np.load(f"work/{panel}_{group}_{s}.npz") as raw:
            for key in ("guide_score", "main", "main_score", "second", "second_score"):
                if key in raw:
                    if key not in acc:
                        acc[key] = raw[key].astype("f") / 3
                    else:
                        acc[key] += raw[key].astype("f") / 3
    return acc


def frozen_plans(panel):
    data = inputs(panel)
    config = {"panel": panel, "previews": len(data["lo"])}
    nav = Navigator()
    plan = nav.plan_batch(data["lo"].reshape(-1, 4, 48, 48), data["kind"][::4])
    Path(f"work/{panel}_plans.json").write_text(json.dumps(plan))
    config["nplans"] = len(plan)
    print(config, flush=True)


def regular_cache(panel):
    for tag in [f"{model}_{s}" for s in (17, 29, 43) for model in ("base", "pre")]:
        infer.cache(tag, [panel])
    frozen_plans(panel)


def make_rows(panel, methods=MODES):
    """Share offline detail arrays for convenience. Choices access only individual requested outputs."""
    data = inputs(panel)
    vis = visual_pairs(panel) if G in methods else {}
    cuts = cuts_all()
    rim = json.loads(Path("checkpoints/rim.json").read_text())
    plans = json.loads(Path(f"work/{panel}_plans.json").read_text())
    standard = {
        g: standard_arrays(panel, g)
        for g in (("base", "pre") if U in methods else ("pre",))
    }
    second_id = np.cumsum(data["kind"] == 7) - 1
    zoom_detector = Inspector(J)
    rows = []
    for i, plan in enumerate(plans):
        t = task_for(panel, i)
        start = i * 4
        assert all(data["kind"][start : start + 4] == KIND[t - 1])
        for method in methods:
            if method == G and i not in vis:
                continue
            arrays = standard["base" if method == U else "pre"]
            if method == U:
                route = pair(
                    np.argsort(
                        -arrays["guide_score"][start : start + 4], kind="stable"
                    )[:2]
                )
            elif method == G:
                route = pair(vis[i])
            else:
                route = plan

            def fetch(field, pose, tilt, start=start, arrays=arrays):
                ix = start + field
                if tilt:
                    assert data["kind"][ix] == 7 and pose == CENTER
                    alt = second_id[ix]
                    return (
                        data["alt"][ix],
                        arrays["second"][alt],
                        arrays["second_score"][alt],
                    )
                img = data["hi"][ix]
                if pose == CENTER:
                    return img, arrays["main"][ix], arrays["main_score"][ix]
                view = crop_pose(img, pose)
                return view, *zoom_detector.base.segment(
                    view[None], data["kind"][ix : ix + 1]
                )

            result = decide(method, t, route, fetch, cuts[method, t], rim)
            rows.append(dict(panel=panel, idx=i, **result))
        if (i + 1) % 200 == 0:
            print("decisions", panel, i + 1, flush=True)
    return rows


def score(panel, rows):
    with np.load(f"work/{panel}.npz") as f:
        targets, truths, seeds = f["target"], f["truth"], f["seed"]
    for r in rows:
        start = r["idx"] * 4
        j = r["task"] - 1
        truth = int(targets[start])
        assert np.all(targets[start : start + 4] == truth) and -1 <= truth < 4
        fields = [int(a) for a in r["order"].split("-")]
        assert r["tile"] in fields and len(fields) == len(set(fields)) == r["visits"]
        real = truth >= 0
        measured = j in MEAS
        tx, ty, val = truths[start + truth] if real else (np.nan,) * 3
        error = np.nan
        if real and r["tile"] == truth + 1:
            if measured:
                error = abs(r["value"] / val - 1)
            else:
                error = np.hypot(r["x"] - tx, r["y"] - ty) * SCALE[KIND[j]]
        r.update(
            seed=int(seeds[start]),
            positive=int(real),
            target_tile=truth + 1,
            true_x=tx,
            true_y=ty,
            truth=val if measured else np.nan,
            error=error * 100 if measured else error,
            pass_limit=TOL[j] * 100 if measured else TOL[j],
            error_unit="%" if measured else "um",
            first=int(fields[0] == truth + 1),
            visited=int(truth + 1 in fields),
            correct=int(truth + 1 == r["tile"]),
            success=int(r["alarm"] and error <= TOL[j]) if real else 1 - r["alarm"],
        )
    return pd.DataFrame(rows)


def summarize(df):
    accum = []
    for (panel, method), subset in df.groupby(["panel", "method"]):
        for j in [0] + sorted(subset.task.unique()):
            q = subset if j == 0 else subset[subset.task == j]
            p = q[q.positive == 1]
            n = q[q.positive == 0]
            accum.append(
                {
                    "panel": panel,
                    "method": method,
                    "task": j,
                    "n": len(p),
                    "name": TASKS[j - 1] if j else "All",
                    "first": p["first"].sum(),
                    "visited": p.visited.sum(),
                    "correct": p.correct.sum(),
                    "passed": p.success.sum(),
                    "n_blank": len(n),
                    "false_alarms": n.alarm.sum(),
                    "first_stops": (p.visits == 1).sum(),
                    "early_blank": (n.visits == 1).sum(),
                    "zoomed": (p.zoom > 1).sum(),
                    "scans": p.scans.sum(),
                    "total_scans": q.scans.sum(),
                    "med_error": p.error.median()
                    if j and p.error.notna().any()
                    else np.nan,
                }
            )
    pd.DataFrame(accum).to_csv(ROOT / "summary.csv", index=False)


def assemble():
    full = pd.concat(
        [pd.read_csv(ROOT / f"run_{name}.csv") for name in PANELS], ignore_index=True
    )
    main = full[full.method.isin(MAIN)]
    main.to_csv(ROOT / "predictions.csv", index=False)
    full[~full.method.isin(MAIN)].to_csv(ROOT / "ablations.csv", index=False)
    summarize(full)


def timer(n):
    """Measure actual uncached, serial inference with shuffled model order within episode."""
    models = {}
    loads = []
    for m in MAIN:
        start = time.perf_counter_ns()
        models[m] = Inspector(m)
        loads.append({"method": m, "load_ms": (time.perf_counter_ns() - start) / 1e6})
    pd.DataFrame(loads).to_csv(ROOT / "loads.csv", index=False)
    warm = inputs("legacy")
    for m in MAIN:
        models[m].replay(1, warm, 0, [0, 1])
    rng = np.random.default_rng(638317)
    timings = []
    for panel in ("rotation", "sandbox", "legacy"):
        d = inputs(panel)
        vis = visual_pairs(panel)
        indices = np.arange(len(d["lo"]) // 4)
        if panel == "rotation":
            indices = np.concatenate(
                [
                    np.sort(rng.choice(100, n, replace=False)) * 2 + t * 200
                    for t in range(9)
                ]
            )
        if panel == "sandbox":
            indices = indices[::8]
        rng.shuffle(indices)
        for i in indices:
            t = task_for(panel, i)
            for m in rng.permutation(MAIN):
                if m == G and i not in vis:
                    continue
                r, ms = models[m].replay(t, d, i, vis.get(i))
                timings.append(dict(panel=panel, idx=i, **r, **ms))
            if len(timings) % 100 == 0:
                print("timed", len(timings), flush=True)
        pd.DataFrame(timings).to_csv(ROOT / "timing.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", choices=["prepare", "plans", "score", "assemble", "time"])
    p.add_argument("panels", nargs="*")
    p.add_argument("--size", type=int, default=20)
    args = p.parse_args()
    if args.run == "time":
        timer(args.size)
    elif args.run == "assemble":
        assemble()
    else:
        for panel in args.panels or PANELS:
            if args.run == "plans":
                frozen_plans(panel)
            elif args.run == "prepare":
                regular_cache(panel)
            elif args.run == "score":
                rows = make_rows(panel)
                score(panel, rows).to_csv(ROOT / f"run_{panel}.csv", index=False)
