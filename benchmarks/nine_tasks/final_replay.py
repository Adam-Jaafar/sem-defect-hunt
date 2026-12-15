"""Offline replay of nine SEM cases and their eight unmodified controls.

Run from the directory containing work/, weights/, checkpoints/ and results/cuts.csv.
Optional results/visual.csv must supply two distinct one-based choices per case
(split,task,order, e.g. nine,1,3-2). Only replay of these choices is timed.
The default run makes one warm-up and five timed passes per positive, plus one
fresh-process pass per method. OS file caches are not flushed. No scan is made.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np
import pandas as pd
import torch

import infer
import intent
import readout
from scenes import KIND, MEAS, SCALE, TASKS, TOL

BASE, SADL = "U-Net guide", "Intent + SADL"
JEPA, PRE, VISUAL = "Original JEPA", "Pretrained guide", "ChatGPT guide"
CHECK = " + check"
METHODS = (BASE, SADL, JEPA, PRE, SADL + CHECK, BASE + CHECK)
SIZES = {"nine": 9, "untouched": 8}
STEPS = [
    "input",
    "rank",
    "zoom1",
    "zoom2",
    "select",
    "second_angle",
    "measure",
    "verify",
    "decision",
]
RESULTS = Path("results")


def orders(path):
    """Validate the entire set before any scoring. Never fill missing choices."""
    choices = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8-sig") as file:
            for r in csv.DictReader(file):
                key = r["split"], int(r["task"])
                pair = tuple(int(v) - 1 for v in r["order"].split("-"))
                if (
                    key in choices
                    or len(pair) != 2
                    or len(set(pair)) != 2
                    or not set(pair) <= set(range(4))
                ):
                    raise ValueError(f"Invalid or duplicate visual choice for {key}: {pair}")
                choices[key] = pair
        required = {(s, t) for s, n in SIZES.items() for t in range(1, n + 1)}
        if choices.keys() != required:
            raise ValueError(f"Missing or unexpected visual cases: {required ^ choices.keys()}")
    return choices


def thresholds(path):
    cuts = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        for r in csv.DictReader(file):
            key = r["method"], int(r["task"])
            pair = float(r["cut"]), float(r["cv_cut"])
            if key in cuts or not np.isfinite(pair).all():
                raise ValueError(f"Invalid or duplicate cut for {key}")
            cuts[key] = pair
    # The external guide uses the SADL thresholds without any recalibration.
    for t in range(1, 10):
        cuts[VISUAL, t] = cuts[SADL, t]
        for guide in (BASE, SADL):
            cuts.setdefault((guide + CHECK, t), cuts[guide, t])
    return cuts


def images(split):
    """Only pixels and task family enter inference. The file also holds labels."""
    with np.load(f"work/{split}.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in ("lo", "hi", "alt", "kind")}
    expected = np.repeat(KIND[: SIZES[split]], 4)
    if not np.array_equal(data["kind"], expected):
        raise ValueError(f"Expected four fields per task in task order for {split}")
    for key, width in (("hi", 96), ("alt", 96), ("lo", 48)):
        if data[key].shape != (len(expected), width, width):
            raise ValueError(f"Unexpected {split} {key} shape")
    return data


class Policy:
    def __init__(self, method):
        from train import load

        self.check = method.endswith(CHECK)
        self.guide = method.removesuffix(CHECK)
        detail = "base" if self.guide == BASE else "pre"
        self.detail = [load(f"{detail}_{s}") for s in (17, 29, 43)]
        if self.guide == JEPA:
            self.jepa, self.head = load("jepa"), load("nav")
        elif self.guide == SADL:
            self.actors = [intent.get("sadl", s) for s in (17, 29, 43)]

    def rank(self, lo, kinds):
        if self.guide == JEPA:
            scores = infer.heat(lo, kinds, "nav", self.jepa, self.head, True)[1]
        elif self.guide == SADL:
            x, k = torch.from_numpy(lo), torch.from_numpy(kinds)
            scores = np.stack([net(x, k)[0].numpy() for net in self.actors]).mean(0)
        else:
            scores = sum(
                infer.heat(lo, kinds, "unet", net, low=True)[1] / 3 for net in self.detail
            )
        return np.argsort(-scores, kind="stable")[:2]

    def segment(self, image, kind):
        heat, score = 0.0, 0.0
        for net in self.detail:
            z, v = infer.heat(image, kind, "unet", net)
            heat += z[0].astype("f") / 3
            score += float(v[0]) / 3
        return heat, score


def classical(data, idx):
    return float(infer.heat(data["hi"][idx : idx + 1], data["kind"][idx : idx + 1], "cv")[1][0])


@torch.inference_mode()
def predict(model, data, task, cuts, choice=None):
    """Only two requested zooms, with one additional angle on the winning taper."""
    a = now()
    start = (task - 1) * 4
    group = slice(start, start + 4)
    low, kinds = data["lo"][group], data["kind"][group]
    k, ks = int(kinds[0]), kinds[:1]
    cut, cv_cut = cuts
    b = now()
    pick = choice if model.guide == VISUAL else model.rank(low, kinds)
    p, q = (start + int(tile) for tile in pick)
    c = now()
    h1, z1 = model.segment(data["hi"][p : p + 1], ks)
    d = now()
    h2, z2 = model.segment(data["hi"][q : q + 1], ks)
    e = now()
    h, score, idx = (h1, z1, p) if z1 >= z2 else (h2, z2, q)
    f = now()
    second = model.segment(data["alt"][idx : idx + 1], ks)[0] if k == 7 else None
    g = now()
    x, y, val, _ = readout.measure(data["hi"][idx], h, k, False, second)
    j = now()
    cv_score = classical(data, idx) if model.check else None
    l = now()
    alarm = int(score > cut and (not model.check or cv_score > cv_cut))
    row = {
        "order": f"{p - start + 1}-{q - start + 1}",
        "tile": idx - start + 1,
        "score": score,
        "cut": cut,
        "alarm": alarm,
        "x": float(x),
        "y": float(y),
        "value": float(val) if task - 1 in MEAS else np.nan,
    }
    o = now()
    elapsed = dict(
        zip(STEPS, np.diff([a, b, c, d, e, f, g, j, l, o]) * 1e-6), total=(o - a) * 1e-6
    )
    if k != 7:
        elapsed["second_angle"] = 0.0
    if not model.check:
        elapsed["verify"] = 0.0
    return row, cv_score, elapsed


def evaluate(row, target, truth):
    """Compute physical errors only for correct tiles. Controls have no target."""
    j = row["task"] - 1
    measured = j in MEAS
    tile = int(target) + 1
    tx, ty, tv = truth[target] if tile else (np.nan,) * 3
    error = np.nan
    if row["tile"] == tile:
        if measured:
            error = abs(row["value"] - tv) / tv
        else:
            error = np.hypot(row["x"] - tx, row["y"] - ty) * SCALE[KIND[j]]
    first, second = map(int, row["order"].split("-"))
    return {
        "target_tile": tile,
        "true_x": tx,
        "true_y": ty,
        "truth": tv if measured else np.nan,
        "error": error * 100 if measured else error,
        "success": int(row["alarm"] and error <= TOL[j]),
        "first": int(first == tile),
        "visited": int(tile in (first, second)),
    }


def score(rows):
    # Read answers only after all decisions have been recorded.
    for split, size in SIZES.items():
        with np.load(f"work/{split}.npz", allow_pickle=False) as f:
            targets = f["target"].reshape(size, 4)
            truth = f["truth"].reshape(size, 4, 3)
        valid = (targets >= 0) & (targets < 4) if split == "nine" else targets == -1
        if not valid.all() or not (targets == targets[:, :1]).all():
            raise ValueError(f"Invalid labels for {split}")
        for row in rows:
            if row["split"] == split:
                j = row["task"] - 1
                row.update(evaluate(row, targets[j, 0], truth[j]))
    df = pd.DataFrame(rows)
    df["cv_score"] = df.pop("cv_score")
    df["cv_cut"] = df.pop("cv_cut")
    df.to_csv(RESULTS / "predictions.csv", index=False)
    print(
        df.groupby(["method", "split"])[["first", "visited", "alarm", "success"]].sum(),
        flush=True,
    )


def cold(method, start):
    imported = now()
    cuts = thresholds(RESULTS / "cuts.csv")
    choices = orders(RESULTS / "visual.csv") if method == VISUAL else {}
    data = images("nine")
    ready = now()
    model = Policy(method)
    loaded = now()
    for task in range(1, 10):
        predict(model, data, task, cuts[method, task], choices.get(("nine", task)))
    end = now()
    print(
        json.dumps(
            {
                "method": method,
                "imports_ms": (imported - start) * 1e-6,
                "input_ms": (ready - imported) * 1e-6,
                "load_ms": (loaded - ready) * 1e-6,
                "inference_ms": (end - loaded) * 1e-6,
                "total_ms": (end - start) * 1e-6,
            }
        )
    )


def timings(methods, times, loads, skip_cold):
    raw = pd.DataFrame(times)
    load = pd.DataFrame(loads)
    raw.to_csv(RESULTS / "timing_repeats_ms.csv", index=False)
    load.to_csv(RESULTS / "load_times.csv", index=False)
    cols = STEPS + ["total"]
    group = raw.groupby(["method", "task", "name"])
    med = group[cols].median()
    med["p10_total"] = group.total.quantile(0.1)
    med["p90_total"] = group.total.quantile(0.9)
    med.to_csv(RESULTS / "timing_by_case_ms.csv")
    per_model = med.groupby(level="method")
    means = per_model[cols].mean()
    means["sum9"] = per_model.total.sum()
    means["load"] = load.groupby("method").load_ms.median()
    means.to_csv(RESULTS / "timing_means_ms.csv")
    print(means.round(3), flush=True)
    if not skip_cold:
        records = []
        for method in methods:
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--cold",
                method,
                str(now()),
            ]
            records.append(json.loads(subprocess.check_output(cmd, text=True)))
        pd.DataFrame(records).to_csv(RESULTS / "cold_times_ms.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions-only", action="store_true")
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--cold", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.cold:
        return cold(args.cold[0], int(args.cold[1]))
    cuts = thresholds(RESULTS / "cuts.csv")
    choices = orders(RESULTS / "visual.csv")
    methods = METHODS + ((VISUAL,) if choices else ())
    data = {s: images(s) for s in SIZES}
    rows, times, loads = [], [], []
    models = {}
    for repeat in range(1, 2 if args.predictions_only else 4):
        for method in methods:
            start = now()
            model = Policy(method)
            loads.append({"method": method, "repeat": repeat, "load_ms": (now() - start) * 1e-6})
            models[method] = model
    # One untimed warm-up per positive and a separate control run. Compute
    # unused classical scores as diagnostics only, outside timed inference.
    for split, size in SIZES.items():
        for method in methods:
            for task in range(1, size + 1):
                row, cv, _ = predict(
                    models[method],
                    data[split],
                    task,
                    cuts[method, task],
                    choices.get((split, task)),
                )
                if cv is None:
                    cv = classical(data[split], (task - 1) * 4 + row["tile"] - 1)
                rows.append(
                    dict(
                        split=split,
                        method=method,
                        task=task,
                        **row,
                        cv_score=cv,
                        cv_cut=cuts[method, task][1],
                    )
                )
    score(rows)
    if args.predictions_only:
        return
    rng = np.random.default_rng(563)
    cases = [r for r in rows if r["split"] == "nine"]
    for repeat in range(1, 6):
        for i in rng.permutation(len(cases)):
            ref = cases[i]
            method, task = ref["method"], ref["task"]
            row, _, elapsed = predict(
                models[method],
                data["nine"],
                task,
                cuts[method, task],
                choices.get(("nine", task)),
            )
            if any(row[k] != ref[k] for k in ("order", "tile", "alarm", "x", "y", "score")):
                raise RuntimeError(f"Non-reproducible output for {method}, task {task}")
            times.append(
                dict(
                    method=method,
                    task=task,
                    name=TASKS[task - 1],
                    repeat=repeat,
                    **elapsed,
                )
            )
        print("Timing pass", repeat, flush=True)
    timings(methods, times, loads, args.skip_cold)


if __name__ == "__main__":
    main()
