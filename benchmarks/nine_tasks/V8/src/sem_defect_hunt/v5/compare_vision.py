"""Paired uncertainty across held-out specimen seeds, including both scales.

python -m sem_defect_hunt.v5.compare_vision --data /data --metrics /outputs
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def _paired_scores(folder, method, targets):
    table = json.loads((folder / f"{method}_metrics.json").read_text())
    peak_cut = float(table["peak_threshold"])
    collected = {}
    for row in _read(folder / f"{method}_metrics_frames.csv"):
        if row["split"] != "test":
            continue
        key = row["target_id"], row["scale"], row["window"]
        if key in collected:
            raise ValueError("Duplicate evaluation row")
        collected[key] = row
    out = {}
    for target in targets:
        for scale in ("context3", "detail"):

            def get(kind, target=target, scale=scale):
                return collected[target, scale, kind]

            pos, neg, full = (get(k) for k in ("positive", "background", "full"))
            if int(neg["mask_pixels"]) or not int(pos["mask_pixels"]):
                raise ValueError("Invalid foreground/background pair")

            def hit(r):
                return r["argmax_hit"] == "True" and float(r["peak"]) >= peak_cut

            false_alarm = float(neg["peak"]) >= peak_cut
            out[target, scale] = {
                "full_dice": float(full["dice"]),
                "full_iou": float(full["iou"]),
                "full_localization": float(hit(full)),
                "crop_dice": float(pos["dice"]),
                "crop_iou": float(pos["iou"]),
                "crop_localization": float(hit(pos)),
                "crop_false_alarm": float(false_alarm),
                "crop_balanced_score": (hit(pos) + (not false_alarm)) / 2,
            }
    if len(collected) != 3 * len(out):
        raise ValueError("Model evaluations differ from test split")
    return out


def compare(data, folder, repeats=20_000, seed=5125):
    """Sample entire seeds with replacement, preserving within-seed correlations."""
    test = [r for r in _read(data / "SEM_Seed_Splits.csv") if r["split"] == "test"]
    targets = {r["target_id"]: r["specimen_seed"] for r in test}
    if len(targets) != len(test) or not targets:
        raise ValueError("Missing or repeated test target")
    clusters = sorted(set(targets.values()))
    n = len(clusters)
    methods = ("unet", "jepa")
    arrays = [_paired_scores(folder, name, targets) for name in methods]
    rows = list(arrays[0])
    which = [clusters.index(targets[t]) for t, scale in rows]
    sizes = np.bincount(which, minlength=n)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.ones(n) / n, size=repeats)
    denom = weights @ sizes
    output = dict(
        specimens=n,
        targets=len(targets),
        images=len(rows),
        resamples=repeats,
        seed=seed,
        method=(
            "Paired percentile bootstrap with 95% intervals over specimen seeds. "
            "Each sampled seed retains all targets, both views, and both models. "
            "Means weight individual views equally. Localization requires a peak "
            "inside the mask and above the validation cutoff. A crop pair is scored "
            "by averaging localization and correct rejection of mask-empty background. "
            "The interval conditions on these fitted models and fixed crop offsets. "
            "Positive U-Net minus JEPA differences favor U-Net except for false alarms."
        ),
        results={},
    )
    for metric in arrays[0][rows[0]]:
        values = np.array([[a[key][metric] for a in arrays] for key in rows])
        sums = np.zeros((n, 2))
        np.add.at(sums, which, values)
        means = weights @ sums / denom[:, None]
        point = values.mean(axis=0)
        result = {}
        for name, j in zip((*methods, "unet_minus_jepa"), ([1, 0], [0, 1], [1, -1])):
            result[name] = dict(
                mean=float(point @ j),
                ci95=np.quantile(means @ j, [0.025, 0.975]).tolist(),
            )
        output["results"][metric] = result
    (folder / "vision_paired_ci.json").write_text(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    args = parser.parse_args()
    compare(args.data, args.metrics)
