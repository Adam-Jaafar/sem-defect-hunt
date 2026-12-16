"""Matched, offline search on native crops from paired digital-twin detector fields.

The network sees only one 384 x 288 pixel window per call. A frozen policy either
stops on the first threshold crossing or exhausts its budget and abstains. A
separate forced-choice baseline always sweeps the field and takes the highest
peak. We score both only after deciding every action. This replay cannot assess
alignment, physically moving the stage, a metrology tolerance or an official score.
"""

import argparse
import csv
import io
import json
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

WIDTH, HEIGHT = 384, 288
VIEWS = ("context3", "detail")
METHODS = ("unet", "jepa", "fusion")


def _axis(extent, size, n, rng):
    """Draw ordered anchors without gaps or out-of-bounds crops."""
    end = extent - size
    anchors = [0]
    for i in range(1, n - 1):
        left = max(anchors[-1] + size // 4, end - size * (n - 1 - i))
        right = min(anchors[-1] + size, end - size // 4 * (n - 1 - i))
        anchors.append(int(rng.integers(left, right + 1)))
    return anchors + [end]


def plan(shape, rng):
    """Return a jittered cover and matched permutations, one per starting tile."""
    h, w = shape
    if (h, w) != (768, 1024):
        raise ValueError("Expected native 1024 x 768 detector image")
    if rng.integers(2):
        tiles = [
            (x, y) for y in _axis(h, HEIGHT, 3, rng) for x in _axis(w, WIDTH, 4, rng)
        ]
    else:
        tiles = [
            (x, y) for x in _axis(w, WIDTH, 3, rng) for y in _axis(h, HEIGHT, 4, rng)
        ]
    rng.shuffle(tiles)
    orders = []
    for start in range(len(tiles)):
        rest = [j for j in range(len(tiles)) if j != start]
        rng.shuffle(rest)
        orders.append([start] + rest)
    return tiles, orders


def _predict(model, tile):
    t = time.perf_counter_ns()
    heat = model.predict(tile)
    elapsed = (time.perf_counter_ns() - t) / 1e6
    if heat.shape != tile.shape or not (heat.min() >= 0 and heat.max() <= 1):
        raise ValueError("Detector must return a finite spatial score map in [0, 1]")
    return heat, elapsed


def _peak(heat, threshold, x0, y0, elapsed):
    t = time.perf_counter_ns()
    y, x = np.unravel_index(heat.argmax(), heat.shape)
    score = float(heat[y, x])
    return dict(
        x=int(x0 + x),
        y=int(y0 + y),
        score=score,
        threshold=float(threshold),
        alarm=int(score >= threshold),
        infer_ms=elapsed + (time.perf_counter_ns() - t) / 1e6,
    )


def infer(gray, tiles, unet, jepa):
    """Cache model outputs only. Metadata and labels are unavailable here."""
    records = {name: [] for name in METHODS}
    cut_u = getattr(unet, "peak_threshold", unet.threshold)
    cut_j = getattr(jepa, "peak_threshold", jepa.threshold)
    for i, (x0, y0) in enumerate(tiles):
        tile = gray[y0 : y0 + HEIGHT, x0 : x0 + WIDTH].copy()
        u, tu = _predict(unet, tile)
        j, tj = _predict(jepa, tile)
        t = time.perf_counter_ns()
        fused = (u + j) * 0.5
        tf = tu + tj + (time.perf_counter_ns() - t) / 1e6
        for name, heat, threshold, ms in (
            ("unet", u, cut_u, tu),
            ("jepa", j, cut_j, tj),
            ("fusion", fused, (cut_u + cut_j) / 2, tf),
        ):
            records[name].append(
                dict(
                    tile=i,
                    x0=x0,
                    y0=y0,
                    width=WIDTH,
                    height=HEIGHT,
                    **_peak(heat, threshold, x0, y0, ms),
                )
            )
    return records


def choose(records, orders):
    """Use the score of each visited tile. The episode trace ends at the stop."""
    episodes = []
    for order in orders:
        visited = []
        selected = None
        for i in order:
            visited.append(i)
            if records[i]["alarm"]:
                selected = i
                break
        out = records[selected] if selected is not None else {}
        episodes.append(
            dict(
                start=order[0],
                order=" ".join(map(str, visited)),
                selected_tile=selected,
                acquisitions=len(visited),
                x=out.get("x"),
                y=out.get("y"),
                score=out.get("score"),
                infer_ms=sum(records[k]["infer_ms"] for k in visited),
            )
        )
    best = max(range(len(records)), key=lambda i: records[i]["score"])
    return episodes, best


def evaluate(mask, records, decisions, info):
    """Attach labels to frozen outputs. Exact localization uses one mask pixel."""
    if not mask.any():
        raise ValueError("A target has no annotated pixels")
    frames, episodes, sweep = [], [], []
    for name in METHODS:
        common = dict(info, method=name)
        annotated = []
        for frame in records[name]:
            left, top = frame["x0"], frame["y0"]
            roi = mask[top : top + HEIGHT, left : left + WIDTH]
            annotated.append(
                dict(
                    common,
                    **frame,
                    hit=int(mask[frame["y"], frame["x"]]),
                    mask_pixels=int(np.count_nonzero(roi)),
                    center_hit=int(roi[HEIGHT // 2, WIDTH // 2]),
                )
            )
        frames.extend(annotated)
        decisions_here, best = decisions[name]
        for e in decisions_here:
            k = e["selected_tile"]
            hit = 0 if k is None else annotated[k]["hit"]
            episodes.append(dict(common, **e, hit=hit))
        winner = annotated[best]
        sweep.append(
            dict(
                common,
                selected_tile=best,
                x=winner["x"],
                y=winner["y"],
                score=winner["score"],
                alarm=winner["alarm"],
                hit=winner["hit"],
                infer_ms=sum(f["infer_ms"] for f in annotated),
            )
        )
    return frames, episodes, sweep


def _interval(episodes, key="hit"):
    # Bootstrap the independent specimen seeds, retaining all linked views and starts.
    counts = defaultdict(lambda: [0, 0])
    for e in episodes:
        c = counts[e["specimen_seed"]]
        c[0] += e[key]
        c[1] += 1
    if len(counts) < 2:
        return None
    rng = np.random.default_rng(20261215)
    sample_seeds = rng.integers(len(counts), size=(2000, len(counts)))
    totals = np.array(list(counts.values()))[sample_seeds].sum(axis=1)
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()


def paired(episodes):
    """Paired differences relative to U-Net, with specimen-level uncertainty."""
    ref = {
        (e["target_id"], e["view"], e["start"]): e
        for e in episodes
        if e["method"] == "unet"
    }
    out = {}
    for method in ("jepa", "fusion"):
        diffs = []
        for e in episodes:
            if e["method"] == method:
                r = ref[e["target_id"], e["view"], e["start"]]
                diffs.append(
                    dict(
                        specimen_seed=e["specimen_seed"],
                        hit=e["hit"] - r["hit"],
                        acquisitions=e["acquisitions"] - r["acquisitions"],
                    )
                )
        out[method + "_minus_unet"] = {
            key: dict(
                difference=float(np.mean([row[key] for row in diffs])),
                seed_ci95=_interval(diffs, key),
            )
            for key in ("hit", "acquisitions")
        }
    return out


def metrics(frames, episodes, sweep):
    result = {}
    for method in METHODS:
        f, e, s = [
            [r for r in group if r["method"] == method]
            for group in (frames, episodes, sweep)
        ]
        if not f:
            continue
        neg = [r for r in f if not r["mask_pixels"]]
        false = sum(r["alarm"] for r in neg)
        abstain = sum(r["selected_tile"] is None for r in e)
        hits = sum(r["hit"] for r in e)
        full = sum(r["hit"] for r in s)
        accepted_full = sum(r["hit"] * r["alarm"] for r in s)
        ms = [r["infer_ms"] for r in e]
        result[method] = dict(
            fields=len(s),
            targets=len({r["target_id"] for r in s}),
            seeds=len({r["specimen_seed"] for r in s}),
            episodes=len(e),
            hits=hits,
            hit_rate=hits / len(e),
            hit_rate_seed_ci95=_interval(e),
            abstentions=abstain,
            wrong_stops=len(e) - hits - abstain,
            threshold=f[0]["threshold"],
            windows=len(f),
            negative_windows=len(neg),
            negative_alarms=false,
            false_alarm_rate=false / len(neg) if neg else None,
            full_sweep_hits=full,
            full_sweep_hit_rate=full / len(s),
            thresholded_full_sweep_hits=accepted_full,
            thresholded_full_sweep_hit_rate=accepted_full / len(s),
            first_tile_center_hit_rate=sum(r["center_hit"] for r in f) / len(f),
            mean_acquisitions=sum(r["acquisitions"] for r in e) / len(e),
            mean_infer_ms=float(np.mean(ms)),
            median_infer_ms=float(np.median(ms)),
            p90_infer_ms=float(np.percentile(ms, 90)),
            mean_full_sweep_infer_ms=float(np.mean([r["infer_ms"] for r in s])),
        )
    return result


def _read(zf, path):
    with Image.open(io.BytesIO(zf.read(path))) as image:
        if image.mode not in ("L", "1"):
            raise ValueError("Expected grayscale image or mask")
        return np.asarray(image)


def manifest(path, split):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seeds = {}
    if len({r["target_id"] for r in rows}) != len(rows):
        raise ValueError("Repeated target identity")
    for r in rows:
        seed = r["specimen_seed"]
        if not seed or seeds.setdefault(seed, r["split"]) != r["split"]:
            raise ValueError("Missing seed or same specimen seed in multiple splits")
    selected = [r for r in rows if r["split"] == split]
    if not selected:
        raise ValueError("Empty split")
    return selected


def run(data, out, split, seed, unet, jepa):
    rng = np.random.default_rng(seed)
    rows = manifest(data / "SEM_Seed_Splits.csv", split)
    groups = ([], [], [])
    with zipfile.ZipFile(data / "SEM_Defect_Hunt_500_Targets.zip") as archive:
        for i, row in enumerate(rows):
            for view in VIEWS:
                gray = _read(archive, row[view + "_image"])
                tiles, orders = plan(gray.shape, rng)
                if not i and view == VIEWS[0]:
                    infer(gray, tiles[:1], unet, jepa)  # Untimed, native-pixel warmup.
                records = infer(gray, tiles, unet, jepa)
                decisions = {
                    key: choose(value, orders) for key, value in records.items()
                }
                mask = _read(archive, row[view + "_mask"]) > 0
                if gray.shape != mask.shape:
                    raise ValueError("Unregistered mask")
                info = {
                    k: row[k]
                    for k in ("target_id", "reveal_label", "specimen_seed", "specimen")
                }
                info.update(
                    view=view,
                    nm_per_px=row[view + "_nm_per_px"],
                    source_image=row[view + "_image"],
                    source_mask=row[view + "_mask"],
                    repeated_train_shape=bool(
                        int(row[view + "_identical_masks_in_other_train_images"])
                    ),
                )
                for group, new in zip(groups, evaluate(mask, records, decisions, info)):
                    group.extend(new)
            if (i + 1) % 10 == 0:
                print(f"Replayed {i + 1} / {len(rows)} targets", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for filename, group in zip(("frames.csv", "episodes.csv", "fields.csv"), groups):
        with (out / filename).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(group[0]))
            writer.writeheader()
            writer.writerows(group)
    result = dict(
        split=split,
        random_seed=seed,
        tile_size=[WIDTH, HEIGHT],
        windows_per_field=12,
        methods=metrics(*groups),
        paired=paired(groups[1]),
        protocol=(
            "12 distinct starts per detector field. Scores are reused across orders. "
            "Stop on the first tile reaching the validation peak cutoff. "
            "A hit requires the predicted pixel to be in the annotated mask. "
            "An abstention counts as a miss. Fusion averages the maps and the cutoffs. "
            "Full sweep always selects a peak. Negative windows contain zero annotated "
            "pixels and may contain other features. Times sum warmed detector and peak "
            "selection costs, excluding image loading and microscope operations. "
            "Confidence intervals use 2,000 percentile bootstrap samples of specimen seeds."
        ),
    )
    for key, label in (
        ("view", "by_view"),
        ("reveal_label", "by_label"),
        ("repeated_train_shape", "by_shape_overlap"),
    ):
        result[label] = {
            str(v): metrics(*[[r for r in g if r[key] == v] for g in groups])
            for v in sorted({r[key] for r in groups[2]})
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Training archive and grouped CSV directory",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--split", choices=("train", "validation", "test"), default="test"
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=50931)
    args = parser.parse_args()
    import cv2
    import torch

    from .jepa import JEPADetector
    from .vision import UNetDetector

    start = time.perf_counter()
    u, j = UNetDetector(), JEPADetector()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    result = run(args.data, args.out, args.split, args.seed, u, j)
    result.update(threads=args.threads, replay_wall_s=time.perf_counter() - start)
    (args.out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(result["methods"], indent=2))


if __name__ == "__main__":
    main()
