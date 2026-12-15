"""Leave one MEMS seed out for a separate frozen-encoder prediction experiment.

From the benchmark data directory use python "$CODE/v3_transfer.py".
No experiment here changes ranking, acceptance, image capture or model weights.
The stage motion selects the source crop. The zoom sets the crop scale and
selects one of two fits. Only the previous frame and commanded action enter
each prediction. The observed following frame is used solely for evaluation
in its own held-out fold.
"""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as nd

from model import MaskedJEPA, normalized, prep

RIDGE = 0.05


def sample(image, dx_um, dy_um, hfw_um, zoom):
    """Central square of the new FOV in the old frame, in physical coordinates.

    On this level stage, positive X is leftward and positive Y is upward.
    The simulator uses (width/2, height/2) as the center pixel coordinate.
    """
    height, width = image.shape
    if zoom <= 0 or hfw_um <= 0:
        raise ValueError("Positive field width and magnification required")
    pitch = hfw_um / width
    step = min(height, width) / (96 * zoom)
    offset = (np.arange(96) - 47.5) * step
    x = width / 2 - dx_um / pitch + offset
    y = height / 2 - dy_um / pitch + offset
    if min(x[0], y[0]) < 0 or x[-1] >= width or y[-1] >= height:
        raise ValueError("Requested crop extends beyond source frame")
    # Fixed contrast for all scans. No normalization using the next frame.
    src = image.astype("f") / 257
    if step > 1:
        src = nd.gaussian_filter(src, 0.4 * np.sqrt(step**2 - 1.0))
    return nd.map_coordinates(
        src, np.meshgrid(y, x, indexing="ij"), order=1, mode="nearest"
    )


@torch.inference_mode()
def encode(images, weights):
    net = MaskedJEPA()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    x = prep(torch.from_numpy(np.stack(images))[:, None])
    return normalized(net.teacher(x)[-1]).numpy().astype(float)


def directions(geometry, mean):
    smooth = nd.uniform_filter(geometry, size=(1, 1, 3, 3), mode="nearest")
    return np.stack([geometry, smooth - geometry, mean - geometry], axis=-1)


def fit(geometry, target):
    """Three scalar coefficients, shrunk toward pure geometric resampling.

    The squared error sums over channels and averages over positions and pairs.
    Weights for one zoom regime are shared by every position and channel.
    """
    mean = target.mean(0)
    x = directions(geometry, mean).reshape(-1, 3)
    y = (target - geometry).reshape(-1)
    n = np.prod(geometry.shape) / geometry.shape[1]
    beta = np.linalg.solve(x.T @ x + n * RIDGE * np.eye(3), x.T @ y)
    return mean, beta


def validate(seeds, zooms, geometry, target):
    predicted, prior = np.zeros_like(geometry), np.zeros_like(geometry)
    folds = []
    for zoom in np.unique(zooms):
        for held in np.unique(seeds):
            train = (seeds != held) & (zooms == zoom)
            test = (seeds == held) & (zooms == zoom)
            if (
                test.sum() != 1
                or np.unique(seeds[train]).size != len(np.unique(seeds)) - 1
            ):
                raise ValueError("One pair per zoom per seed is required")
            mean, beta = fit(geometry[train], target[train])
            predicted[test] = geometry[test] + directions(geometry[test], mean) @ beta
            prior[test] = mean
            folds.append(
                {
                    "held_out": int(held),
                    "training_seeds": sorted(map(int, seeds[train])),
                    "zoom": float(zoom),
                    "rescale": float(beta[0]),
                    "smooth": float(beta[1]),
                    "toward_mean": float(beta[2]),
                }
            )
    return predicted, prior, folds


def scores(prediction, actual):
    err = ((prediction - actual) ** 2).sum(1).mean((1, 2))
    norms = np.linalg.norm(prediction, axis=1) * np.linalg.norm(actual, axis=1)
    cos = ((prediction * actual).sum(1) / np.maximum(norms, 1e-12)).mean((1, 2))
    return err, cos


def run():
    torch.set_num_threads(1)
    start = perf_counter()
    src, out = Path("live/archive"), Path("results")
    with (src / "transitions.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    seeds = np.array([int(r["seed"]) for r in rows])
    zooms = np.array([float(r["zoom_factor"]) for r in rows])
    if len(rows) != 14 or len(np.unique(seeds)) != 7 or len(np.unique(zooms)) != 2:
        raise ValueError("Expected two transitions on each of seven seeds")
    groups = [[], [], []]
    for r, zoom in zip(rows, zooms, strict=True):
        old, new = [
            np.asarray(Image.open(src / (r[k] + ".png")))
            for k in ("from_frame", "to_frame")
        ]
        dx, dy, width = [float(r[k]) for k in ("dx_um", "dy_um", "initial_hfw_um")]
        groups[0].append(sample(old, 0, 0, width, zoom))
        groups[1].append(sample(old, dx, dy, width, zoom))
        groups[2].append(sample(new, 0, 0, float(r["final_hfw_um"]), 1))
    center, geometry, target = np.split(
        encode([image for group in groups for image in group], "weights/jepa.pt"), 3
    )
    encoding_s = perf_counter() - start
    tick = perf_counter()
    corrected, prior, folds = validate(seeds, zooms, geometry, target)
    fit_predict_s = perf_counter() - tick
    methods = {
        "center": center,
        "geometry": geometry,
        "mean": prior,
        "corrected": corrected,
    }
    metrics = {}
    for name, v in methods.items():
        metrics[name + "_sqerr"], metrics[name + "_cos"] = scores(v, target)
    metrics["improvement_sqerr"] = (
        metrics["geometry_sqerr"] - metrics["corrected_sqerr"]
    )
    metrics["improvement_cos"] = metrics["corrected_cos"] - metrics["geometry_cos"]
    out.mkdir(exist_ok=True)
    with (out / "real_pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], *metrics])
        writer.writeheader()
        for idx, row in enumerate(rows):
            writer.writerow({**row, **{k: v[idx] for k, v in metrics.items()}})
    summary = {}
    for group, mask in [
        ("all", seeds > 0),
        *((str(v), zooms == v) for v in np.unique(zooms)),
    ]:
        summary[group] = {k: float(v[mask].mean()) for k, v in metrics.items()}
        summary[group]["n"] = int(mask.sum())
        summary[group]["wins_sqerr_vs_geometry"] = int(
            (metrics["improvement_sqerr"][mask] > 0).sum()
        )
        summary[group]["wins_cos_vs_geometry"] = int(
            (metrics["improvement_cos"][mask] > 0).sum()
        )
    result = {
        "scope": "MEMS particle-centered trajectories only. Seven seeds, two related pairs each. No downstream or live speed estimate.",
        "model": "Frozen weights/jepa.pt teacher, spatially centered unit vectors of shape 48 x 12 x 12. Signed stage offset and magnification determine geometric crop. Same zoom with zero stage offset gives center.",
        "input": "Central square resampled to 96 x 96 at fixed intensity scale. No registration against future pixels.",
        "correction": "geometry + rescale * geometry + smooth * (3x3 filtered geometry - geometry) + toward_mean * (training mean target - geometry). One ridge regression per training split and zoom.",
        "ridge": RIDGE,
        "load_crop_encode_s": encoding_s,
        "all_fold_fit_predict_s": fit_predict_s,
        "score": "Squared Euclidean error and cosine similarity averaged over 144 spatial locations per pair. Held-out pairs weighted equally. Positive improvements favor correction over geometry.",
        "caution": "Mean target can predict common centered morphology. Interpreting this as evidence for learning arbitrary motions, focus changes or detector switches would be unjustified.",
        "folds": folds,
        "summary": summary,
    }
    (out / "real_transfer.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
