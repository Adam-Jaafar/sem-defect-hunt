"""Train a compact joint embedding predictive architecture on grouped Reveal fields.

Example
-------
python -m sem_defect_hunt.v5.train_jepa --data v3/reveal --metrics v5/jepa_metrics.json

Each epoch selects a new shifted positive or a background-only window in
each training frame. The predictor learns to recover clean teacher features
from obscured context. A separate pass learns a dense mask from the original
unaltered crops. Masked inputs are never used as annotations.
"""

import argparse
import copy
import json
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .jepa import WEIGHTS, Heatmap, JEPADetector, block, encode_input
from .window_eval import images as native_images
from .window_eval import load_rows


def training_data(folder, split):
    """Store box-filtered native pixels in memory. Coordinates are used only for sampling."""
    if split not in ("train", "validation"):
        raise ValueError("Use the frozen native evaluator to inspect held-out frames")
    records = load_rows(folder)
    samples = []
    for r, view, image, mask in native_images(folder, records, split):
        if image.shape != (768, 1024) or mask.shape != image.shape:
            raise ValueError("Expected registered 1024×768 detector and mask")
        # Drop the final column to keep the box-filter phase exact in every crop.
        image, mask = [
            cv2.resize(a[:, :1023], (341, 256), interpolation=cv2.INTER_AREA)
            for a in (image, mask)
        ]
        ys, xs = np.nonzero(mask >= 128)
        if not len(xs):
            raise ValueError("Expected at least one foreground pixel after filtering")
        path = r[view + "_image"]
        samples.append((image, mask, ys, xs, zlib.crc32(path.encode()), view))
    if not samples:
        raise ValueError(f"No rows with split={split!r}")
    return samples


def window(sample, rng, positive):
    img, m, ys, xs, _, _ = sample
    h, w = 96, 128
    if positive:
        # Select an actual mask pixel including elongated electrode masks.
        idx = rng.integers(len(xs))
        y = int(np.clip(ys[idx] - rng.integers(10, h - 10), 0, len(img) - h))
        x = int(np.clip(xs[idx] - rng.integers(10, w - 10), 0, img.shape[1] - w))
    else:
        for _ in range(500):
            y = rng.integers(img.shape[0] - h + 1)
            x = rng.integers(img.shape[1] - w + 1)
            if not m[y : y + h, x : x + w].any():
                break
        else:
            raise RuntimeError("Cannot locate a mask-empty window")
    return img[y : y + h, x : x + w], m[y : y + h, x : x + w]


def val_data(samples):
    frames = []
    for sample in samples:
        rng = np.random.default_rng(sample[4])
        frames.extend(window(sample, rng, pos) for pos in (True, False))
    images, masks = map(np.stack, zip(*frames))
    return encode_input(images), masks >= 128


def inspect(p, masks, threshold):
    pred = p >= threshold
    area = pred[::2].sum((1, 2)) + masks[::2].sum((1, 2))
    count = int(len(area))
    a = np.argmax(p[::2].reshape(count, -1), axis=1)
    inside = masks[::2].reshape(count, -1)[np.arange(count), a]
    accepted = pred.any((1, 2))
    return dict(
        positive_windows=count,
        negative_windows=count,
        average_positive_dice=float(
            (2 * (pred & masks)[::2].sum((1, 2)) / area).mean()
        ),
        peak_in_mask=int(inside.sum()),
        accepted_peak_in_mask=int((inside & accepted[::2]).sum()),
        accepted_controls=int(accepted[1::2].sum()),
    )


@torch.inference_mode()
def evaluate(net, data, threshold=None):
    x, masks = data
    net.eval()
    p = torch.cat([net(batch).sigmoid() for batch in x.split(16)])
    p = F.interpolate(p, scale_factor=2, mode="bilinear", align_corners=False)[
        :, 0
    ].numpy()
    if threshold is None:
        best = -float("inf")
        for t in np.arange(0.20, 1.0, 0.05):
            stats = inspect(p, masks, t)
            score = (
                stats["average_positive_dice"]
                + (stats["accepted_peak_in_mask"] - stats["accepted_controls"])
                / stats["positive_windows"]
            )
            if score > best:
                best, threshold = score, round(float(t), 3)
    return dict(
        threshold=threshold,
        all_views=inspect(p, masks, threshold),
        context3=inspect(
            p.reshape(-1, 4, 96, 128)[:, :2].reshape(-1, 96, 128),
            masks.reshape(-1, 4, 96, 128)[:, :2].reshape(-1, 96, 128),
            threshold,
        ),
        detail=inspect(
            p.reshape(-1, 4, 96, 128)[:, 2:].reshape(-1, 96, 128),
            masks.reshape(-1, 4, 96, 128)[:, 2:].reshape(-1, 96, 128),
            threshold,
        ),
    )


def masked_latent_loss(x, student, teacher, predictor):
    # Mask spatial blocks of 36×48 native pixels before the first convolution.
    hidden = (torch.rand(len(x), 1, 8, 8) < 0.40).float()
    corrupted = x.masked_fill(F.interpolate(hidden, size=x.shape[-2:]).bool(), 0.0)
    with torch.no_grad():
        target = teacher(x)[1]
    predicted = predictor(student(corrupted)[1])
    hidden = F.interpolate(hidden, size=target.shape[-2:])[:, 0]
    return (
        (1.0 - F.cosine_similarity(target, predicted, dim=1)) * hidden
    ).sum() / hidden.sum().clamp_min(1)


def supervised_loss(logits, masks):
    truth = F.avg_pool2d(masks, 2)
    ce = F.binary_cross_entropy_with_logits(logits, truth, pos_weight=torch.tensor(5.0))
    prob = logits.sigmoid()
    dice = 1.0 - (
        (2 * (prob * truth).sum((2, 3)) + 1) / ((prob + truth).sum((2, 3)) + 1)
    )
    return 2 * ce + dice.mean()


def run(args):
    start = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    data = training_data(args.data, "train")
    val = val_data(training_data(args.data, "validation"))
    loaded = time.perf_counter()
    net = Heatmap().to(memory_format=torch.channels_last)
    predictor = nn.Sequential(block(32, 32), nn.Conv2d(32, 32, 1)).to(
        memory_format=torch.channels_last
    )
    teacher = copy.deepcopy(net.encoder).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(
        [*net.parameters(), *predictor.parameters()], lr=0.003
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=0.0004
    )
    stats = dict(
        epochs=args.epochs,
        seed=args.seed,
        n_train_views=len(data),
        encoded_parameters=sum(p.numel() for p in net.parameters()),
        seconds_loading=loaded - start,
        logs=[],
        evaluation="One off-center native 384x288 crop and one mask-empty crop per view. "
        "Metrics evaluated at 3-pixel pitch. Peak means global maximum inside mask. "
        "Accepted means any pixel at or above validation-calibrated threshold. "
        "Controls are empty of the annotated target and may contain unrelated defects.",
    )
    print("Loaded", len(data), round(loaded - start, 1), flush=True)
    args.weights.parent.mkdir(exist_ok=True, parents=True)
    args.metrics.parent.mkdir(exist_ok=True, parents=True)
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        net.train()
        indices = rng.permutation(len(data))
        totals = np.zeros(2)
        for i in range(0, len(indices), 16):
            crops = [
                window(data[k], rng, rng.random() > 0.25) for k in indices[i : i + 16]
            ]
            x, y = map(np.stack, zip(*crops))
            x = encode_input(x)
            y = torch.as_tensor(y, dtype=torch.float32).unsqueeze(1) / 255
            optimizer.zero_grad(set_to_none=True)
            latent = masked_latent_loss(x, net.encoder, teacher, predictor)
            dense = supervised_loss(net(x), y)
            (dense + 0.2 * latent).backward()
            optimizer.step()
            with torch.no_grad():
                for tp, sp in zip(teacher.parameters(), net.encoder.parameters()):
                    tp.lerp_(sp, 0.02)
                for t, s in zip(teacher.buffers(), net.encoder.buffers()):
                    t.copy_(s)
            totals += len(x) * np.array([dense.item(), latent.item()])
        schedule.step()
        metrics = evaluate(net, val)
        s = metrics["all_views"]
        score = (
            s["average_positive_dice"]
            + (s["accepted_peak_in_mask"] - s["accepted_controls"])
            / s["positive_windows"]
        )
        entry = dict(
            epoch=epoch,
            dense_loss=totals[0] / len(data),
            latent_loss=totals[1] / len(data),
            seconds=time.perf_counter() - loaded,
            validation=metrics,
        )
        stats["logs"].append(entry)
        if score > best:
            best = score
            stats["best_epoch"] = epoch
            stats["validation"] = metrics
            tmp = args.weights.with_suffix(".tmp")
            torch.save(
                dict(model=net.state_dict(), threshold=metrics["threshold"]), tmp
            )
            tmp.replace(args.weights)
        args.metrics.write_text(json.dumps(stats, indent=2))
        print(
            epoch,
            np.round(totals / len(data), 3),
            round(entry["seconds"], 2),
            metrics["threshold"],
            s,
            flush=True,
        )
    stats["seconds_training_and_validation"] = time.perf_counter() - loaded
    args.metrics.write_text(json.dumps(stats, indent=2))


def native_evaluation(args):
    """Evaluate once at detector resolution using the shared two-model protocol."""
    from .window_eval import evaluate as evaluate_native

    cv2.setNumThreads(1)
    stats = json.loads(args.metrics.read_text()) if args.metrics.exists() else {}
    # Retain only pre-evaluation information on repeated --eval-only runs.
    summary = {
        key: stats[key]
        for key in (
            "seed",
            "epochs",
            "logs",
            "seconds_loading",
            "seconds_training_and_validation",
            "best_epoch",
            "encoded_parameters",
            "n_train_views",
        )
        if key in stats
    }
    summary.update(
        parameters=sum(p.numel() for p in Heatmap().parameters()),
        selected_epoch=summary.get("best_epoch"),
        train_frames=summary.get("n_train_views"),
        total_seconds=summary.get("seconds_loading", 0)
        + summary.get("seconds_training_and_validation", 0),
        training="Masked latent cosine loss weighted by 0.2, EMA teacher momentum 0.98, "
        "and supervised Dice plus pixel cross-entropy. EMA applies to trainable parameters. "
        "Batch normalization buffers follow the context network.",
        selection="Per-epoch scores in logs use 3-pixel pitch on shifted native 384x288 windows, "
        "with one foreground and one mask-empty window per validation image. "
        "Select epoch and segmentation threshold by mean positive Dice plus the rate "
        "of correct accepted peaks minus the rate of accepted background windows. "
        "Validation and test summaries below use the full native pixel grid.",
    )
    detector = JEPADetector(args.weights, threads=1)
    evaluate_native(detector, args.data, args.weights, args.metrics, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, default=Path("jepa_metrics.json"))
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--seed", type=int, default=5123)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--eval-only", action="store_true")
    cli = parser.parse_args()
    if not cli.eval_only:
        if cli.epochs <= 0:
            parser.error("--epochs must be positive")
        run(cli)
    native_evaluation(cli)
