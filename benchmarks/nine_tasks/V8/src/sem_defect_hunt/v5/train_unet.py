"""Reproduce the detector using real SEM crop windows from the grouped CSV.

python -m sem_defect_hunt.v5.train_unet --data /path/containing/zip_and_csv
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .vision import TinyUNet, UNetDetector, encode, to_tensor
from .window_eval import evaluate, images, load_rows


def load_set(data, rows, split):
    frames = []
    for row, scale, img, mask in images(data, rows, split):
        y = cv2.resize(mask, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        frames.append((encode(img), y, cv2.boundingRect(y)))
    return frames


def windows(train, ids, rng, side=80):
    """Uniform offset of a random target-mask pixel or a mask-free background."""
    xbatch, ybatch = [], []
    for idx in ids:
        im, mask, (x, y, w, h) = train[idx]
        H, W = mask.shape
        if rng.random() < 0.2:
            for _ in range(24):
                col = rng.integers(0, W - side + 1)
                line = rng.integers(0, H - side + 1)
                if not np.any(mask[line : line + side, col : col + side]):
                    break
        else:
            py, px = np.nonzero(mask[y : y + h, x : x + w])
            i = rng.integers(len(py))
            col = min(W - side, max(0, x + px[i] - rng.integers(side)))
            line = min(H - side, max(0, y + py[i] - rng.integers(side)))
        xbatch.append(im[:, line : line + side, col : col + side])
        ybatch.append(mask[line : line + side, col : col + side])
    return to_tensor(np.stack(xbatch)), torch.from_numpy(
        np.stack(ybatch)[:, None]
    ).float().div_(255)


def loss_fn(z, y):
    p = z.sigmoid()
    loss = F.binary_cross_entropy_with_logits(z, y, reduction="none")
    focal = (loss * (1 + 3 * y) * (0.1 + (y - p).square())).mean()
    dice = 1 - (2 * (y * p).sum() + 1) / (y.sum() + p.sum() + 1)
    return 4 * focal + dice


@torch.inference_mode()
def validate(net, val):
    net.eval()
    thresholds = np.arange(0.1, 1.0, 0.05)
    # Averaged per-image Dice over pooled target maps for model selection.
    dice = []
    for start in range(0, len(val), 8):
        sub = val[start : start + 8]
        x = to_tensor(np.stack([i[0] for i in sub]))
        prob = net(x).sigmoid().numpy()[:, 0].reshape(len(sub), -1)
        y = np.stack([i[1] for i in sub]).reshape(len(sub), -1) >= 128
        d = []
        for p, t in zip(prob, y):
            hist = np.bincount((p * 100).astype(int), minlength=101)[::-1].cumsum()[
                ::-1
            ]
            tp = np.bincount((p[t] * 100).astype(int), minlength=101)[::-1].cumsum()[
                ::-1
            ]
            ix = np.rint(thresholds * 100).astype(int)
            d.append(2 * tp[ix] / np.maximum(1, hist[ix] + t.sum()))
        dice.extend(d)
    scores = np.mean(dice, axis=0)
    j = scores.argmax()
    return float(scores[j]), round(float(thresholds[j]), 2)


def train_model(args, rows):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    net = TinyUNet().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    t = time.perf_counter()
    train = load_set(args.data, rows, "train")
    val = load_set(args.data, rows, "validation")
    load_s = time.perf_counter() - t
    print("loaded", len(train), len(val), "in", round(load_s, 2), flush=True)
    best, history, selected = -1, [], None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.0003)
    for epoch in range(1, args.epochs + 1):
        net.train()
        start = time.perf_counter()
        ids = rng.permutation(len(train))
        losses = []
        for i in range(0, len(train), 16):
            x, y = windows(train, ids[i : i + 16], rng)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        score, threshold = validate(net, val)
        if score > best:
            best = score
            selected = epoch
            tmp = args.model.with_suffix(".tmp")
            torch.save(
                dict(state=net.state_dict(), threshold=threshold, epoch=epoch), tmp
            )
            tmp.replace(args.model)
        line = dict(
            epoch=epoch,
            loss=round(float(np.mean(losses)), 5),
            val_pooled_dice=round(score, 5),
            threshold=threshold,
            seconds=round(time.perf_counter() - start, 3),
        )
        print(line, flush=True)
        history.append(line)
    return dict(
        seed=args.seed,
        selected_epoch=selected,
        epochs=args.epochs,
        train_frames=len(train),
        load_seconds=load_s,
        total_seconds=time.perf_counter() - t,
        history=history,
        parameters=sum(p.numel() for p in net.parameters()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=505)
    parser.add_argument(
        "--model", type=Path, default=Path(__file__).with_name("weights") / "unet.pt"
    )
    parser.add_argument("--metrics", type=Path, default=Path("unet_metrics.json"))
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.data)
    if not args.eval_only:
        summary = train_model(args, rows)
        args.metrics.write_text(json.dumps(summary, indent=2))
    else:
        summary = json.loads(args.metrics.read_text()) if args.metrics.exists() else {}
    summary["model_selection"] = (
        "Quarter-resolution mean and peak channels. Selected epoch and "
        "segmentation cutoff on validation pooled Dice."
    )
    evaluate(UNetDetector(args.model), args.data, args.model, args.metrics, summary)


if __name__ == "__main__":
    main()
