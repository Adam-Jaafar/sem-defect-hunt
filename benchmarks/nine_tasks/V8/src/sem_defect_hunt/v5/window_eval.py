"""Shared deterministic off-center windows for the learned SEM detectors."""

import csv
import hashlib
import json
import time
import zipfile
import zlib

import cv2
import numpy as np
import torch


def paired_windows(image, mask, filename):
    """Return (image, mask) pairs for a positive and a mask-empty crop.

    The filename is only an evaluation key, taken directly from the split CSV
    image column. Models never receive this value or the mask. Coordinates
    are multiples of three to preserve the box-filtering phase during training.
    """
    if image.shape != (768, 1024) or mask.shape != image.shape:
        raise ValueError("Expected registered 1024×768 detector and mask")
    rng = np.random.default_rng(zlib.crc32(filename.encode()))
    reduced = cv2.resize(
        (mask[:, :1023] > 0).astype(np.uint8) * 255,
        (341, 256),
        interpolation=cv2.INTER_AREA,
    )
    ys, xs = np.nonzero(reduced >= 128)
    idx = rng.integers(len(xs))
    y = int(np.clip(ys[idx] - rng.integers(10, 96 - 10), 0, 256 - 96))
    x = int(np.clip(xs[idx] - rng.integers(10, 128 - 10), 0, 341 - 128))

    def pair(x, y):
        rect = np.s_[3 * y : 3 * y + 288, 3 * x : 3 * x + 384]
        return image[rect], mask[rect]

    positive = pair(x, y)
    for _ in range(500):
        y = rng.integers(256 - 96 + 1)
        x = rng.integers(341 - 128 + 1)
        negative = pair(x, y)
        if not negative[1].any():
            return [positive, negative]
    raise RuntimeError("Cannot locate a mask-empty window")


def load_rows(folder):
    with (folder / "SEM_Seed_Splits.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    seeds = {}
    for row in rows:
        key = row["specimen_seed"]
        if seeds.setdefault(key, row["split"]) != row["split"]:
            raise ValueError("Specimen seed crosses split boundary")
    return rows


def images(data, rows, split):
    with zipfile.ZipFile(data / "SEM_Defect_Hunt_500_Targets.zip") as z:
        for row in rows:
            if row["split"] != split:
                continue
            for scale in ("context3", "detail"):
                img, mask = (
                    cv2.imdecode(
                        np.frombuffer(z.read(row[scale + "_" + name]), np.uint8),
                        cv2.IMREAD_GRAYSCALE,
                    )
                    for name in ("image", "mask")
                )
                yield row, scale, img, mask


def measure(detector, image, mask):
    t0 = time.perf_counter()
    scores = detector.predict(image)
    elapsed = time.perf_counter() - t0
    y = mask > 0
    p = scores >= detector.threshold
    tp = int(np.count_nonzero(y & p))
    n, m = int(y.sum()), int(p.sum())
    peak = np.unravel_index(scores.argmax(), scores.shape)
    result = dict(
        peak=float(scores[peak]),
        argmax_hit=bool(y[peak]),
        x=int(peak[1]),
        y=int(peak[0]),
        predicted_pixels=m,
        mask_pixels=n,
        intersection=tp,
        inference_ms=elapsed * 1000,
        positive_fraction=m / y.size,
    )
    if n:
        result.update(dice=2 * tp / (n + m), iou=tp / (n + m - tp))
    return result


def summarize(lines, cutoff, peak_cutoff):
    assert lines

    def mean(key):
        return float(np.mean([v[key] for v in lines]))

    def count(s, hit=False):
        return sum(1 for v in lines if v["peak"] >= s and (not hit or v["argmax_hit"]))

    stats = dict(
        count=len(lines),
        median_inference_ms=float(np.median([x["inference_ms"] for x in lines])),
        mean_inference_ms=mean("inference_ms"),
        above_threshold=count(cutoff),
        above_peak_threshold=count(peak_cutoff),
        mean_positive_fraction=mean("positive_fraction"),
    )
    if all(v["mask_pixels"] > 0 for v in lines):
        stats.update(
            mean_dice=mean("dice"),
            mean_iou=mean("iou"),
            argmax_hits=sum(v["argmax_hit"] for v in lines),
            hits_above_threshold=count(cutoff, True),
            hits_above_peak_threshold=count(peak_cutoff, True),
        )
    else:
        assert all(not v["mask_pixels"] for v in lines)
    return stats


def calibrate(rows, cutoff):
    """Validation-only cutoff for localized positives versus mask-free windows.

    Keep the logit-map segmentation threshold fixed. A separate, more restrictive
    threshold can be used to reject weak proposals using the global peak alone.
    """
    pos = [x for x in rows if x["window"] == "positive"]
    neg = [x for x in rows if x["window"] == "background"]
    assert len(pos) == len(neg) and len(pos) > 0

    def utility(t):
        return sum(r["argmax_hit"] and r["peak"] >= t for r in pos) + sum(
            r["peak"] < t for r in neg
        )

    candidates = sorted(set([cutoff] + [x["peak"] for x in pos if x["peak"] >= cutoff]))
    return float(max(candidates, key=utility))


def evaluate(detector, folder, weights, metrics, summary):
    """Freeze the model before scoring unseen specimens. No crops cross splits."""
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = load_rows(folder)
    cutoff = detector.threshold
    summary.update(
        segmentation_threshold=cutoff,
        eval_threads=1,
        protocol=(
            "Real native detector images. "
            "Dice and IoU computed on the original mask grid at a fixed threshold. "
            "Only the marked target defines foreground. Background means no annotated pixels. "
            "A hit requires the highest scoring pixel to fall inside the mask. "
            "Model and segmentation cutoff chosen on validation data. "
            "Separate peak cutoff chosen on validation crops using correctly localized "
            "positive windows plus rejected mask-free windows, with ties going to the lower cutoff."
        ),
    )
    output = []
    for split in ("validation", "test"):
        rec = []
        for row, scale, img, mask in images(folder, rows, split):
            filename = row[scale + "_image"]
            crops = paired_windows(img, mask, filename)
            for kind, (frame, label) in zip(
                ("full", "positive", "background"), [(img, mask), *crops], strict=True
            ):
                assert bool(np.count_nonzero(label)) == (kind != "background")
                rec.append(
                    dict(
                        target_id=row["target_id"],
                        split=split,
                        label=row["reveal_label"],
                        scale=scale,
                        window=kind,
                        duplicate_mask_in_train=int(
                            row[scale + "_identical_masks_in_other_train_images"]
                        )
                        > 0,
                        **measure(detector, frame, label),
                    )
                )
        if split == "validation":
            peak_cutoff = calibrate(rec, cutoff)
            summary["peak_threshold"] = peak_cutoff
            detector.peak_threshold = peak_cutoff
            obj = torch.load(weights, map_location="cpu", weights_only=True)
            if obj.get("peak_threshold") != peak_cutoff:
                obj["peak_threshold"] = peak_cutoff
                tmp = weights.with_suffix(".tmp")
                torch.save(obj, tmp)
                tmp.replace(weights)

        def stats(which):
            return summarize(which, cutoff, peak_cutoff)

        split_stats = {}
        for kind in ("full", "positive", "background"):
            group = [v for v in rec if v["window"] == kind]
            split_stats[kind] = stats(group)
            split_stats[kind]["by_scale"] = {
                scale: stats([v for v in group if v["scale"] == scale])
                for scale in ("context3", "detail")
            }
            split_stats[kind]["by_label"] = {
                name: stats([v for v in group if v["label"] == name])
                for name in sorted({v["label"] for v in group})
            }
            unique = [v for v in group if not v["duplicate_mask_in_train"]]
            if unique:
                split_stats[kind]["unique_mask_vs_train"] = stats(unique)
            print(split, kind, stats(group), flush=True)
        summary[split] = split_stats
        output.extend(rec)
    summary["sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    with metrics.with_name(metrics.stem + "_frames.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    metrics.write_text(json.dumps(summary, indent=2))
