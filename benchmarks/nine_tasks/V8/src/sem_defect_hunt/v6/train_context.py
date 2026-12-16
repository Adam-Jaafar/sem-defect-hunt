"""Train and audit sandbox context routing on reviewed, native SEM crops.

Example: python -m sem_defect_hunt.v6.train_context --data v3/survey/out --out v6/context

Requires scikit-learn for training only. Uses the two original ZIPs in place.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import cv2
import numpy as np

from .context import CLASSES, WEIGHTS, ContextModel, canonical, features


def selected(data):
    """Preserve registered fresh splits. Never fit on reserved seed 41."""
    with zipfile.ZipFile(data / "SEM_Training_Data.zip") as z:
        with (data / "SEM_Crop_Index.csv").open(encoding="utf-8-sig") as file:
            for r in csv.DictReader(file):
                if r["split"] not in ("train", "validation"):
                    continue
                if r["use"] not in ("location", "measure", "context"):
                    continue
                yield r, "fresh_" + r["split"], r["file"], z.read("SEM_Training_Data/"+r["file"])
    with zipfile.ZipFile(data / "SEM_Archive_Supplement.zip") as z:
        name = "SEM_Archive_Supplement/"
        file = io.StringIO(z.read(name+"crops.csv").decode("utf-8-sig"))
        for r in csv.DictReader(file):
            if r["use"] != "context" or r["sample"] == "mems":
                continue
            if r["seed"] not in ("731", "41", "563"):
                raise ValueError("Unexpected archive seed")
            cohort = "archive_train" if r["seed"] == "731" else "archive_holdout"
            yield r, cohort, r["path"], z.read(name+r["path"])


def collect(data):
    seen = {}
    groups = {}
    records, inputs = [], []
    duplicates = Counter()
    for row, cohort, path, data_bytes in selected(data):
        split = "train" if cohort.endswith("train") else cohort
        if groups.setdefault(row["seed"], split) != split:
            raise ValueError("Seed overlap")
        if row["defect_truth"] != "unknown":
            raise ValueError("Only structural labels are allowed")
        # This reads the most significant eight bits of a 16-bit detector PNG.
        a = cv2.imdecode(np.frombuffer(data_bytes, np.uint8), cv2.IMREAD_UNCHANGED)
        if a.dtype == np.uint16:
            a = (a >> 8).astype(np.uint8)
        a = canonical(a)
        if a is None:
            raise ValueError("Unexpected crop dimensions")
        digest = hashlib.sha256(a.tobytes()).hexdigest()
        if digest in seen:
            if split != seen[digest]:
                raise ValueError("Canonical input repeats across splits")
            duplicates[cohort] += 1
            continue
        seen[digest] = split
        y = "array" if row["label"] == "tilt" else row["label"]
        if y not in CLASSES:
            raise ValueError("Unexpected structure")
        records.append(dict(path=path, cohort=cohort, split=split, sample=row["sample"],
                            seed=row["seed"], frame=row["frame"], mag=row["mag"], label=y,
                            input_sha256=digest, pixel_sd=float(a.std())))
        inputs.append(features(a))
    return records, np.stack(inputs), dict(duplicates)


def train(x, y, path):
    from sklearn.ensemble import ExtraTreesClassifier
    from scipy.spatial.distance import cdist
    import sklearn

    estimator = ExtraTreesClassifier(
        n_estimators=128, class_weight="balanced", min_samples_leaf=2,
        max_depth=12, random_state=611, n_jobs=1)
    estimator.fit(x, y)
    if list(estimator.classes_) != list(range(len(CLASSES))):
        raise ValueError("All five context labels are required")
    mean = x.mean(axis=0)
    spread = np.maximum(.0001, x.std(axis=0))
    support = (x-mean)/spread
    distance2 = cdist(support, support, metric="sqeuclidean")
    np.fill_diagonal(distance2, np.inf)
    # Limit extrapolation by the high end of leave-one-out neighborhood distances.
    radius2 = 1.5 * np.quantile(distance2.min(axis=1), .99)
    roots, left, right, cutoffs, splits, votes = [], [], [], [], [], []
    offset = 0
    for tree in estimator.estimators_:
        t = tree.tree_
        roots.append(offset)
        for link, saved in [(t.children_left, left), (t.children_right, right)]:
            saved.extend(offset + np.where(link < 0, np.arange(t.node_count), link))
        cutoffs.extend(t.threshold)
        splits.extend(t.feature)
        v = t.value[:, 0]
        votes.extend(v / v.sum(axis=1, keepdims=True))
        offset += t.node_count
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, classes=CLASSES, represented=CLASSES, roots=np.int32(roots),
                        left=np.int32(left), right=np.int32(right), cutoff=np.float64(cutoffs),
                        split=np.int16(splits), votes=np.float32(votes), support=support,
                        mean=mean, spread=spread, radius2=np.float64(radius2))
    return estimator, sklearn.__version__


def summarize(rows, majority):
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    accepted = np.zeros_like(cm)
    for r in rows:
        i = CLASSES.index(r["label"])
        j = CLASSES.index(r["prediction"])
        cm[i, j] += 1
        if r["use"]:
            accepted[i, j] += 1
    n = len(rows)
    support = cm.sum(axis=1)
    return dict(
        crops=n, frames=len({r["frame"] for r in rows}),
        seeds=sorted({r["seed"] for r in rows}),
        confusion=cm.tolist(), support=support.tolist(),
        accuracy=float(np.trace(cm)/n),
        balanced_accuracy=float(np.mean(np.diag(cm)[support>0] / support[support>0])),
        training_majority=majority, training_majority_accuracy=float(support[CLASSES.index(majority)]/n),
        cohort_majority_accuracy=float(max(support)/n),
        nonneutral_crops=int(accepted.sum()), coverage=float(accepted.sum()/n),
        conditional_accuracy=float(np.trace(accepted)/accepted.sum()) if accepted.sum() else None,
        nonneutral_confusion=accepted.tolist())


def run(data, out, weights):
    cv2.setNumThreads(1)
    start = time.perf_counter()
    rows, x, skipped = collect(data)
    loaded = time.perf_counter()
    y = np.array([CLASSES.index(r["label"]) for r in rows])
    train_idx = np.array([r["split"] == "train" for r in rows])
    majority = CLASSES[int(np.bincount(y[train_idx]).argmax())]
    estimator, version = train(x[train_idx], y[train_idx], weights)
    trained = time.perf_counter()
    detector = ContextModel(weights)
    expected = estimator.predict_proba(x)
    for i, r in enumerate(rows):
        p, use, distance2 = detector._decision(x[i])
        if not np.allclose(p, expected[i], atol=3e-6):
            raise RuntimeError("Serialized forest prediction mismatch")
        r.update(prediction=CLASSES[int(p.argmax())], use=use and r["pixel_sd"]>=2.,
                 nearest_squared=distance2, **dict(zip(CLASSES, map(float,p))))
    complete = time.perf_counter()
    report = dict(
        classes=CLASSES, order="Confusion rows are true structures. Columns are predicted structures.",
        scope=("Reviewed detector crops from the unscored SEM sandbox. Labels identify structures only. "
               "Tilt patches are array contexts. They do not prove a sidewall angle. "
               "The particle group combines reviewed locations and outlines. No failure is certified."),
        selection=("Fresh preassigned train and validation groups. Added archive 731 to training. "
                   "Separate archive evaluation on seeds 41 and 563. Excluded review, reference, "
                   "point crops and out-of-scope MEMS electrodes. Matching layouts across seeds remain possible."),
        model=("128 balanced extremely randomized trees on 94 image features, depth at most 12. "
               "Raw argmax for accuracy. Neutral routing on low contrast, low votes or remote neighbors."),
        model_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), sklearn=version,
        inputs=int(x.shape[1]), duplicate_canonical_crops_removed=skipped,
        load_feature_s=loaded-start, fit_export_s=trained-loaded, verification_s=complete-trained,
        seed_counts=dict(Counter(r["seed"] for r in rows)))
    for split in ("train", "fresh_validation", "archive_holdout"):
        subset=[r for r in rows if r["split"]==split]
        report[split] = summarize(subset, majority)
    report["cohorts"] = {c:summarize([r for r in rows if r["cohort"]==c], majority)
                         for c in ("fresh_train","archive_train")}
    report["by_seed"] = {k:summarize([r for r in rows if r["seed"]==k], majority)
                         for k in sorted(report["seed_counts"])}
    out.mkdir(parents=True, exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(report, indent=2))
    with (out/"predictions.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ("train", "fresh_validation", "archive_holdout"):
        print(name, report[name])


def audit_native(data, out, weights):
    """Frozen check with 96x96 native centres, matching the searcher's crop.

    This retains the parent annotation as a context label. Some parent
    structures (particularly a large particle perimeter) can leave the crop.
    Do not count the two views as independent samples.
    """
    cv2.setNumThreads(1)
    model = ContextModel(weights)
    metrics = json.loads((out/"metrics.json").read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metrics["model_sha256"]:
        raise ValueError("Native audit must use the frozen model")
    train_digest = set()
    with (out/"predictions.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "train":
                train_digest.add(row["input_sha256"])
    rows = []
    seen = {}
    omitted = Counter()
    for r, cohort, path, raw in selected(data):
        if cohort.endswith("_train"):
            continue
        a = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        h,w = a.shape
        if min(h, w) < 96:
            omitted[cohort] += 1
            continue
        i,j = (h-96)//2, (w-96)//2
        a = a[i:i+96,j:j+96].copy()
        digest = hashlib.sha256(a.tobytes()).hexdigest()
        if digest in train_digest or digest in seen:
            raise ValueError("Unexpected repeat in native audit")
        seen[digest] = path
        start = time.perf_counter()
        votes, use = model.classify(a)
        elapsed = (time.perf_counter()-start)*1e3
        if not votes:
            raise ValueError("The crop is outside the classifier's input domain")
        y = "array" if r["label"] == "tilt" else r["label"]
        rows.append(dict(path=path, split=cohort, frame=r["frame"], seed=r["seed"], mag=r["mag"],
                         input_sha256=digest, label=y, prediction=max(votes, key=votes.get),
                         use=use, classify_ms=elapsed, **votes))
    results = dict(
        classes=CLASSES, model_sha256=metrics["model_sha256"],
        note=("Same frozen weights and same held-out parent annotations; centre 96x96 native "
              "windows may contain only a portion of the structure. Smaller parents excluded."),
        omitted_small_parents=dict(omitted),
        median_classify_ms=float(np.median([r["classify_ms"] for r in rows])),
        p95_classify_ms=float(np.percentile([r["classify_ms"] for r in rows], 95)))
    for split in ("fresh_validation", "archive_holdout"):
        subset = [r for r in rows if r["split"] == split]
        results[split] = summarize(subset, metrics["train"]["training_majority"])
    (out/"native96.json").write_text(json.dumps(results, indent=2))
    with (out/"native96.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit_overlap(data, out):
    """Hash and correlation checks against similarly acquired structure windows."""
    samples, cohorts = [], []
    with (out/"predictions.csv").open() as stream:
        known = {r["path"]:r["input_sha256"] for r in csv.DictReader(stream)}
    for _, cohort, path, raw in selected(data):
        if path not in known:
            continue
        a = canonical(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE))
        if hashlib.sha256(a.tobytes()).hexdigest() != known[path]:
            raise ValueError("Detector crop changed since fitting")
        samples.append(a)
        cohorts.append(cohort)
    if len(samples) != len(known):
        raise ValueError("Crop inventory mismatch")
    tr = np.array([c.endswith("_train") for c in cohorts])
    all_hashes = {known[k] for k in known}  # all inputs checked for uniqueness below
    if len(all_hashes) != len(samples):
        raise ValueError("Repeated canonical patch")
    report = dict(
        inputs=len(known), unique_sha256=len(all_hashes),
        description=("Maximum zero-shift Pearson correlation of each non-training crop "
                     "against any training crop. The 16x16 block means suppress detector noise. "
                     "These checks cannot exclude shared layout templates or translated duplicates."))
    for side in (96, 16):
        x = np.stack([cv2.resize(a, (side, side), interpolation=cv2.INTER_AREA)
                      for a in samples]).reshape(len(samples), -1).astype(np.float32)
        x -= x.mean(axis=1, keepdims=True)
        x /= np.maximum(1e-6, np.linalg.norm(x, axis=1, keepdims=True))
        best = (x[~tr] @ x[tr].T).max(axis=1)
        d = {}
        for cohort in ("fresh_validation", "archive_holdout"):
            values = best[np.array(cohorts)[~tr] == cohort]
            d[cohort] = dict(n=len(values), median=float(np.median(values)),
                             max=float(values.max()), above_0995=int((values>.995).sum()))
        report[str(side)] = d
    (out/"overlap.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not args.audit_only:
        run(args.data, args.out, args.weights)
    audit_native(args.data, args.out, args.weights)
    audit_overlap(args.data, args.out)
