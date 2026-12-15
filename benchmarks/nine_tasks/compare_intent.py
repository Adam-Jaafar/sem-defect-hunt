"""Evaluate exact two-view policies on identical fields, including a conservative classical check."""

from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import cache, ensemble, summary
from intent_scores import MODES, SEEDS, SPLITS
from readout import measure
from scenes import KIND, MEAS, SCALE, TASKS, TOL

ORIG = "Original JEPA"
BASE = "U-Net guide"
PRE = "Pretrained guide"
DIRECT = "Direct"
INTENT = "Intent"
SADL = "Intent + SADL"
CHECK = " + check"
PRIMARY = [ORIG, BASE, PRE, DIRECT, INTENT, SADL, BASE + CHECK, SADL + CHECK]
LABELS = dict(zip(MODES, [DIRECT, INTENT, SADL]))


def choose(preview, detail, nviews=2):
    if nviews not in (1, 2):
        raise ValueError(nviews)
    order = np.argsort(-np.asarray(preview).reshape(-1, 4), axis=1, kind="stable")[:, :nviews]
    scores = np.take_along_axis(detail.reshape(-1, 4), order, axis=1)
    best = order[np.arange(len(order)), scores.argmax(1)]
    return order, best, scores.max(1)


def retrieve(s):
    scores = {}
    for m, label in LABELS.items():
        for seed in SEEDS:
            with np.load(f"work/{m}_{seed}_scores.npz") as file:
                scores[f"{label}/{seed}"] = file[s]
        scores[label] = np.stack([scores[f"{label}/{seed}"] for seed in SEEDS]).mean(0)
    return scores


def evaluate(splits=SPLITS, nviews=2):
    cutoffs = {}
    rows = []
    assert splits[0] == "nullval"
    for s in splits:
        if s in ("composite", "control") and not Path(f"work/{s}.npz").is_file():
            continue
        with np.load(f"work/{s}.npz") as f:
            hi, ks, tgt, seed, truth, masks = [
                f[k] for k in ("hi", "kind", "target", "seed", "truth", "mask")
            ]
        assert (ks.reshape(-1, 4) == ks[::4, None]).all()
        alt = np.cumsum(ks == 7) - 1
        detail = {tag: ensemble(s, tag) for tag in ("base", "pre")}
        classical = cache(s, "cv")["main_score"]
        previews = {
            ORIG: cache(s, "nav")["guide_score"],
            BASE: detail["base"]["guide_score"],
            PRE: detail["pre"]["guide_score"],
            **retrieve(s),
        }
        memo = {}
        if s == "nullval":
            for kind in range(8):
                c = classical.reshape(-1, 4)[ks[::4] == kind].max(1)
                assert len(c) == 64
                cutoffs["cv", kind] = np.sort(c)[60]
        for name, sc in previews.items():
            det = "base" if name == BASE else "pre"
            z = detail[det]
            order, pick, score = choose(sc, z["main_score"], nviews)
            if s == "nullval":
                for kind in range(8):
                    cutoffs[name, kind] = np.sort(score[ks[::4] == kind])[60]
                continue
            for i, tile in enumerate(pick):
                idx = i * 4 + tile
                k = ks[idx]
                if (det, idx) not in memo:
                    second = z["second"][alt[idx]] if k == 7 else None
                    memo[det, idx] = measure(hi[idx], z["main"][idx], k, False, second)
                x, y, val, mask = memo[det, idx]
                cut = cutoffs[name, k]
                gate = score[i] > cut
                # Only the chosen, already acquired tile is inspected by the extra check.
                check = classical[idx] > cutoffs["cv", k]
                target = tgt[idx]
                tix = i * 4 + max(target, 0)
                found = tile == target
                tx, ty, tv = truth[tix] if target >= 0 else (np.nan,) * 3
                err = np.hypot(x - tx, y - ty) * SCALE[k] if found else np.nan
                dice = (
                    2
                    * (mask & masks[tix].astype(bool)).sum()
                    / max(1, mask.sum() + masks[tix].sum())
                    if found
                    else 0.0
                )
                for j in np.where(np.asarray(KIND) == k)[0]:
                    meas = j in MEAS
                    rel = abs(val - tv) / tv if meas and found else np.nan
                    ok = found and (rel if meas else err) <= TOL[j]
                    for checked in (False, True) if name in (BASE, SADL) else (False,):
                        alarm = gate and (not checked or check)
                        rows.append(
                            {
                                "split": s,
                                "task": j + 1,
                                "name": TASKS[j],
                                "kind": k,
                                "seed": seed[idx],
                                "scene": i,
                                "method": name + (CHECK if checked else ""),
                                "order": "-".join(str(v + 1) for v in order[i]),
                                "tile": tile + 1,
                                "target_tile": target + 1,
                                "visited": int(target in order[i]),
                                "first": int(target == order[i, 0]),
                                "correct_tile": int(found),
                                "alarm": int(alarm),
                                "score": score[i],
                                "cut": cut,
                                "cv_score": classical[idx],
                                "cv_cut": cutoffs["cv", k],
                                "x": x,
                                "y": y,
                                "true_x": tx,
                                "true_y": ty,
                                "loc_um": err,
                                "value": val if meas else np.nan,
                                "truth": tv if meas else np.nan,
                                "rel_pct": rel * 100,
                                "within": int(ok),
                                "success": int(ok and alarm),
                                "dice": dice,
                                "scans": 1 + nviews + int(k == 7),
                                "actions": 1 + nviews + int(k == 7),
                                "sim_s": (1 + nviews + int(k == 7)) * 1.3667676243889728,
                            }
                        )
        print(s, len(rows), "decisions", flush=True)
    return pd.DataFrame(rows)


def paired(df):
    a = df[df.split == "composite"]
    z = df[df.split == "control"]
    pairs = a.merge(
        z[["method", "seed", "task", "alarm"]],
        on=["method", "seed", "task"],
        suffixes=("", "_control"),
        validate="1:1",
    )
    pairs["pair_pass"] = pairs.success * (1 - pairs.alarm_control)
    return pairs


def intervals(df):
    rng = np.random.default_rng(125)
    out = []
    for s in ("fresh", "rough", "test", "stress"):
        sub = df[df.split == s]
        if sub.empty:
            continue
        data = sub.groupby(["kind", "seed", "method"]).success.sum().unstack()
        for a, b in [
            (SADL, ORIG),
            (INTENT, ORIG),
            (SADL, INTENT),
            (INTENT, DIRECT),
            (SADL, BASE),
            (SADL, PRE),
            (SADL + CHECK, SADL),
        ]:
            v = (data[a] - data[b]).to_numpy().reshape(8, -1)
            samples = (
                sum(row[rng.integers(0, len(row), (4000, len(row)))].mean(1) for row in v) * 100 / 9
            )
            out.append([s, a, b, v.mean(1).sum() * 100 / 9, *np.percentile(samples, [2.5, 97.5])])
    return pd.DataFrame(out, columns=["split", "a", "b", "delta_pp", "lo95", "hi95"])


def audit(df, nviews=2):
    ids = set()
    for s in (
        "train",
        "self",
        "dev",
        "nullval",
        "test",
        "stress",
        "blank",
        "fresh",
        "rough",
        "composite",
    ):
        if not Path(f"work/{s}.npz").exists():
            continue
        seeds = set(np.load(f"work/{s}.npz")["seed"])
        assert not ids.intersection(seeds)
        ids.update(seeds)
    assert not df.duplicated(["method", "split", "seed", "task"]).any()
    assert (df.success == df.within * df.alarm).all()
    assert (df.correct_tile <= df.visited).all() and (df.success <= df.correct_tile).all()
    assert (df.scans == 1 + nviews + (df.task == 9).astype(int)).all()
    assert all(str(t) in o.split("-") for t, o in zip(df.tile, df.order))
    assert (df[df.target_tile == 0].success == 0).all()
    for m in (BASE, SADL):
        a = df[df.method == m]
        b = df[df.method == m + CHECK]
        assert (a.tile.values == b.tile.values).all()
        assert (b.alarm.values == a.alarm.values * (a.cv_score.values > a.cv_cut.values)).all()
    old = Path("results/trials.csv")
    if old.exists() and nviews == 2:
        base = pd.read_csv(old)
        keys = ["split", "seed", "task"]
        for a, b in [(ORIG, "JEPA navigation"), (BASE, BASE), (PRE, PRE)]:
            j = base[base.method == b].merge(df[df.method == a], on=keys, validate="1:1")
            assert len(j) == len(base[base.method == b])
            for col in ["order", "tile", "success", "alarm"]:
                assert (j[col + "_x"] == j[col + "_y"]).all(), (a, col)
    print("Checked", len(df), "rows", flush=True)


if __name__ == "__main__":
    Path("results").mkdir(exist_ok=True)
    df = evaluate()
    audit(df)
    df.to_csv("results/revised.csv", index=False, float_format="%.9g")
    p = paired(df)
    if len(p):
        p.to_csv("results/paired_controls.csv", index=False, float_format="%.9g")
    summary(df).to_csv("results/by_task.csv", index=False, float_format="%.9g")
    intervals(df).to_csv("results/intervals.csv", index=False, float_format="%.9g")
    print(df.groupby(["method", "split"]).success.mean().unstack().round(4).to_string())

    one = evaluate(("nullval", "fresh", "rough", "blank", "composite", "control"), nviews=1)
    audit(one, 1)
    one.to_csv("results/one_zoom.csv", index=False, float_format="%.9g")
