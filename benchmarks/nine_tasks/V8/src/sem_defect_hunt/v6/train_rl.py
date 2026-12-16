"""Fit a finite-horizon Q policy on grouped native Virtual SEM fields.

The inference cache contains only image-based outcomes. Reference masks are
read separately for training rewards and policy evaluation. The environment
reuses detector responses to score different actions on the same pixels.
"""

import argparse
import csv
import hashlib
import json
import random
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ..v5.guided import rank
from ..v5.replay import HEIGHT, VIEWS, WIDTH, _read, manifest, plan
from ..v5.vision import UNetDetector
from .rl import ACTIONS, PEAK_BINS, PRIOR_BINS, decision_state, select

MODEL = Path(__file__).resolve().parents[1] / "v5" / "weights" / "unet.pt"
WEIGHTS = Path(__file__).with_name("weights") / "rl.json"
SEED = 50931
ARCHIVE = "SEM_Defect_Hunt_500_Targets.zip"
SPLITS = ("train", "validation", "test")


def cache_field(gray, tiles, detector):
    start = time.perf_counter()
    coarse = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    heat = detector.predict(coarse)
    _, priorities = rank(cv2.resize(heat, (gray.shape[1], gray.shape[0])), tiles)
    survey_ms = (time.perf_counter() - start) * 1000
    scores, peaks, times = [], [], []
    for x, y in tiles:
        start = time.perf_counter()
        z = detector.predict(gray[y : y + HEIGHT, x : x + WIDTH].copy())
        v, u = np.unravel_index(z.argmax(), z.shape)
        scores.append(float(z[v, u]))
        peaks.append([int(x + u), int(y + v)])
        times.append((time.perf_counter() - start) * 1000)
    return {
        "tiles": tiles,
        "priorities": priorities,
        "survey_ms": survey_ms,
        "scores": scores,
        "peaks": peaks,
        "times": times,
        "cut": detector.peak_threshold,
    }


def extract(data, out):
    cv2.setNumThreads(1)
    detector = UNetDetector(threads=1)
    fingerprint = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    with zipfile.ZipFile(data / ARCHIVE) as z:
        for split in SPLITS:
            rng = np.random.default_rng(SEED)
            aux = np.random.default_rng(SEED + 1)
            rows = manifest(data / "SEM_Seed_Splits.csv", split)
            destination = out / (split + "_observations.jsonl")
            tmp = destination.with_suffix(".tmp")
            with tmp.open("w") as stream:
                for i, row in enumerate(rows):
                    for view in VIEWS:
                        gray = _read(z, row[view + "_image"])
                        tiles, _ = plan(gray.shape, rng)
                        # A random corner, irrespective of its contents. Four
                        # overlapping views fully cover this smaller subfield.
                        left, top = (
                            int(aux.integers(2)) * 544,
                            int(aux.integers(2)) * 408,
                        )
                        corner = [(0, 0), (96, 0), (0, 72), (96, 72)]
                        aux.shuffle(corner)
                        if i == 0 and view == VIEWS[0]:
                            cache_field(gray, tiles[:1], detector)
                        for region, x, y, arr, grid in [
                            ("full", 0, 0, gray, tiles),
                            (
                                "corner",
                                left,
                                top,
                                gray[top : top + 360, left : left + 480],
                                corner,
                            ),
                        ]:
                            obs = cache_field(arr, grid, detector)
                            meta = {
                                "target": row["target_id"],
                                "seed": row["specimen_seed"],
                                "label": row["reveal_label"],
                                "view": view,
                                "region": region,
                                "mask": row[view + "_mask"],
                                "x": x,
                                "y": y,
                                "shape": arr.shape,
                                "model_sha256": fingerprint,
                            }
                            stream.write(
                                json.dumps([meta, obs], separators=(",", ":")) + "\n"
                            )
                    if (i + 1) % 25 == 0:
                        print(split, i + 1, "/", len(rows), flush=True)
            tmp.replace(destination)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode", choices=("cache", "fit", "sensitivity", "all"), default="all"
    )
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    return args


def main():
    args = arguments()
    if args.mode in ("cache", "all"):
        extract(args.data, args.out)
    if args.mode in ("fit", "all"):
        fit(args.data, args.out, args.weights)
    if args.mode in ("fit", "all", "sensitivity"):
        sensitivity(args.data, args.out, json.loads(args.weights.read_text()))


def observations(data, out, split):
    fingerprint = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    rows = manifest(data / "SEM_Seed_Splits.csv", split)
    expected = {
        (r["target_id"], v, region): r
        for r in rows
        for v in VIEWS
        for region in ("full", "corner")
    }
    with (out / (split + "_observations.jsonl")).open() as stream:
        for line in stream:
            meta, obs = json.loads(line)
            row = expected.pop((meta["target"], meta["view"], meta["region"]))
            if (
                row["specimen_seed"] != meta["seed"]
                or meta["model_sha256"] != fingerprint
                or meta["mask"] != row[meta["view"] + "_mask"]
            ):
                raise ValueError("Stale detector or seed cache")
            yield meta, obs
    if expected:
        raise ValueError("Missing observations")


def truth(z, meta, obs):
    mask = _read(z, meta["mask"])
    x, y = meta["x"], meta["y"]
    h, w = meta["shape"]
    mask = mask[y : y + h, x : x + w] > 0
    return (
        bool(mask.any()),
        [bool(mask[v, u]) for u, v in obs["peaks"]],
        [bool(mask[v : v + HEIGHT, u : u + WIDTH].any()) for u, v in obs["tiles"]],
    )


def terminal(hit, present, accepted):
    if accepted:
        return 1.0 if hit else -1.0
    return -0.25 if present else 1.0


def trajectories(items, out):
    """Log exploratory behavior and both terminal counterfactuals at each visit.

    No mask affects an action. A chosen stop is observable offline because
    scoring its selected pixel needs no additional acquisition.
    """
    rng = random.Random(SEED)
    columns = defaultdict(list)
    with (out / "training_returns.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "target_id",
                "view",
                "region",
                "rollout",
                "visited",
                "policy_actions",
                "accepted",
                "hit",
                "present",
                "terminal_reward",
                "return_at_0p03",
            ]
        )
        for meta, obs, (present, hits, _) in items:
            n = len(hits)
            for route in range(5):
                scores = [None] * n
                peaks = [None] * n
                prior = None
                path, moves = [], []
                for step in range(n + 1):
                    key, choices = decision_state(
                        obs["priorities"], scores, obs["tiles"], peaks
                    )
                    if prior is not None:
                        flags = sum(1 << ACTIONS.index(a) for a in choices)
                        columns[n - step + 1].append((*prior, 0.0, key, flags))
                    if step:
                        best = choices["accept"]
                        for action in ("accept", "abstain"):
                            reward = terminal(hits[best], present, action == "accept")
                            columns[n - step].append(
                                (key, ACTIONS.index(action), reward, 0, 0)
                            )
                    if step == n:
                        break
                    available = [a for a in choices if a in ACTIONS[:3]]
                    if route < 3:
                        action = (
                            ACTIONS[route] if ACTIONS[route] in available else "scan"
                        )
                    else:
                        action = rng.choice(available)
                    j = choices[action]
                    prior = (key, ACTIONS.index(action))
                    path.append(j)
                    moves.append(action)
                    scores[j] = obs["scores"][j]
                    peaks[j] = obs["peaks"][j]
                accept = scores[best] >= obs["cut"]
                result = terminal(hits[best], present, accept)
                writer.writerow(
                    [
                        meta["target"],
                        meta["view"],
                        meta["region"],
                        route,
                        " ".join(map(str, path)),
                        " ".join(moves),
                        int(accept),
                        int(accept and hits[best]),
                        int(present),
                        result,
                        result - 0.03 * n,
                    ]
                )
    return {k: np.array(v).T for k, v in columns.items()}


def q_fit(columns, cost, shrink, threshold):
    """Backward Bellman backups, grouped by unvisited count and observed state.

    The number of available windows decreases by one after every move, so a
    single ascending pass computes a finite-horizon fitted Q table. A pooled
    mean for the same peak bin and action shrinks sparse state estimates.
    """
    na = len(ACTIONS)
    q = np.full(((max(columns) + 1) * 1000, na), -np.inf)
    count = np.zeros_like(q, dtype=int)
    for horizon in sorted(columns):
        state, action, reward, nxt, allowed = columns[horizon]
        state, action = state.astype(int), action.astype(int)
        target = reward.copy()
        moves = allowed > 0
        if np.any(moves):
            supported = (allowed[moves, None].astype(int) & (1 << np.arange(na))) > 0
            future = np.where(supported, q[nxt[moves].astype(int)], -np.inf).max(axis=1)
            if not np.isfinite(future).all():
                raise RuntimeError("Missing successor in offline trajectories")
            target[moves] = future - cost
        # Each decision contributes a one-step temporal-difference target.
        compact = (state % 1000) * na + action
        pooled = (state % 1000 // 100) * na + action
        local_n = np.bincount(compact)[compact]
        local_sum = np.bincount(compact, weights=target)[compact]
        mean = np.bincount(pooled, weights=target)[pooled] / np.bincount(pooled)[pooled]
        estimate = (local_sum + shrink * mean) / (local_n + shrink)
        q[state, action] = estimate
        count[state, action] = local_n
    return {
        "version": 1,
        "actions": list(ACTIONS),
        "peak_bins": list(PEAK_BINS),
        "prior_bins": list(PRIOR_BINS),
        "fallback_cutoff": threshold,
        "detail_cost": cost,
        "shrinkage": shrink,
        "training_transitions": int(count.sum()),
        "q": {
            str(i): [round(float(x), 8) if np.isfinite(x) else None for x in q[i]]
            for i in np.where(count.sum(axis=1) > 0)[0]
        },
    }


def rollout(obs, method, policy=None):
    """Query only the detail score for a tile as it is acquired."""
    t = time.perf_counter()
    n = len(obs["tiles"])
    path, actions, trace = [], [], []
    scores, peaks = [None] * n, [None] * n
    pick = None
    if method == "rl":
        for step in range(n + 1):
            state, options = decision_state(
                obs["priorities"], scores, obs["tiles"], peaks
            )
            action, index = select(policy, state, options, scores)
            if action in ("accept", "abstain"):
                pick = index
                break
            if scores[index] is not None:
                raise RuntimeError("Policy repeated a tile")
            path.append(index)
            actions.append(action)
            trace.append(state)
            scores[index] = obs["scores"][index]
            peaks[index] = obs["peaks"][index]
        else:
            raise RuntimeError("Policy exceeded available windows")
    else:
        if method == "guided_v5":
            order = sorted(range(n), key=lambda j: -obs["priorities"][j])
        elif method == "raster":
            order = sorted(range(n), key=lambda j: tuple(reversed(obs["tiles"][j])))
        else:
            raise ValueError(method)
        for j in order:
            path.append(j)
            actions.append("scan")
            if obs["scores"][j] >= obs["cut"]:
                pick = j
                break
    decision_ms = (time.perf_counter() - t) * 1000
    return {
        "method": method,
        "pick": pick,
        "path": path,
        "actions": actions,
        "states": trace,
        "decision_ms": decision_ms,
    }


def utility(policy, validation):
    rewards, visits = [], []
    for _, obs, (present, hits, _) in validation:
        plan = rollout(obs, "rl", policy)
        j = plan["pick"]
        rewards.append(terminal(j is not None and hits[j], present, j is not None))
        visits.append(len(plan["path"]))
    return {
        "mean_validation_reward": float(np.mean(rewards)),
        "mean_details": float(np.mean(visits)),
        "objective": float(np.mean(rewards) - 0.03 * np.mean(visits)),
    }


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(data, out, weights):
    begin = time.perf_counter()
    with zipfile.ZipFile(data / ARCHIVE) as z:

        def loaded(split):
            return [
                (meta, obs, truth(z, meta, obs))
                for meta, obs in observations(data, out, split)
            ]

        train = loaded("train")
        dev = loaded("validation")
        columns = trajectories(train, out)
        candidates = []
        for cost in (0.005, 0.02, 0.05, 0.10):
            for shrink in (0, 12, 48):
                policy = q_fit(columns, cost, shrink, train[0][1]["cut"])
                dev_summary = utility(policy, dev)
                candidates.append(
                    (
                        dev_summary["objective"],
                        policy,
                        dict(detail_cost=cost, shrinkage=shrink, **dev_summary),
                    )
                )
        write_csv(out / "validation_selection.csv", [c[2] for c in candidates])
        _, chosen, chosen_dev = max(candidates, key=lambda x: x[0])
        chosen["model_sha256"] = train[0][0]["model_sha256"]
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_text(json.dumps(chosen, indent=2, allow_nan=False) + "\n")
        print("Fit complete", chosen_dev, len(chosen["q"]), "states", flush=True)
        elapsed = time.perf_counter() - begin
        assess(data, out, chosen, elapsed, len(train), len(dev))


def annotate(meta, obs, truth_values, plan, cost):
    present, hits, covered = truth_values
    pick, path = plan["pick"], plan["path"]
    stop = pick is not None
    correct = stop and hits[pick]
    survey = plan["method"] != "raster"
    overview_ms = obs["survey_ms"] if survey else 0.0
    detail_ms = sum(obs["times"][j] for j in path)
    common = {
        "target_id": meta["target"],
        "specimen_seed": meta["seed"],
        "view": meta["view"],
        "label": meta["label"],
        "region": meta["region"],
        "method": plan["method"],
        "target_visible": int(present),
    }
    terminal_reward = terminal(correct, present, stop)
    summary = dict(
        **common,
        selected_tile=pick,
        hit=int(correct),
        false_stop=int(stop and not correct),
        abstain=int(not stop),
        views=len(path) + int(survey),
        overview_ms=overview_ms,
        detail_ms=detail_ms,
        policy_ms=plan["decision_ms"],
        analysis_ms=overview_ms + detail_ms + plan["decision_ms"],
        path=" ".join(map(str, path)),
        actions=" ".join(plan["actions"]),
        terminal_reward=terminal_reward,
        return_at_policy_cost=terminal_reward - cost * len(path),
    )
    steps = []
    for order, j in enumerate(path):
        x0, y0 = obs["tiles"][j]
        x, y = obs["peaks"][j]
        steps.append(
            dict(
                **common,
                step=order + 1,
                tile=j,
                action=plan["actions"][order],
                state=plan["states"][order] if plan["states"] else None,
                x0=x0 + meta["x"],
                y0=y0 + meta["y"],
                x=x + meta["x"],
                y=y + meta["y"],
                overview=obs["priorities"][j] if survey else None,
                score=obs["scores"][j],
                has_mask=int(covered[j]),
                peak_hit=int(hits[j]),
                selected=int(j == pick),
                detector_ms=obs["times"][j],
            )
        )
    return summary, steps


def stats(rows, steps):
    out = {}
    for method in ("raster", "guided_v5", "rl"):
        rr = [r for r in rows if r["method"] == method]
        if not rr:
            continue
        positive = [r for r in rr if r["target_visible"]]
        neg = [r for r in rr if not r["target_visible"]]
        visits = [r for r in steps if r["method"] == method]
        blank = [r for r in visits if not r["has_mask"]]
        hits = sum(r["hit"] for r in positive)
        out[method] = dict(
            fields=len(rr),
            targets=len({r["target_id"] for r in rr}),
            seeds=len({r["specimen_seed"] for r in rr}),
            positive_fields=len(positive),
            hits=hits,
            success_rate=hits / len(positive) if positive else None,
            false_stops=sum(r["false_stop"] for r in rr),
            abstentions=sum(r["abstain"] for r in rr),
            negative_fields=len(neg),
            negative_false_stops=sum(r["false_stop"] for r in neg),
            negative_tile_visits=len(blank),
            selections_on_negative_tiles=sum(r["selected"] for r in blank),
            action_counts=dict(Counter(r["action"] for r in visits)),
            **{
                "mean_" + k: float(np.mean([r[k] for r in rr]))
                for k in (
                    "views",
                    "overview_ms",
                    "detail_ms",
                    "policy_ms",
                    "analysis_ms",
                )
            },
            median_analysis_ms=float(np.median([r["analysis_ms"] for r in rr])),
        )
    return out


def paired(rows):
    """Bootstrap paired differences with all same-seed fields kept together."""
    values = defaultdict(dict)
    for row in rows:
        values[row["specimen_seed"], row["target_id"], row["view"]][row["method"]] = row
    out = {}
    for ref in ("raster", "guided_v5"):
        sums = defaultdict(lambda: np.zeros(5))
        for (seed, _, _), item in values.items():
            keys = ("hit", "false_stop", "views", "analysis_ms")
            sums[seed] += np.array(
                [item["rl"][key] - item[ref][key] for key in keys] + [1]
            )
        x = np.array(list(sums.values()))
        samples = np.random.default_rng(SEED).integers(len(x), size=(2000, len(x)))
        bootstrap = x[samples].sum(axis=1)
        differences = bootstrap[:, :-1] / bootstrap[:, [-1]]
        out["rl_minus_" + ref] = {
            k: {
                "difference": float(x[:, i].sum() / x[:, -1].sum()),
                "seed_ci95": np.quantile(differences[:, i], [0.025, 0.975]).tolist(),
            }
            for i, k in enumerate(keys)
        }
    return out


def assess(data, out, policy, fit_seconds, ntrain, ndev):
    rows, steps = [], []
    with zipfile.ZipFile(data / ARCHIVE) as z:
        for meta, obs in observations(data, out, "test"):
            plans = [
                rollout(obs, method, policy) for method in ("raster", "guided_v5", "rl")
            ]
            labels = truth(z, meta, obs)  # independent of every action, read last
            for p in plans:
                row, visited = annotate(meta, obs, labels, p, policy["detail_cost"])
                rows.append(row)
                steps.extend(visited)
    write_csv(out / "fields.csv", rows)
    write_csv(out / "steps.csv", steps)
    full = [r for r in rows if r["region"] == "full"]
    summary = {
        "command": "python -m sem_defect_hunt.v6.train_rl --data v3/reveal --out v6/rl",
        "protocol": (
            "Finite-horizon offline tabular Q learning with backward Bellman backups. "
            "Five exploration routes per training field. Stop actions scored counterfactually. "
            "Terminal reward +1 hit or correct rejection, -1 wrong stop, -0.25 missed positive. "
            "Validation selects step cost and shrinkage by mean reward minus 0.03 per detail tile. "
            "Frozen U-Net. Native V5 tile layout and a 2x binned overview for guided and RL. "
            "Raster visits top to bottom then left to right with no survey. "
            "Each full field also contributes one random corner chosen before reading masks. "
            "Corners are separate stress tests, not additional independent specimens. "
            "Coordinates in steps.csv are relative to the full native source image. "
            "First-stage test timing sums cached per-view CPU measurements and policy overhead. "
            "It excludes startup, I/O, microscope motion, dose, and network time."
        ),
        "train_fields": ntrain,
        "validation_fields": ndev,
        "training_episodes": 5 * ntrain,
        "transition_count": policy["training_transitions"],
        "q_states": len(policy["q"]),
        "detail_cost": policy["detail_cost"],
        "shrinkage": policy["shrinkage"],
        "fitting_seconds_excluding_detector": fit_seconds,
        "paired_full": paired(full),
    }
    for name, predicate in {
        "full": lambda r: r["region"] == "full",
        "corner": lambda r: r["region"] == "corner",
        "negative_corner": lambda r: (
            r["region"] == "corner" and not r["target_visible"]
        ),
        "positive_corner": lambda r: r["region"] == "corner" and r["target_visible"],
    }.items():
        summary[name] = stats(
            [r for r in rows if predicate(r)], [r for r in steps if predicate(r)]
        )
    (out / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps({k: summary[k] for k in ("full", "negative_corner")}, indent=2))


def sensitivity(data, out, policy):
    """Frozen-policy test of a fixed candidate count in mixed-occupancy groups.

    Every 12-tile grid is shuffled before any detector scoring by V5 plan().
    Split the grid, in that original order, into disjoint groups of four
    candidate tiles. The allowed candidate count is now identical whether or
    not the selected set contains any target pixels. The overview still spans
    the source field. Its scores enter only for the four eligible footprints.
    """
    rows, steps = [], []
    with zipfile.ZipFile(data / ARCHIVE) as z:
        for meta, obs in observations(data, out, "test"):
            if meta["region"] != "full":
                continue
            decisions = []
            for start in (0, 4, 8):
                subset = {
                    k: v[start : start + 4] if isinstance(v, list) else v
                    for k, v in obs.items()
                }
                plans = [
                    rollout(subset, m, policy) for m in ("raster", "guided_v5", "rl")
                ]
                decisions.append((start, subset, plans))
            _, hits, covered = truth(z, meta, obs)
            for start, subset, plans in decisions:
                visible = covered[start : start + 4]
                labels = (any(visible), hits[start : start + 4], visible)
                for p in plans:
                    group = dict(meta, region=f"group_{start // 4}")
                    row, visited = annotate(
                        group, subset, labels, p, policy["detail_cost"]
                    )
                    rows.append(row)
                    steps.extend(visited)
    write_csv(out / "subset_fields.csv", rows)
    write_csv(out / "subset_steps.csv", steps)
    summary = {
        "protocol": "Exploratory held-out sensitivity test. No refitting. Each full field is split "
        "into three four-window groups using the original seed-shuffled tile order. "
        "The scope of the overview remains the full field. Group presence means at least "
        "one eligible window intersects the target mask. Absent groups exclude eligible "
        "mask pixels but the target can still be visible elsewhere on the full overview. "
        "Overlap and shared specimens prevent treating these as independent trials.",
        "command": "python -m sem_defect_hunt.v6.train_rl --data v3/reveal --out v6/rl --mode sensitivity",
    }
    for flag, key in [(0, "empty"), (1, "positive")]:
        summary[key] = stats(
            [r for r in rows if r["target_visible"] == flag],
            [r for r in steps if r["target_visible"] == flag],
        )
    (out / "sensitivity.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
