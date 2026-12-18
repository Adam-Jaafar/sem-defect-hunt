"""Bayesian parameter search for one task (optuna, tree-structured Parzen estimator).

    python -m lab.tune --task particle-find --policy adam_fsm --space adam_fsm_v1 \
        --trials 60 --train-seeds 16 --val-seeds 40 --workers 32 --name pf_v1

Each optuna trial evaluates one parameter set on the same training seeds in
parallel worker processes and maximises

    objective = mean predicted score - risk_weight * 1000 * wrong-answer rate

(a wrong answer scores zero like a missing one, but it is the outcome we most
want to avoid, because in the real challenge it also ends the only attempt
with nothing learned). The best parameters are then re-evaluated on separate
validation seeds, alongside the default parameters, so that over-fitting to
the training seeds shows up.

Writes ``<out-root>/<date>_<name>/``: ``trials.csv`` (one row per optuna
trial), ``best_params.json``, ``validation.csv`` and ``summary.md``.

Results are only as good as the environment: until the proxy optics and time
model are calibrated against the sandbox, treat tuned values as a test of the
machinery, not as settings for the scored runs.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import statistics
import sys
import time
from multiprocessing import get_context
from pathlib import Path

from .device import worker_env
from .run import REPO, _git, _init_worker, max_workers, run_trial, trial_seed

# Search spaces: name -> {param: (kind, low, high[, log]) | ("cat", [choices])}
SPACES: dict[str, dict[str, tuple]] = {
    "adam_fsm_v1": {
        "calibrator": ("cat", ["column", "image_control"]),
        "coarse_mag": ("float", 250.0, 900.0, True),
        "coarse_res": ("cat", ["256x192", "512x384"]),
        "coarse_dwell_s": ("float", 0.3e-6, 2e-6, True),
        "mid_mag": ("float", 1200.0, 4000.0, True),
        "verify_mag": ("float", 3000.0, 12000.0, True),
        "max_search_tiles": ("int", 9, 81),
        "top_k_candidates": ("int", 1, 4),
        "min_coarse_score": ("float", 1.5, 6.0),
        "high_mag_focus": ("cat", [True, False]),
        "level_scan": ("cat", [False, True]),
        "golden_iters": ("int", 2, 7),
        "focus_span_mm": ("float", 0.3, 0.8),
        "align_max_frames": ("int", 7, 15),
        "focus_step_um": ("float", 60.0, 250.0),
        "stig_step": ("float", 0.03, 0.3, True),
        "correct_stig": ("cat", [True, False]),
    },
    "nj_fsm_v1": {
        "survey_mag": ("float", 200.0, 900.0, True),
        "survey_res": ("cat", ["512x384", "1024x768"]),
        "survey_dwell": ("float", 0.2e-6, 1.5e-6, True),
        "tile_overlap": ("float", 0.0, 0.3),
        "search_half_um": ("float", 250.0, 600.0),
        "search_origin": ("cat", ["start", "centre"]),
        "max_tiles": ("int", 6, 90),
        "min_snr": ("float", 2.0, 8.0),
        "early_stop_snr": ("float", 5.0, 20.0),
        "top_k": ("int", 1, 5),
        "target_px": ("float", 20.0, 120.0, True),
        "mid_zoom": ("cat", [True, False]),
        "verify_dwell": ("float", 0.3e-6, 3e-6, True),
        "verify_snr": ("float", 2.0, 8.0),
        "center_iters": ("int", 0, 3),
        "center_tol_frac": ("float", 0.05, 0.5),
        "fine_focus_points": ("int", 3, 9),
        "fine_focus_step_um": ("float", 15.0, 150.0, True),
        "fine_focus_rounds": ("int", 1, 2),
        "min_sharp_ratio": ("float", 1.0, 1.6),
        "use_focus_prior": ("cat", [True, False]),
        "stig_points": ("int", 0, 5),
        "stig_step": ("float", 0.04, 0.35, True),
        "fallback_top": ("cat", [True, False]),
    },
    # gold-particle policy: acquisition and action budget only; the shape and brightness gates stay at the
    # values read off sandbox frames, because the proxy cannot tell which of them transfer
    "nj_particle_v1": {
        "survey_mag": ("float", 70.0, 220.0, True),
        "survey_rows": ("int", 1, 3),
        "survey_dwell": ("float", 0.3e-6, 2e-6, True),
        "verify_mag": ("float", 250.0, 900.0, True),
        "zoom_steps": ("int", 0, 3),
        "final_px": ("float", 40.0, 200.0, True),
        "max_candidates": ("int", 2, 6),
        "fine_focus_points": ("int", 3, 7),
        "fine_focus_step_um": ("float", 10.0, 80.0, True),
        "fine_focus_rounds": ("int", 1, 3),
        "use_reduced": ("cat", [True, False]),
        "rsize": ("int", 15, 50),
        "stig_points": ("int", 0, 5),
        "stig_step": ("float", 0.05, 0.35, True),
        "measure_frames": ("int", 1, 4),
    },
}


def suggest(trial, space: dict[str, tuple]) -> dict:
    p = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "cat":
            p[name] = trial.suggest_categorical(name, spec[1])
        elif kind == "int":
            p[name] = trial.suggest_int(name, spec[1], spec[2])
        else:
            p[name] = trial.suggest_float(name, spec[1], spec[2], log=len(spec) > 3 and spec[3])
    return p


def evaluate(pool, task_id: str, policy: str, params: dict, seeds: list[int], base: dict) -> list[dict]:
    jobs = [{**base, "task": task_id, "policy": policy, "params": params, "seed_index": i, "seed": s}
            for i, s in enumerate(seeds)]
    return list(pool.imap_unordered(run_trial, jobs, chunksize=1))


def stats(rows: list[dict], risk_weight: float) -> dict:
    n = len(rows)
    scores = [float(r["score"]) for r in rows]
    wrong = sum(r["outcome"] == "wrong" for r in rows) / n
    solved = sum(r["outcome"] == "solved" for r in rows) / n
    mean = statistics.fmean(scores)
    return {"objective": mean - risk_weight * 1000.0 * wrong, "mean_score": mean, "solved_rate": solved,
            "wrong_rate": wrong, "mean_actions": statistics.fmean(float(r["actions"] or 0) for r in rows),
            "mean_t": statistics.fmean(float(r["t_s"] or 0) for r in rows)}


def main(argv: list[str] | None = None) -> int:
    import optuna

    from .tasks import TASK_IDS, resolve
    from .timing import TimeModel

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", default="adam_fsm")
    ap.add_argument("--space", default="adam_fsm_v1", choices=sorted(SPACES))
    ap.add_argument("--fixed", default=None, help="JSON params held fixed (removed from the search space)")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--train-seeds", type=int, default=16)
    ap.add_argument("--val-seeds", type=int, default=40)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--risk-weight", type=float, default=0.25)
    ap.add_argument("--base-seed", type=int, default=0, help="training seeds; validation uses base-seed + 1000")
    ap.add_argument("--start", default="challenge", choices=("challenge", "easy"))
    ap.add_argument("--optics", default=None, help="proxy optics JSON or @file")
    ap.add_argument("--time-model", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-root", default=str(REPO / "results" / "tune"))
    args = ap.parse_args(argv)

    (task,) = resolve(args.task)
    tidx = TASK_IDS.index(task.id)
    fixed = json.loads(args.fixed) if args.fixed else {}
    space = {k: v for k, v in SPACES[args.space].items() if k not in fixed}
    optics = None if not args.optics else json.loads(
        Path(args.optics[1:]).read_text() if args.optics.startswith("@") else args.optics)
    tm = TimeModel.load(args.time_model)
    base = {"env": "proxy", "start": args.start, "readouts": "live", "image_bits": 16,
            "time_model": tm.to_dict(), "optics": optics}
    train = [trial_seed(args.base_seed, tidx, i) for i in range(args.train_seeds)]
    val = [trial_seed(args.base_seed + 1000, tidx, i) for i in range(args.val_seeds)]
    workers = max(1, min(args.workers, max_workers()))

    name = args.name or f"{task.short}_{args.space}"
    out = Path(args.out_root) / f"{dt.date.today().isoformat()}_{name}"
    if out.exists():
        out = out.with_name(out.name + dt.datetime.now().strftime("_%H%M%S"))
    out.mkdir(parents=True)
    cfg = {"task": task.id, "policy": args.policy, "space": args.space, "fixed": fixed, "trials": args.trials,
           "train_seeds": args.train_seeds, "val_seeds": args.val_seeds, "risk_weight": args.risk_weight,
           "base_seed": args.base_seed, "start": args.start, "optics": optics, "time_model": tm.to_dict(),
           "workers": workers, "git_commit": _git("rev-parse", "HEAD"), "argv": sys.argv}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    sampler = optuna.samplers.TPESampler(seed=args.base_seed, multivariate=True, n_startup_trials=min(12, args.trials))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.enqueue_trial({k: v for k, v in DEFAULTS_FOR(args.policy).items() if k in space})
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    log_rows = []
    t0 = time.perf_counter()
    ctx = get_context("spawn")
    with ctx.Pool(workers, initializer=_init_worker, initargs=(worker_env(),), maxtasksperchild=1) as pool:
        def objective(trial):
            params = {**fixed, **suggest(trial, space)}
            st = stats(evaluate(pool, task.id, args.policy, params, train, base), args.risk_weight)
            for k, v in st.items():
                trial.set_user_attr(k, v)
            log_rows.append({"trial": trial.number, **st, "params": json.dumps(params)})
            print(f"[{task.short}] trial {trial.number:3d} obj {st['objective']:7.1f} score {st['mean_score']:6.1f} "
                  f"solved {st['solved_rate']:.2f} wrong {st['wrong_rate']:.2f} ({time.perf_counter() - t0:.0f}s)",
                  file=sys.stderr, flush=True)
            return st["objective"]

        study.optimize(objective, n_trials=args.trials)
        best = {**fixed, **study.best_params}
        default = {k: v for k, v in DEFAULTS_FOR(args.policy).items() if k in SPACES[args.space]}
        val_best = stats(evaluate(pool, task.id, args.policy, best, val, base), args.risk_weight)
        val_default = stats(evaluate(pool, task.id, args.policy, default, val, base), args.risk_weight)

    with open(out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0]))
        w.writeheader()
        w.writerows(log_rows)
    (out / "best_params.json").write_text(json.dumps(best, indent=1))
    with open(out / "validation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["which", *val_best])
        w.writeheader()
        w.writerow({"which": "best", **val_best})
        w.writerow({"which": "default", **val_default})
    lines = [f"# Parameter search `{name}` ({task.id})", "",
             f"- {args.trials} trials x {args.train_seeds} training seeds; validation on {args.val_seeds} other seeds",
             f"- objective = mean predicted score - {args.risk_weight} x 1000 x wrong-answer rate",
             f"- environment: proxy, start `{args.start}`, optics {json.dumps(optics) if optics else 'defaults'}",
             f"- commit `{cfg['git_commit']}`, elapsed {time.perf_counter() - t0:.0f} s", "",
             "| validation | objective | mean score | solved | wrong | mean actions | mean t [s] |",
             "|---|---|---|---|---|---|---|"]
    for label, st in (("best", val_best), ("default", val_default)):
        lines.append(f"| {label} | {st['objective']:.1f} | {st['mean_score']:.1f} | {st['solved_rate']:.0%} | "
                     f"{st['wrong_rate']:.0%} | {st['mean_actions']:.1f} | {st['mean_t']:.1f} |")
    lines += ["", f"Best training objective {study.best_value:.1f} (trial {study.best_trial.number}).", "",
              "Best parameters:", "", "```json", json.dumps(best, indent=1), "```"]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(out)
    return 0


def DEFAULTS_FOR(policy: str) -> dict:  # noqa: N802 - reads like a constant lookup
    if policy == "adam_fsm":
        from .policies.adam_fsm import DEFAULTS

        return DEFAULTS
    if policy == "nj_particle":
        from .policies.nj_particle import DEFAULTS
        return dict(DEFAULTS)
    if policy == "nj_fsm":
        from .policies.nj_fsm import DEFAULTS

        return DEFAULTS
    return {}


if __name__ == "__main__":
    os.environ.update(worker_env())
    raise SystemExit(main())
