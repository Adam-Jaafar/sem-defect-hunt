"""Batch offline evaluation.

    python -m lab.run --task all --policy adam_fsm --seeds 20 --workers 32 --name baseline

Each (task, seed) trial runs in its own fresh worker process. Results go to
``<out-root>/<YYYY-MM-DD>_<name>/``: ``trials.csv`` (one row per trial),
``summary.md`` and ``config.json`` (arguments, time model, git commit,
package versions) so that a run can be reproduced.

The lab is offline only: it imports no server client and needs no key.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from multiprocessing import get_context
from pathlib import Path

from .device import worker_env

REPO = Path(__file__).resolve().parents[1]
PHASES = ("start", "align", "survey", "zoom_verify", "submit", "oracle", "null", "other")
COLUMNS = (
    ["task", "policy", "env", "start", "seed_index", "seed", "outcome", "correct", "score", "q",
     "error", "t_s", "t_model_s", "t_compute_s", "actions", "set_calls", "acquire_calls",
     "read_calls", "wait_s", "touch_alarms", "final_defocus_um", "final_stig_err", "reasons", "host_s"]
    + [f"phase_{p}_s" for p in PHASES]
    + [f"phase_{p}_actions" for p in PHASES]
)


def max_workers() -> int:
    return max(1, int((os.cpu_count() or 1) * 0.75))


def trial_seed(base_seed: int, task_index: int, seed_index: int) -> int:
    import numpy as np

    ss = np.random.SeedSequence([base_seed, task_index, seed_index])
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def run_trial(job: dict) -> dict:
    """Run one (task, seed) trial. Executed in a worker process."""
    import numpy as np

    from .envs.proxy import EnvUnsupported, make_env
    from .policies import PolicyUnsupported, get_policy
    from .session import LabSession, LockedAction, RunOver
    from .tasks import load_tasks
    from .timing import TimeModel

    t0 = time.perf_counter()
    task = load_tasks()[job["task"]]
    row = {k: "" for k in COLUMNS}
    row.update(task=task.id, policy=job["policy"], env=job["env"], start=job["start"],
               seed_index=job["seed_index"], seed=job["seed"], correct=False, score=0.0, q=0.0)
    rng = np.random.default_rng(job["seed"])
    try:
        env = make_env(job["env"], task, rng, job["start"], optics=job.get("optics"))
    except EnvUnsupported:
        row.update(outcome="env-unsupported", host_s=round(time.perf_counter() - t0, 3))
        return row

    session = LabSession(task, env, TimeModel(**job["time_model"]),
                         readout_mode=job["readouts"], image_bits=job["image_bits"])
    policy = get_policy(job["policy"])
    outcome = None
    try:
        policy(session, task, np.random.default_rng(job["seed"] ^ 0x5EED), params=job.get("params"))
    except PolicyUnsupported:
        outcome = "policy-unsupported"
    except RunOver as exc:
        outcome = exc.status
    except LockedAction as exc:
        outcome = f"error:locked:{exc}"
    except Exception as exc:  # noqa: BLE001 - every failure must be recorded, not crash the batch
        outcome = f"error:{type(exc).__name__}"
        row["reasons"] = traceback.format_exc(limit=3).strip().splitlines()[-1][:200]

    sub = session.submission
    if sub is not None:
        outcome = "solved" if sub["correct"] else "wrong"
        row.update(correct=sub["correct"], score=round(sub["score"], 2), q=round(sub["q"], 4),
                   error=f"{sub['error']:.4g}", reasons=";".join(sub["reasons"]))
    elif outcome is None:
        outcome = session.status if session.status != "running" else "no-submit"

    row.update(
        outcome=outcome, t_s=round(session.t, 3), t_model_s=round(session.t_model, 3),
        t_compute_s=round(session.t_compute, 3), actions=session.actions,
        set_calls=session.set_calls, acquire_calls=session.acquire_calls,
        read_calls=session.read_calls, wait_s=round(session.wait_s, 3),
        touch_alarms=env.touch_alarms, host_s=round(time.perf_counter() - t0, 3),
        **env.final_state(),
    )
    for p in PHASES:
        row[f"phase_{p}_s"] = round(session.phase_time.get(p, 0.0), 3)
        row[f"phase_{p}_actions"] = session.phase_actions.get(p, 0)
    unknown = set(session.phase_time) - set(PHASES)
    if unknown:
        row["phase_other_s"] = round(sum(session.phase_time[p] for p in unknown), 3)
    return row


def _init_worker(env: dict) -> None:
    os.environ.update(env)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "torch"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def summarize(rows: list[dict], cfg: dict) -> str:
    from .tasks import TASK_IDS

    lines = [f"# Offline run `{cfg['name']}`", "",
             f"- policy `{cfg['policy']}`, environment `{cfg['env']}` (start `{cfg['start']}`), "
             f"{cfg['seeds']} seeds per task, base seed {cfg['base_seed']}",
             f"- commit `{cfg['git_commit']}`{' (uncommitted changes)' if cfg['git_dirty'] else ''}, "
             f"time model: {cfg['time_model']['source']}",
             "- predicted score = 1000 · q · exp(−t/900) − 50 · touch alarms; 0 if wrong or no answer. "
             "t = modelled request time + measured policy compute time.",
             "- The proxy environment is not calibrated against the live server; read rates as relative.", "",
             "| task | trials | solved | mean predicted score | mean score if solved | mean t [s] | "
             "mean actions | mean frames | outcomes |",
             "|---|---|---|---|---|---|---|---|---|"]
    total = 0.0
    for tid in TASK_IDS:
        rs = [r for r in rows if r["task"] == tid]
        if not rs:
            continue
        n = len(rs)
        solved = [r for r in rs if r["outcome"] == "solved"]
        mean_score = sum(float(r["score"]) for r in rs) / n
        total += mean_score
        ran = [r for r in rs if r["actions"] != ""]
        mean = (lambda key: sum(float(r[key]) for r in ran) / len(ran)) if ran else (lambda key: math.nan)
        outcomes = ", ".join(f"{k} {v}" for k, v in Counter(r["outcome"] for r in rs).most_common())
        solved_mean = (sum(float(r["score"]) for r in solved) / len(solved)) if solved else math.nan
        lines.append(f"| {tid.removeprefix('hunt-')} | {n} | {len(solved)}/{n} ({100 * len(solved) / n:.0f}%) | "
                     f"{mean_score:.1f} | {solved_mean:.1f} | {mean('t_s'):.1f} | {mean('actions'):.1f} | "
                     f"{mean('acquire_calls'):.1f} | {outcomes} |")
    lines += ["", f"**Sum of mean predicted scores over the tasks run: {total:.1f}**", ""]

    wrong = Counter(reason for r in rows if r["outcome"] == "wrong" for reason in str(r["reasons"]).split(";") if reason)
    if wrong:
        lines += ["Reasons for wrong answers (a wrong answer can have several):", ""]
        lines += [f"- {k}: {v}" for k, v in wrong.most_common()] + [""]

    ran = [r for r in rows if r["actions"] != ""]
    if ran:
        lines += ["Mean time and actions per phase (all trials that ran):", "",
                  "| phase | mean time [s] | mean actions |", "|---|---|---|"]
        for p in PHASES:
            ts = sum(float(r[f"phase_{p}_s"]) for r in ran) / len(ran)
            acts = sum(float(r[f"phase_{p}_actions"]) for r in ran) / len(ran)
            if ts or acts:
                lines.append(f"| {p} | {ts:.2f} | {acts:.1f} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    from .policies import POLICIES
    from .tasks import TASK_IDS, resolve
    from .timing import TimeModel

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="all", help="'all' or comma list, e.g. particle-find,track-short")
    ap.add_argument("--policy", required=True, choices=POLICIES)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default=None)
    ap.add_argument("--base-seed", type=int, default=0)
    ap.add_argument("--env", default="proxy")
    ap.add_argument("--start", default="challenge", choices=("challenge", "easy"))
    ap.add_argument("--readouts", default="live", choices=("live", "rich"),
                    help="live: only the fields the server returns; rich: also controls")
    ap.add_argument("--image-bits", type=int, default=16, choices=(8, 16))
    ap.add_argument("--time-model", default=None, help="JSON file with TimeModel fields")
    ap.add_argument("--params", default=None, help="policy parameters: JSON text or @file.json")
    ap.add_argument("--optics", default=None, help="proxy optics options (envs/proxy.py OPTICS_DEFAULTS): JSON or @file")
    ap.add_argument("--out-root", default=str(REPO / "results"))
    args = ap.parse_args(argv)

    tasks = resolve(args.task)
    cap = max_workers()
    workers = max(1, min(args.workers, cap))
    if args.workers > cap:
        print(f"--workers {args.workers} capped at {cap} (75% of {os.cpu_count()} cores)", file=sys.stderr)
    tm = TimeModel.load(args.time_model)
    def _json_arg(v):
        return None if not v else json.loads(Path(v[1:]).read_text() if v.startswith("@") else v)

    params, optics = _json_arg(args.params), _json_arg(args.optics)
    name = args.name or f"{args.policy}_{args.start}"
    out = Path(args.out_root) / f"{dt.date.today().isoformat()}_{name}"
    if out.exists():
        out = out.with_name(out.name + dt.datetime.now().strftime("_%H%M%S"))
    out.mkdir(parents=True)

    cfg = {
        "name": name, "policy": args.policy, "tasks": [t.id for t in tasks], "seeds": args.seeds,
        "workers": workers, "base_seed": args.base_seed, "env": args.env, "start": args.start,
        "readouts": args.readouts, "image_bits": args.image_bits, "time_model": tm.to_dict(),
        "params": params, "optics": optics, "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain", "--", "lab", "src")),
        "host": platform.node(), "cpu_count": os.cpu_count(), "versions": _versions(),
        "argv": sys.argv, "started": dt.datetime.now().isoformat(timespec="seconds"),
        "worker_env": worker_env(),
    }
    jobs = [
        {"task": t.id, "policy": args.policy, "env": args.env, "start": args.start,
         "readouts": args.readouts, "image_bits": args.image_bits, "time_model": tm.to_dict(),
         "params": params, "optics": optics, "seed_index": i, "seed": trial_seed(args.base_seed, TASK_IDS.index(t.id), i)}
        for t in tasks for i in range(args.seeds)
    ]
    t0 = time.perf_counter()
    rows = []
    ctx = get_context("spawn")  # fresh interpreter per worker, no inherited state
    with ctx.Pool(workers, initializer=_init_worker, initargs=(worker_env(),), maxtasksperchild=1) as pool:
        for k, row in enumerate(pool.imap_unordered(run_trial, jobs, chunksize=1), 1):
            rows.append(row)
            if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                print(f"[{k}/{len(jobs)}] {time.perf_counter() - t0:.0f}s", file=sys.stderr, flush=True)
    rows.sort(key=lambda r: (TASK_IDS.index(r["task"]), r["seed_index"]))
    cfg["elapsed_s"] = round(time.perf_counter() - t0, 1)

    with open(out / "trials.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    (out / "summary.md").write_text(summarize(rows, cfg))
    print(out)
    return 0


if __name__ == "__main__":
    os.environ.update(worker_env())
    raise SystemExit(main())
