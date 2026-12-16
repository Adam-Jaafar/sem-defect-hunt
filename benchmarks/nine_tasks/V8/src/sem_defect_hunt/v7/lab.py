"""Isolated post-hoc scoring of blind runs with native, seeded Virtual SEM fields."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
import cv2
from ..v5.policy import Recorder, write_json
from ..v6.blind import REFINED_SEEDS, evaluate, _csv
from ..v6.native_check import TASKS
from .controller import Agent
from .local import LocalOptics, trial_seed, check_pair


def read(path):
    return json.loads(path.read_text())


def public_surveys(source, log):
    """Re-use exactly the two completed, independently collected native detector planes."""
    log.frames = read(source / "frames.json")
    if len(log.frames) != 2:
        raise ValueError("Need two registered surveys")
    public = []
    for f in log.frames:
        name = f["id"] + ".png"
        shutil.copyfile(source / name, log.folder / name)
        a = cv2.imread(str(log.folder / name), 0)
        if list(a.shape) != f["shape"]:
            raise ValueError("Invalid raster")
        public.append(dict(f, gray=a))
    write_json(log.folder / "frames.json", log.frames)
    return public


def trial(camera, out, rep, task, source=None, corrected=False):
    seed = trial_seed(rep, task) if rep else REFINED_SEEDS[task - 1]
    if corrected and task == 9 and rep:
        if source:
            raise ValueError("Fresh taper runs require their own surveys")
        seed += 100000
    name, sample, _, key, _ = TASKS[task - 1]
    before = perf_counter()
    ref = camera.prepare(task, seed)
    prep = perf_counter() - before
    log = Recorder(out)
    policy = Agent(camera, log)
    loaded = None
    if source:
        check_pair(source, seed, task)
        loaded = public_surveys(source, log)
    begin = perf_counter()
    policy.begin(sample, previous=loaded)
    planned = perf_counter()
    policy.inspect(name)
    done = perf_counter()
    # Only the evaluator reads labels. Verify the reloaded local specimen.
    extra = 0.0
    if source:
        check = read(source / "evaluator.json")
        if any(
            abs(a - check[k]) > 1.0e-5
            for a, k in zip(ref["at"], ("site_x_um", "site_height_um", "site_z_um"))
        ):
            raise AssertionError("Specimen was not reproducible")
        extra = check["total_s"]
        # Preserve both reinitialization costs and the measured offline processing.
        prep += check["setup_s"]
    x, h, z = ref["at"]
    row = dict(
        task=task,
        name=name,
        seed=seed,
        specimen=sample,
        start_um=[0, -150],
        setup_s=prep,
        begin_s=(check["begin_s"] if source else planned - begin),
        inspect_s=done - planned,
        total_s=done - before + extra,
        site_x_um=x,
        site_height_um=h,
        site_z_um=z,
        size_um=ref["truth"][key] * 1e6,
        angle_rad=ref["truth"].get("cone_angle") if task == 9 else None,
        preacquired=bool(source),
    )
    write_json(out / "evaluator.json", row)
    return evaluate(out)


def summarize(out, suffix=""):
    series = []
    checks = []
    for f in sorted(out.glob("R[0-9][0-9]/T[0-9][0-9]/evaluator.json")):
        r, fs = evaluate(f.parent)
        rep = int(f.parent.parent.name[1:])
        series.append(dict(rep=rep, **r))
        checks.extend(dict(rep=rep, **a) for a in fs)
    if series:
        _csv(out / ("scores" + suffix + ".csv"), series)
        _csv(out / ("checks" + suffix + ".csv"), checks)
    return series


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--browser")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cached", type=Path)
    p.add_argument("--reps", nargs="+", type=int, choices=range(11), default=[0])
    p.add_argument(
        "--tasks", nargs="+", type=int, choices=range(1, 10), default=list(range(1, 10))
    )
    p.add_argument("--scores-only", action="store_true")
    p.add_argument(
        "--initial-optics",
        action="store_true",
        help="Replicate first-pass zero stigmation on task nine.",
    )
    p.add_argument(
        "--paired-taper",
        action="store_true",
        help="Retest original taper seeds while preserving automatic stigmation.",
    )
    args = p.parse_args()
    if args.paired_taper and args.initial_optics:
        p.error("Choose one taper configuration")
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    if args.scores_only:
        return summarize(out)
    start = perf_counter()
    with LocalOptics(args.folder, "mems", 414, args.browser) as cam:
        if args.initial_optics:
            cam.prepare_taper = None
        for rep in args.reps:
            for task in args.tasks:
                tag = f"R{rep:02}/T{task:02}"
                dest = out / tag
                if dest.exists():
                    evaluate(dest)
                    continue
                source = (
                    args.cached / tag
                    if args.cached
                    and rep
                    and (task != 9 or args.initial_optics or args.paired_taper)
                    else None
                )
                if source:
                    deadline = perf_counter() + 480
                    while not (source / "evaluator.json").exists():
                        if perf_counter() > deadline:
                            raise RuntimeError(f"Missing survey after wait: {tag}")
                        sleep(1)
                print("Starting", tag, flush=True)
                dest.parent.mkdir(exist_ok=True, parents=True)
                with TemporaryDirectory(dir=dest.parent) as temp:
                    folder = Path(temp) / "episode"
                    r, _ = trial(
                        cam,
                        folder,
                        rep,
                        task,
                        source,
                        not (args.initial_optics or args.paired_taper),
                    )
                    folder.rename(dest)
                print("Done", tag, r["frames"], round(r["total_s"], 2), flush=True)
            summarize(out, "_batch" + "_".join(map(str, args.tasks)))
    write_json(
        out / f"run_{args.reps[0]:02}_{args.reps[-1]:02}_{args.tasks[0]}.json",
        dict(
            complete=True,
            total_s=perf_counter() - start,
            stats=cam.stats,
            replicates=args.reps,
            initial_optics=args.initial_optics,
            paired_taper=args.paired_taper,
            tasks=args.tasks,
        ),
    )
    summarize(out, "_batch" + "_".join(map(str, args.tasks)))


if __name__ == "__main__":
    main()
