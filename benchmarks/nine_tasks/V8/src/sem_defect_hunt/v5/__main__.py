"""Launch an inspection. Only the explicit sandbox option contacts the SEM service."""

import argparse
import hashlib
import os
import random
import time
from pathlib import Path


def main():
    launch = time.perf_counter()
    from .planner import GROUPS, TASKS
    from .policy import Agent, Recorder, write_json

    p = argparse.ArgumentParser(description=__doc__)
    kind = p.add_mutually_exclusive_group(required=True)
    kind.add_argument("--sandbox", action="store_true")
    kind.add_argument("--standalone", type=Path, metavar="TWIN_FOLDER")
    p.add_argument("--browser")
    p.add_argument(
        "--persistent", action="store_true", help="Use compiled local libcurl transport"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=85312)
    p.add_argument("--start-seed", type=int, default=925)
    p.add_argument(
        "--tasks", nargs="+", type=int, choices=range(1, 10), default=list(range(1, 10))
    )
    p.add_argument(
        "--method", choices=("geometry", "unet", "jepa", "fusion"), default="unet"
    )
    p.add_argument(
        "--retries",
        type=int,
        choices=range(6),
        default=1,
        help="Extra regions to try after failed verification",
    )
    p.add_argument("--stig", action="store_true")
    p.add_argument(
        "--claude",
        action="store_true",
        help="Optional task-level numerical ranking only",
    )
    p.add_argument(
        "--array-guide",
        action="store_true",
        help="First inspect the interior of circular arrays on metalens tasks",
    )
    args = p.parse_args()
    tasks = {TASKS[t - 1] for t in args.tasks}
    samples = [k for k, g in GROUPS.items() if tasks.intersection(g)]
    initial = samples[0]
    if args.sandbox:
        from .instrument import Sandbox

        camera = Sandbox(
            os.environ.pop("SEMTWIN_KEY", ""),
            initial,
            args.seed,
            persistent=args.persistent,
        )
    else:
        from .standalone import Standalone

        camera = Standalone(
            args.standalone, initial, args.seed, executable_path=args.browser
        )
    run = Recorder(args.out)
    agent = Agent(camera, run, args.method, args.claude, args.retries, args.array_guide)
    rng = random.Random(args.start_seed)
    weights = {
        n: hashlib.sha256(
            (Path(__file__).with_name("weights") / (n + ".pt")).read_bytes()
        ).hexdigest()
        for n in agent.networks
    }
    info = dict(
        mode="sandbox" if args.sandbox else "standalone",
        method=args.method,
        seed=args.seed,
        start_seed=args.start_seed,
        task_ids=sorted(set(args.tasks)),
        weights=weights,
        array_guide=args.array_guide,
        extra_regions=args.retries,
        claude_requested=args.claude,
        stig=args.stig,
        setup_s=time.perf_counter() - launch,
        groups=[],
        complete=False,
    )
    try:
        with camera:
            for i, sample in enumerate(samples):
                group = dict(sample=sample)
                info["groups"].append(group)
                t = time.perf_counter()
                if i:
                    camera.switch(sample, args.seed + i)
                group["switch_s"] = time.perf_counter() - t
                start = (rng.uniform(-170, 170), rng.uniform(-130, 130))
                agent.begin(sample, start=start, stig=args.stig)
                group["before_search_s"] = time.perf_counter() - t
                for task in GROUPS[sample]:
                    if task in tasks:
                        agent.inspect(task)
                group["total_s"] = time.perf_counter() - t
                write_json(args.out / "run.json", info)
        info["complete"] = True
    finally:
        info.update(total_s=time.perf_counter() - launch, stats=camera.stats)
        write_json(args.out / "run.json", info)
        if hasattr(camera, "events"):
            write_json(args.out / "transport.json", camera.events)
        print("End", info["total_s"], "s", camera.stats, flush=True)


if __name__ == "__main__":
    main()
