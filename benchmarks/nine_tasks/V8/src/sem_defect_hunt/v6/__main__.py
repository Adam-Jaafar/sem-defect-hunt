"""V6 remote operation is restricted to unscored sandboxes."""

import argparse, hashlib, os, random, time
from pathlib import Path


def main():
    t0 = time.perf_counter()
    from ..v5.planner import GROUPS, TASKS
    from ..v5.policy import Recorder, write_json
    from .optics import Sandbox, DEFAULTS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sandbox", action="store_true", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=75413)
    p.add_argument("--start-seed", type=int, default=8044)
    p.add_argument(
        "--tasks", nargs="+", type=int, choices=range(1, 10), default=list(range(1, 10))
    )
    p.add_argument("--regions", type=int, choices=range(1, 9), default=3)
    p.add_argument(
        "--method", choices=("unet", "fusion", "jepa", "geometry"), default="unet"
    )
    p.add_argument(
        "--rl", action="store_true", help="Experimental movement selection only"
    )
    p.add_argument(
        "--claude", action="store_true", help="Optional numerical region ranking only"
    )
    p.add_argument("--no-stig", action="store_true")
    p.add_argument(
        "--http-client", action="store_true", help="Use standard Python TLS transport"
    )
    p.add_argument(
        "--initial",
        action="store_true",
        help="Reproduce V6 before the second round of field corrections",
    )
    p.add_argument(
        "--reuse-alignment",
        action="store_true",
        help="Exploratory reuse of a verified square in the selected focus image",
    )
    args = p.parse_args()
    if args.initial and args.reuse_alignment:
        p.error("Select either the initial controller or alignment reuse")
    if args.initial:
        from .agent import Agent
    elif args.reuse_alignment:
        from .memory import Agent
    else:
        from .refined import Agent
    tasks = {TASKS[i - 1] for i in args.tasks}
    samples = [s for s, g in GROUPS.items() if tasks.intersection(g)]
    camera = Sandbox(
        os.environ.pop("SEMTWIN_KEY", ""),
        samples[0],
        args.seed,
        persistent=not args.http_client,
    )
    log = Recorder(args.out)
    policy = Agent(camera, log, args.regions, args.rl, args.claude, args.method)
    rng = random.Random(args.start_seed)
    base = Path(__file__).parent
    weights = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            *list((base / "weights").glob("*")),
            *(base.parent / "v5" / "weights" / (n + ".pt") for n in policy.networks),
        ]
        if p.is_file()
    }
    info = dict(
        version="V6 initial" if args.initial else "V6 final",
        mode="sandbox",
        method=args.method,
        seed=args.seed,
        start_seed=args.start_seed,
        task_ids=args.tasks,
        weights=weights,
        profile=dict(DEFAULTS),
        rl=args.rl,
        reuse_alignment=args.reuse_alignment,
        regions=args.regions,
        claude_requested=args.claude,
        stig=not args.no_stig,
        groups=[],
        setup_s=time.perf_counter() - t0,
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
                policy.begin(
                    sample,
                    (rng.uniform(-170, 170), rng.uniform(-130, 130)),
                    not args.no_stig,
                )
                group["before_search_s"] = time.perf_counter() - t
                for task in GROUPS[sample]:
                    if task in tasks:
                        policy.inspect(task)
                group["total_s"] = time.perf_counter() - t
                write_json(args.out / "run.json", info)
        info["complete"] = True
    finally:
        info.update(total_s=time.perf_counter() - t0, stats=camera.stats)
        write_json(args.out / "run.json", info)
        write_json(args.out / "transport.json", camera.events)
        print("End", info["total_s"], "s", camera.stats, flush=True)


if __name__ == "__main__":
    main()
