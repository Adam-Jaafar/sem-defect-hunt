"""V7 live instrument access is restricted to a newly created, unscored sandbox."""

import argparse
import os
from pathlib import Path
from time import perf_counter


def main():
    launch = perf_counter()
    from ..v5.planner import GROUPS, TASKS
    from ..v5.policy import Recorder, write_json
    from ..v6.optics import DEFAULTS, Sandbox
    from .sandbox import TaperSandbox, TickSandbox
    from .controller import Agent, RevisedAgent

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sandbox", required=True, action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=75413)
    p.add_argument(
        "--tasks", nargs="+", type=int, choices=range(1, 10), default=list(range(1, 10))
    )
    p.add_argument("--http-client", action="store_true")
    p.add_argument("--max-detail", type=int, choices=range(1, 10))
    p.add_argument(
        "--initial-optics",
        action="store_true",
        help="Use zero stigmation also for taper.",
    )
    p.add_argument(
        "--sync-waits",
        action="store_true",
        help="Round the requested sweep time up to the next 50 ms interval",
    )
    p.add_argument(
        "--revised", action="store_true", help="Use the optional verification changes"
    )
    opt = p.parse_args()
    if opt.sync_waits and opt.initial_optics:
        p.error("Use the release optics for timing comparisons")
    tasks = {TASKS[i - 1] for i in opt.tasks}
    samples = [
        (j, s)
        for j, (s, targets) in enumerate(GROUPS.items())
        if tasks.intersection(targets)
    ]
    j0, s0 = samples[0]
    cam = (
        Sandbox
        if opt.initial_optics
        else (TickSandbox if opt.sync_waits else TaperSandbox)
    )(
        os.environ.pop("SEMTWIN_KEY", ""),
        s0,
        opt.seed + j0,
        persistent=not opt.http_client,
    )
    log = Recorder(opt.out)
    policy = (RevisedAgent if opt.revised else Agent)(cam, log, opt.max_detail)
    info = dict(
        mode="sandbox",
        version="V7",
        taper_alignment=not opt.initial_optics,
        method=policy.name,
        sync_waits=opt.sync_waits,
        seed=opt.seed,
        task_ids=opt.tasks,
        profile=dict(DEFAULTS),
        groups=[],
        setup_s=perf_counter() - launch,
        complete=False,
        detail_limit=opt.max_detail,
    )
    try:
        with cam:
            for j, sample in samples:
                start = perf_counter()
                if j != j0:
                    cam.switch(sample, opt.seed + j)
                group = dict(sample=sample, switch_s=perf_counter() - start)
                info["groups"].append(group)
                policy.begin(sample)
                group["before_search_s"] = perf_counter() - start
                for name in GROUPS[sample]:
                    if name in tasks:
                        policy.inspect(name)
                group["total_s"] = perf_counter() - start
                write_json(opt.out / "run.json", info)
        info["complete"] = True
    finally:
        info.update(total_s=perf_counter() - launch, stats=cam.stats)
        write_json(opt.out / "run.json", info)
        write_json(opt.out / "transport.json", cam.events)
        print("Finished", info["total_s"], cam.stats)


if __name__ == "__main__":
    main()
