"""Acquire one new run per explicitly requested practice task. No scoring or answering."""

from pathlib import Path
import argparse, os, time, getpass
from .practice import Instrument, verify_evidence
from .controller import Agent
from ..v5.policy import Recorder, write_json
from ..v5.experts import TASKS


def run_one(
    key,
    n,
    out,
    *,
    end=False,
    review=False,
    operator="SEM_JEPA_Yichen",
    team="Nano_jacket",
):
    folder = out / f"T{n:02}"
    if folder.exists():
        raise FileExistsError("Existing evidence. Use a new directory for new work.")
    t = time.perf_counter()
    c = Instrument(key, n, out, allow_end=end, operator=operator, team=team)
    out.mkdir(parents=True, exist_ok=True)
    try:
        brief = c.open()
        opened = time.perf_counter()
        log = Recorder(folder)
        write_json(folder / "brief.json", brief)
        print("Practice", n, brief["title"], flush=True)
        info = dict(
            version="V8",
            challenge=c.ident,
            mode="zero-point practice",
            owner=c._owner,
            initial=c.initial,
            brief=brief["brief"],
            complete=False,
            before=brief["attempts_left"],
            status="open",
            setup_s=opened - t,
        )
        write_json(folder / "run.json", info)
        info["source"] = c.align_source()
        info["source_s"] = time.perf_counter() - opened
        write_json(folder / "run.json", info)
        agent = Agent(c, log)
        agent.begin(brief["specimen"])
        survey = time.perf_counter()
        row = agent.inspect(TASKS[n - 1])
        ready = time.perf_counter()
        info.update(
            complete=True,
            usage=c.usage,
            stats=c.stats,
            survey_s=survey - opened - info["source_s"],
            inspect_s=ready - survey,
            decision_s=ready - t,
            total_s=ready - t,
        )
        write_json(folder / "transport.json", c.events)
        write_json(folder / "run.json", info)
        verify_evidence(folder)
        print(
            "Decision",
            n,
            row["result"],
            row.get("repeat"),
            len(log.frames),
            "frames",
            round(ready - t, 2),
            "s",
            flush=True,
        )
        if end:
            if (
                review
                and input("End saved zero-point run? [end/keep] ").strip() != "end"
            ):
                return
            started = time.perf_counter()
            status = c.end_saved(folder)
            done = time.perf_counter()
            info.update(
                status=status,
                usage=c.usage,
                close_s=done - started,
                review_s=started - ready,
                total_s=done - t,
            )
            write_json(folder / "run.json", info)
            print("Saved and closed", n, status, round(done - t, 2), flush=True)
    finally:
        write_json(
            (folder if folder.exists() else out)
            / ("transport.json" if folder.exists() else f"failed{n:02}.json"),
            c.events,
        )
        c.shutdown()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--practice", required=True, action="store_true")
    p.add_argument("--tasks", type=int, nargs="+", choices=range(1, 10), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--end-saved",
        action="store_true",
        help="Publicly mark each saved zero-point run abandoned to release its session",
    )
    p.add_argument(
        "--review", action="store_true", help="Ask before each end operation"
    )
    p.add_argument("--operator", default="SEM_JEPA_Yichen")
    p.add_argument("--team", default="Nano_jacket")
    args = p.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or (
        not args.end_saved and len(args.tasks) > 2
    ):
        p.error("Select distinct tasks, max two open runs")
    key = os.environ.pop("SEMTWIN_KEY", "") or getpass.getpass("Agent key: ")
    for n in args.tasks:
        run_one(
            key,
            n,
            args.out,
            end=args.end_saved,
            review=args.review,
            operator=args.operator,
            team=args.team,
        )


if __name__ == "__main__":
    main()
