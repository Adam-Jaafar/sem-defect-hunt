"""Independent local-only benchmark with native uncorrected column offsets and locked auto procedures."""

import argparse
from pathlib import Path
import random
import tempfile
from time import perf_counter

from ..v5.policy import Recorder, write_json
from ..v6.native_check import TASKS
from ..v6.blind import evaluate
from .controller import Agent, RevisedAgent
from .local import LocalOptics
from .lab import summarize

LOCK = [
    "autoFocus",
    "autoStig",
    "autoLens",
    "autoSource",
    "autoStigCentre",
    "autoContrast",
    "autoBrightness",
    "autoCB",
]
SETUP = """cfg=>{
 const s=window.semApi
 if(location.protocol!=="file:"||s.mode!=="engine")throw Error("Local only")
 s.stream(false)
 const r=s.configure(cfg)
 if(!r.ok)throw Error(JSON.stringify(r))
 if(!cfg.lock.every(k=>r.locked.includes(k)))throw Error("Missing lock")
 if(!s.act("clearHistory").ok)throw Error("Dose reset failed")
 const {stage,focus}=s.readouts()
 return {stage,focus,locked:r.locked}
}"""


def settings(task, seed):
    _, sample, flaw, _, _ = TASKS[task - 1]
    rng = random.Random(271 * seed + 93)
    controls = dict(
        stageX=rng.uniform(-480, 480) * 1.0e-6,
        stageY=rng.uniform(-480, 480) * 1.0e-6,
        focus=rng.uniform(0.0091, 0.0115),
        mag=300,
        rot=0,
        tilt=0,
        apX=0,
        apY=0,
        scX=0,
        scY=0,
        stigX=0,
        stigY=0,
    )
    return dict(
        specimen=sample,
        seed32=seed,
        flaws=[flaw],
        defects=[
            dict(
                id="site",
                anchor="test_lattice" if task == 9 else flaw,
                at=[0, 0, 0],
                size=1,
                skip=[],
                prims=[],
            )
        ],
        start=dict(controls=controls, sample=True, beam=True, vacuum="vac"),
        lock=LOCK,
    )


class ColdOptics(LocalOptics):
    # AutoStig is unavailable. V7 continues with its usual zero setting.
    prepare_taper = None
    locks = LOCK

    def setup(self, task, seed):
        cfg = settings(task, seed)
        cfg["lock"] = list(self.locks)
        public = self._page.evaluate(SETUP, cfg)
        self._last_frame = 0
        stage = public["stage"]
        self._wd = stage["wd"]
        self._focus = public["focus"]
        self._x, self._y = stage["x"] * 1e6, stage["y"] * 1e6
        self._width = 127000 / 300
        self._stig = dict(stigX=0.0, stigY=0.0)
        return public


class StigOnly(ColdOptics):
    """Same start and offsets, allowing a single automatic action."""

    locks = [name for name in LOCK if name != "autoStig"]
    prepare_taper = LocalOptics.prepare_taper


def episode(cam, dest, rep, task, agent_type=Agent):
    name, sample, _, key, _ = TASKS[task - 1]
    seed = 1720000 + 100 * rep + task
    start = perf_counter()
    public = cam.setup(task, seed)
    log = Recorder(dest)
    policy = agent_type(cam, log)
    before = perf_counter()
    policy.begin(sample)
    planned = perf_counter()
    policy.inspect(name)
    end = perf_counter()
    # Only now retrieve the native reference for post hoc evaluation.
    ref = cam._page.evaluate(
        """()=>{const m=semApi.metrics();return {at:m.defects[0].at,truth:m.truth}}"""
    )
    x, h, z = ref["at"]
    row = dict(
        task=task,
        name=name,
        specimen=sample,
        seed=seed,
        start_um=[public["stage"][a] * 1.0e6 for a in ("x", "y")],
        initial=public,
        setup_s=before - start,
        begin_s=planned - before,
        inspect_s=end - planned,
        total_s=end - start,
        site_x_um=x,
        site_height_um=h,
        site_z_um=z,
        size_um=ref["truth"][key] * 1.0e6,
        angle_rad=ref["truth"].get("cone_angle") if task == 9 else None,
    )
    write_json(dest / "evaluator.json", row)
    return evaluate(dest)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--browser")
    parser.add_argument(
        "--tasks", type=int, choices=range(1, 10), nargs="+", default=list(range(1, 10))
    )
    parser.add_argument(
        "--reps", type=int, choices=range(1, 100), nargs="+", default=[1, 2, 3]
    )
    parser.add_argument("--revised", action="store_true")
    parser.add_argument(
        "--manual", action="store_true", help="Taper-only image-driven correction"
    )
    parser.add_argument(
        "--stig-only", action="store_true", help="Unlock autoStig for taper only"
    )
    args = parser.parse_args()
    if args.stig_only and (args.tasks != [9] or args.manual or args.revised):
        parser.error("Use --stig-only with --tasks 9 alone")
    camera_type = StigOnly if args.stig_only else ColdOptics
    policy = RevisedAgent if args.revised else Agent
    if args.manual:
        from .manual import ManualAgent

        if args.tasks != [9] or args.revised:
            parser.error("Use --manual with --tasks 9 only")
        policy = ManualAgent
    with camera_type(args.engine, "mems", 2318, args.browser) as cam:
        for rep in args.reps:
            for task in args.tasks:
                f = args.out / f"R{rep:02}" / f"T{task:02}"
                if f.exists():
                    evaluate(f)
                    continue
                f.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=f.parent) as d:
                    p = Path(d) / "case"
                    row = episode(cam, p, rep, task, policy)
                    p.rename(f)
                print(
                    "Result",
                    rep,
                    task,
                    row["hit"],
                    row["frames"],
                    round(row["total_s"], 2),
                    flush=True,
                )
                summarize(args.out)
        write_json(
            args.out / "batch.json",
            dict(tasks=args.tasks, reps=args.reps, stats=cam.stats, locks=cam.locks),
        )


if __name__ == "__main__":
    main()
