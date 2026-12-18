"""No-submit rehearsal of a policy on OUR sandbox (Prompt 3, item 6).

The task's published start controls are applied to a sandbox of the task's specimen (one write, not counted
against the policy), then the policy runs through ``LiveLabSession``. Its answer is recorded, never sent:
``submit`` ends the rehearsal. No challenge is started; the sandbox is closed in a finally.

    python -m lab.live.rehearse --task track-crack --policy nj_fsm --seed 731 --params '{"detect_mode": "grating", ...}'

Output: results/rehearsal/<date>_<task>_<policy>_s<seed>/ with rehearsal.json (actions, time, the answer it
would give, per-frame charging and probe current), frames/ and requests.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..gun_guard import GunGuard
from ..policies import get_policy
from ..session import RunOver
from ..tasks import resolve
from .calibrate import ROOT
from .live_session import LiveLabSession
from .safe_client import SandboxBusy, SandboxClient, ServerDown, SessionLost

GUN = {"gtX", "gtY", "gsX", "gsY"}
SKIP = {"apX", "apY", "scX", "scY"}          # the gun controls are applied: the scored starts misalign the gun


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--policy", default="", help="default: the one in lab/data/live_params.json")
    ap.add_argument("--seed", type=int, default=731)
    ap.add_argument("--specimen", default="", help="sandbox specimen; needed when the task says varies (particle hunts)")
    ap.add_argument("--params", default="{}", help="JSON; merged over lab/data/live_params.json unless --no-live")
    ap.add_argument("--no-live", action="store_true", help="do not start from lab/data/live_params.json")
    ap.add_argument("--quiet-s", type=float, default=120.0, help="operator free this long before we open")
    ap.add_argument("--keep-gun", action="store_true", help="leave the gun aligned as the sandbox opens it (the old rehearsals)")
    args = ap.parse_args(argv)
    task = resolve(args.task)[0]
    live = {} if args.no_live else json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "live_params.json").read_text()).get(task.id, {})
    params = {**live.get("params", {}), **json.loads(args.params)}
    args.policy = args.policy or live.get("policy", "")
    if not args.policy:
        raise SystemExit(f"no policy for {task.id}: give --policy")
    start = json.loads((ROOT / "materials/api/challenges.json").read_text())[task.id]["start"]["controls"]
    out = ROOT / "results" / "rehearsal" / f"{time.strftime('%Y-%m-%d_%H%M')}_{task.id}_{args.policy}{('_' + args.specimen) if args.specimen else ''}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"task": task.id, "policy": args.policy, "seed": args.seed,
                                                 "params": params, "start": start}, indent=1))
    client = SandboxClient(log_path=out / "requests.jsonl", max_rps=8.0)
    client.quiet_s = args.quiet_s
    policy = get_policy(args.policy)
    sess = None
    try:
        specimen = args.specimen or task.specimen
        if specimen == "varies":
            raise SystemExit(f"{task.id}: the specimen varies, give --specimen (mems, asic, soimems, metalens)")
        with client.sandbox(specimen, args.seed) as box:
            client.context = {"block": "rehearsal", "task": task.id}
            box.set(op="set_start", **{k: v for k, v in start.items() if k not in SKIP | (GUN if args.keep_gun else set())})
            sess = LiveLabSession(box, task, out)
            guard = GunGuard(sess)
            print(f"  gun transmission at the start {sess.readouts().get('gunTransmission')}", flush=True)
            try:
                policy(guard, task, np.random.default_rng(args.seed), params)
            except RunOver:
                pass
            sess.save()
            (out / "gun.json").write_text(json.dumps(guard.gun_log, indent=1))
            print(f"  gun {guard.gun_log}", flush=True)
    except (SandboxBusy, SessionLost, ServerDown) as exc:
        print(f"stopped: {type(exc).__name__}: {exc}", flush=True)
        if sess is not None:
            sess.save()
        return 2 if isinstance(exc, SessionLost) else 1
    sub = sess.submission or {}
    ans = sub.get("answer") or {}
    print(f"{task.id}: status {sess.status}, {sess.actions} actions, {sess.t:.1f} s, {sess.n_frames} frames; "
          f"would answer x={ans.get('x')}, y={ans.get('y')}", flush=True)
    charged = [r for r in sess.log if r.get("kind") == "frame" and r.get("charging")]
    if charged:
        print(f"  charging reported on {len(charged)} frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
