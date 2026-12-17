"""Start ONE scored challenge and play it with its lab policy (Prompt 5). Requires Yilong's written approval
("批准开始 <challenge id>") for that id in the current message; the id must be given twice (--approved and the
environment variable NJ_APPROVED), so that no default or typo can start a run.

    NJ_APPROVED=hunt-pad-crack python -m lab.live.score_run --challenge hunt-pad-crack --approved hunt-pad-crack

Output: results/scored/<date>_<challenge>/ with rehearsal.json (actions, time, answer, server response) and frames.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--approved", required=True)
    ap.add_argument("--params", default="{}", help="JSON merged over lab/data/live_params.json")
    args = ap.parse_args(argv)
    cid = args.challenge
    if not (cid == args.approved == os.environ.get("NJ_APPROVED")) or not cid.startswith("hunt-"):
        print(f"refused: --challenge {cid!r}, --approved {args.approved!r}, NJ_APPROVED {os.environ.get('NJ_APPROVED')!r}")
        return 3
    from ..gun_guard import GunGuard
    from ..policies import get_policy
    from ..session import RunOver
    from ..tasks import load_tasks
    from .safe_client import Sandbox, SandboxClient
    from .scored import ScoredLabSession

    task = load_tasks()[cid]
    live = json.loads((ROOT / "lab" / "data" / "live_params.json").read_text()).get(cid, {})
    params = {**live.get("params", {}), **json.loads(args.params)}
    policy = get_policy(live.get("policy", "nj_fsm"))
    out = ROOT / "results" / "scored" / f"{time.strftime('%Y-%m-%d_%H%M')}_{cid}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"challenge": cid, "policy": live.get("policy"), "params": params}, indent=1))
    client = SandboxClient(log_path=out / "requests.jsonl", max_rps=8.0)
    client.context = {"block": "scored", "task": cid}
    raw = client.call("start", lambda: client._client.start(cid))
    box = Sandbox(client, raw)
    sess = ScoredLabSession(box, task, args.approved, out)
    guard = GunGuard(sess)                   # every scored start has the gun controls at 0 and autoSource locked
    try:
        policy(guard, task, np.random.default_rng(0), params)
    except RunOver:
        pass
    finally:
        sess.save()
        (out / "gun.json").write_text(json.dumps(guard.gun_log, indent=1))
    print(json.dumps({"status": sess.status, "actions": sess.actions, "t": round(sess.t, 1),
                      "submission": sess.submission}, default=str, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
