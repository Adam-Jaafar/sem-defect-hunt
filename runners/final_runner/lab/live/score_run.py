"""Start ONE scored challenge and play it with the same code as the practice runs (Prompt 5). Requires Yilong's written
approval ("approve start <challenge id>") for that id in the current message; the id must be given twice (--approved and the
environment variable NJ_APPROVED), so that no default or typo can start a run.

    NJ_APPROVED=hunt-pad-crack python -m lab.live.score_run --challenge hunt-pad-crack --approved hunt-pad-crack

Same flow as lab/live/practice_run.py, through its play(): quiet window on the operator, start (never restart), gun guard,
the preludes and hooks from live_params "flags" (or the command line), then the policy. Differences: the request guard
allows only the approved id and its own session, and only "start"; the run is never given up; if the policy itself
fails before answering a locate task, the current stage position is sent (a guess scores no less than no answer). If
the connection is lost, the run stays open: run again with --resume (same approval) to continue it.

Output: results/scored/<date>_<challenge>_<operator file>/ with rehearsal.json, config.json, gun.json and frames.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                                  # results/ goes here
PARAMS = Path(os.environ.get("NJ_LIVE_PARAMS") or Path(__file__).resolve().parents[1] / "data" / "live_params.json")   # the same file practice_run reads; NJ_LIVE_PARAMS selects another set (fast variant)
SCORED = re.compile(r"^hunt-[a-z-]+$")


def fallback_value(cid: str, params: dict) -> float | None:
    """Last-resort answer for a measure hunt whose policy failed: the prior of the task (a guess scores no less than
    no answer). None where there is no meaningful prior."""
    if cid == "hunt-cone-angle":
        return float(params.get("prior_angle_rad", 0.122))            # 7 deg, the middle of the 4-10 deg range
    if cid == "hunt-particle-size":
        return float(params.get("d_expect_um", 6.0)) * 1e-6           # metres
    return None


def last_resort(sess, task, cid: str, params: dict) -> None:
    """Answer a run that has none: the stage position for a locate task, the prior for a measure task. A scored run
    never stays open until 600 s (no answer scores 0 and holds the operator). Never raises; give_up is never sent."""
    from ..session import RunOver  # noqa: PLC0415

    if sess is None or sess.submission is not None:
        return
    if sess.status != "running":
        print(f"  no answer at status {sess.status!r}: last-resort answer", flush=True)
        sess.status = "running"                   # a local stop only; the server still has the run open
    try:
        if task.answer == "locate":
            c = sess.get()
            sess.submit(x=float(c["stageX"]), y=float(c["stageY"]))
        elif fallback_value(cid, params) is not None:
            sess.submit(value=fallback_value(cid, params))
    except RunOver:
        pass
    except Exception as exc:  # noqa: BLE001  (the server may refuse it: over budget or closed)
        print(f"  last-resort answer failed: {type(exc).__name__}: {exc}", flush=True)


def main(argv: list[str] | None = None) -> int:
    from .practice_run import add_flag_args

    ap = argparse.ArgumentParser()
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--approved", required=True)
    ap.add_argument("--params", default="{}", help="JSON merged over lab/data/live_params.json")
    ap.add_argument("--quiet-s", type=float, default=120.0)
    ap.add_argument("--resume", action="store_true", help="continue this operator's open run of the challenge")
    add_flag_args(ap)
    args = ap.parse_args(argv)
    cid = args.challenge
    if not (cid == args.approved == os.environ.get("NJ_APPROVED")) or not SCORED.match(cid):
        print(f"refused: --challenge {cid!r}, --approved {args.approved!r}, NJ_APPROVED {os.environ.get('NJ_APPROVED')!r}")
        return 3
    from semtwin import Session

    from ..gun_guard import GunGuard
    from ..session import RunOver
    from ..tasks import load_tasks
    from .practice_run import Blocked, PracticeGuard, play, resolve_flags
    from .safe_client import Sandbox, SandboxBusy, SandboxClient, ServerDown, SessionLost
    from .scored import ScoredLabSession

    task = load_tasks()[cid]
    live = json.loads(PARAMS.read_text()).get(cid, {})
    params = {**live.get("params", {}), **json.loads(args.params)}
    flags = resolve_flags(live, args)
    op = Path(os.environ.get("NJ_ENV_FILE", ".env")).name.split(".")[-1]
    out = ROOT / "results" / "scored" / f"{time.strftime('%Y-%m-%d_%H%M')}_{cid}_{op}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"challenge": cid, "policy": live.get("policy"), "params": params, "flags": flags,
                                                 "resume": args.resume, "params_file": str(PARAMS)}, indent=1))
    client = SandboxClient(log_path=out / "requests.jsonl", max_rps=8.0)
    client.quiet_s = args.quiet_s
    client.context = {"block": "scored", "task": cid}
    http = client._client
    guard = PracticeGuard(http, cid, pattern=SCORED, verbs=("start",))
    sess = raw = None
    try:
        if not args.resume:
            client.wait_until_free()             # no session of this operator for the quiet window
        track = client.call("track", lambda: http.request("GET", "/v1/challenges").json(), idempotent=True)
        entry = next(e for e in track["challenges"] if e["id"] == cid)
        ok = entry["status"] == "open" if args.resume else entry["status"] == "available"
        if not ok or str(entry["title"]).startswith("Practice"):
            raise Blocked(f"{cid}: title {entry['title']!r}, status {entry['status']!r}, resume {args.resume}")
        r = client.call("start", lambda: http.request("POST", f"/v1/challenges/{cid}/start").json(), retries=3)
        got = r["challenge"] if isinstance(r.get("challenge"), dict) else {"id": r.get("challenge")}
        if got.get("id") != cid:
            raise Blocked(f"the server opened {got.get('id')!r}")
        guard.sid = str(r["id"])
        raw = Session(http, r["id"], got.get("clock"), got)
        sess = ScoredLabSession(Sandbox(client, raw), task, args.approved, out)
        gun = GunGuard(sess)                 # every scored start has the gun controls at 0 and autoSource locked
        print(f"  start; gun transmission at the start {sess.readouts().get('gunTransmission')}; flags {flags}", flush=True)
        try:
            play(flags, task, live.get("policy", "nj_fsm"), params, sess, gun, raw, out)
        except (SandboxBusy, SessionLost, ServerDown, Blocked):
            raise
        except Exception as exc:  # noqa: BLE001  (a policy bug must not leave a locate run without an answer)
            (out / "policy_error.txt").write_text(traceback.format_exc())
            print(f"  policy error {type(exc).__name__}: {exc}", flush=True)
        last_resort(sess, task, cid, params)      # after a crash, a give-up or a normal return without an answer
    except (SandboxBusy, SessionLost, ServerDown, Blocked) as exc:
        print(f"stopped: {type(exc).__name__}: {exc}", flush=True)
        if raw is not None and (sess is None or sess.submission is None):
            print("  the run is still open: run again with --resume and the same approval to continue it", flush=True)
        return 2 if isinstance(exc, SessionLost) else 1
    finally:
        if sess is not None:
            sess.save()                          # never give up a scored run
    sub = sess.submission or {}
    print(json.dumps({"challenge": cid, "status": sess.status, "actions": sess.actions, "t": round(sess.t, 1),
                      "wall_t": round(sess.wall_t, 1), "answer": sub.get("answer"), "verdict": sub.get("response")},
                     default=str, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
