"""Play ONE practice problem (try-hunt-*, 0 points) with the policy of its scored twin, under the scored budget, and send one answer.

Approved by Yilong on 16 Dec for practice problems only. A scored hunt can not be started or answered from here: the guard sits
on the HTTP client and refuses, before anything is sent, every request that names another challenge and every write to a
session this process did not open for the practice problem.

    python -m lab.live.practice_run --challenge try-hunt-track-crack [--params JSON] [--quiet-s 120]

Output: results/practice/<date>_<challenge>_<operator file>/ (rehearsal.json with the verdict, gun.json, frames).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..gun_guard import GunGuard
from ..policies import get_policy
from ..session import RunOver
from ..tasks import load_tasks
from .calibrate import ROOT
from .live_session import LiveLabSession
from .safe_client import Sandbox, SandboxBusy, SandboxClient, ServerDown, SessionLost

PRACTICE = re.compile(r"^try-hunt-[a-z-]+$")
COL_SPEC = {"hunt-track-crack": "asic", "hunt-track-short": "asic", "hunt-pad-crack": "soimems", "hunt-gap-particle": "soimems",
            "hunt-particle-find": "varies", "hunt-particle-size": "varies"}      # metalens hunts: no prelude


class Blocked(RuntimeError):
    pass


class PracticeGuard:
    """Wraps ``client.request``. Allowed: reads; start / restart of the one practice id; writes to its own session.
    score_run uses the same guard with the scored pattern and ``verbs=("start",)``: no restart, no other id."""

    def __init__(self, http: Any, cid: str, pattern: re.Pattern = PRACTICE, verbs: tuple = ("start", "restart")) -> None:
        if not pattern.match(cid):
            raise Blocked(f"{cid!r} is not allowed here")
        self.cid, self.sid, self._send, self.verbs = cid, None, http.request, verbs
        http.request = self.request

    def request(self, method: str, path: str, **kw: Any) -> Any:
        p = path.split("?", 1)[0].strip("/").split("/")
        if method.upper() != "GET":
            if p[:2] == ["v1", "challenges"]:
                if len(p) != 4 or p[2] != self.cid or p[3] not in self.verbs:
                    raise Blocked(f"{method} {path}")
            elif p[:2] == ["v1", "sessions"]:
                if len(p) < 4 or self.sid is None or p[2] != self.sid:
                    raise Blocked(f"{method} {path}")
            else:
                raise Blocked(f"{method} {path}")
        return self._send(method, path, **kw)


class PracticeLabSession(LiveLabSession):
    def __init__(self, box: Any, task: Any, cid: str, out: Path | None = None) -> None:
        if not PRACTICE.match(cid) or cid != "try-" + task.id:
            raise Blocked(f"practice {cid!r} does not match the task {task.id!r}")
        super().__init__(box, task, out, allow_scored=True)

    def submit(self, x: float | None = None, y: float | None = None, value: float | None = None) -> dict[str, Any]:
        self._require_open()
        answer = {k: float(v) for k, v in (("x", x), ("y", y), ("value", value)) if v is not None}
        self.submission = {"answer": answer, "t": round(self.t, 2), "wall_t": round(self.wall_t, 2), "actions": self.actions + 1,
                           "controls": {k: self.controls.get(k) for k in ("stageX", "stageY", "mag", "focus", "stigX", "stigY", "hv", "spot", "detector")}}
        self.actions += 1
        try:  # practice only: the server's own clock of this run (the t of the score), one extra read
            run = (self.box.state() or {}).get("run") or {}
            self.submission["server_t"] = run.get("time_used")
        except Exception as e:  # never let the measurement stop the answer
            self.submission["server_t"] = f"error {type(e).__name__}"
        ratios = [float(q) for q in os.environ.get("NJ_SIZE_PROBE", "").split(",") if q.strip()] if value is not None else []
        if ratios:
            # Practice-only calibration of the size reading (never in score_run): answer value*ratio in turn until one
            # is judged correct or the attempts run out; every verdict brackets truth/value (4 % tolerance).
            tries = []
            for q in ratios:
                a = {"value": float(value) * q}
                r = self.box._c.call("submit", lambda: self.box._s.submit(**a))
                tries.append({"ratio": q, "value": a["value"], "response": r})
                self._note("submit", **a, response=r, probe_ratio=q)
                if (r or {}).get("correct") or not (r or {}).get("attempts_left"):
                    break
            self.submission["probe"] = tries
            self.submission["response"] = next((t["response"] for t in tries if t["ratio"] == 1.0), tries[0]["response"])
        else:
            r = self.box._c.call("submit", lambda: self.box._s.submit(**answer))
            self.submission["response"] = r
            self._note("submit", **answer, response=r)
        self.status = "submitted"
        raise RunOver("submitted")

    def give_up(self) -> None:
        self.status = "no-answer"
        raise RunOver(self.status)


FLAG_KEYS = ("coat", "jie_column", "prepared", "prep_target", "prep_mag", "col_align", "col_align_version", "col_align_xy", "col_align_mag",
             "col_align_dwell", "col_align_res")


def add_flag_args(ap: argparse.ArgumentParser) -> None:
    """The prelude options, shared by practice_run and score_run. Unset options come from live_params "flags"."""
    ap.add_argument("--coat", default=None, choices=("c", "au", "pt", "none"),
                    help="coat prelude first (lab/live/coat.py, after Jie Fan): vent, coat, pump, beam on; c = 20 nm carbon")
    ap.add_argument("--jie-column", action="store_true", default=None,
                    help="Jie Fan's column.align (lab/jie: gun, aperture, stigmator centre, focus, stigmators) in place of col_align")
    ap.add_argument("--prepared", action="store_true", default=None,
                    help="Mengkun's PreparedCalibrator v2.2.1 (main) at 5000x before the policy, stig_points=0")
    ap.add_argument("--prep-target", action="store_true", default=None,
                    help="Mengkun's v2.2.1 calibrator on the zoomed candidate, in place of fine_focus + stig")
    ap.add_argument("--prep-mag", type=float, default=None,
                    help="with --prep-target: align at least at this magnification (stigmators need >= 5000x), then back")
    ap.add_argument("--col-align", action="store_true", default=None,
                    help="stigmator prelude (lab/col_align.py) after the gun, then the policy with stig_points=0")
    ap.add_argument("--col-align-version", type=int, default=None, choices=(1, 3),
                    help="with --col-align: 1 = lab/col_align.py, 3 = lab/col_align3.py (rounds of capped corrections)")
    ap.add_argument("--col-align-xy", default=None,
                    help="with --col-align-version 3: another alignment site in um, written --col-align-xy=x,y (default: the site of the specimen)")
    ap.add_argument("--col-align-mag", type=float, default=None,
                    help="with --col-align-version 3: magnification of the focal series (default 2000)")
    ap.add_argument("--col-align-dwell", type=float, default=None,
                    help="with --col-align-version 3: dwell of the series in seconds, e.g. 3e-7 (default 1e-6); less dose, less charging")
    ap.add_argument("--col-align-res", default=None,
                    help="with --col-align-version 3: resolution of the series, e.g. 512x384 (default 1024x768)")


def resolve_flags(live: dict, args: Any) -> dict:
    flags = {"coat": None, "jie_column": False, "prepared": False, "prep_target": False, "prep_mag": 0.0, "col_align": False, "col_align_version": 1,
             "col_align_xy": None, "col_align_mag": None, "col_align_dwell": None, "col_align_res": None,
             **(live.get("flags") or {})}
    for k in FLAG_KEYS:
        v = getattr(args, k, None)
        if v is not None:
            flags[k] = v
    return flags


OWN_COLUMN = ("jie_gap",)
_PASS = (RunOver, SandboxBusy, SessionLost, ServerDown, Blocked)


def _prelude_failed(out: Path, name: str, exc: BaseException) -> None:
    """Log a failed prelude (to <name>_error.json and stdout); the caller goes on with the policy."""
    import traceback  # noqa: PLC0415

    (out / f"{name}_error.json").write_text(json.dumps({"error": repr(exc)[:300], "trace": traceback.format_exc()[-2000:]},
                                                       indent=1))
    print(f"  {name} failed: {type(exc).__name__}: {exc} -> the policy runs without it", flush=True)


def play(flags: dict, task: Any, policy: str, params: dict, sess: Any, gun: Any, raw: Any, out: Path) -> None:
    """Everything after the start: the optional preludes and hooks, then the policy until it answers or the run ends.
    The same code for practice and scored runs."""
    spec = COL_SPEC.get(task.id)
    if policy in OWN_COLUMN:                     # the policy aligns the column itself: no column prelude before it
        flags = {**flags, "prepared": False, "col_align": False, "prep_target": False, "jie_column": False}
    if flags.get("jie_column"):                  # one column alignment only
        flags = {**flags, "col_align": False, "prepared": False}
    prep_mag = float(flags.get("prep_mag") or 0.0)
    try:
        if flags.get("coat") and flags["coat"] != "none":
            from .coat import coat  # noqa: PLC0415

            sess.phase = "coat"
            t0 = sess.t
            info = coat(sess, flags["coat"])
            info["clock_s"] = round(sess.t - t0, 1)
            (out / "coat.json").write_text(json.dumps(info, indent=1, default=str))
            print(f"  coat {json.dumps(info, default=str)}", flush=True)
    except _PASS:
        raise
    except Exception as exc:  # noqa: BLE001  (a prelude must never cost the policy its run)
        _prelude_failed(out, "coat", exc)

    try:
        if flags.get("jie_column"):
            from ..jie import beam, column  # noqa: PLC0415
            from ..policies.jie_gap import Throttled, sync  # noqa: PLC0415

            jt = {"hunt-gap-particle": "gap-particle"}.get(task.id, task.id.replace("hunt-", ""))
            if jt in column.TASKS:
                sess.phase = "jie_column"
                t0 = time.time()
                th = Throttled(sess.box)
                steady = beam.Steady(th, note=lambda m: print(m, flush=True))
                col = column.align(steady, jt, actions=sess.actions, out=out, fine_rounds=int(flags.get("jie_column_fine_rounds") or 4),
                                   narrow=bool(flags.get("jie_column_narrow")))
                sess.actions += int(col.get("actions") or 0)
                if col.get("ok"):
                    steady.set(stigX=col["stigX"], stigY=col["stigY"], focus=col["focus"])
                    sess.actions += 1
                    params["stig_points"] = 0
                sync(sess, th)
                sess.controls.update(sess.get())
                col["wall_s"] = round(time.time() - t0, 1)
                (out / "jie_column.json").write_text(json.dumps(col, indent=1, default=str))
                print("  jie_column", {k: v for k, v in col.items() if k in ("ok", "sure", "spec", "rms", "why", "actions", "wall_s")}, flush=True)
    except _PASS:
        raise
    except Exception as exc:  # noqa: BLE001  (a prelude must never cost the policy its run)
        _prelude_failed(out, "jie_column", exc)

    try:
        if flags.get("prepared") and spec:
            import sys  # noqa: PLC0415
            sys.path.insert(0, str(Path.home() / "nano_jacket/wt-main/src"))      # main at 2354631: v2.2.1
            from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: PLC0415
            from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: PLC0415

            gun.align_gun()
            rot = float(sess.get().get("rot", 0.0))
            sess.phase = "prepared"
            sess.set(hv=params.get("hunt_hv", 5500), spot=params.get("hunt_spot", 5), detector=params.get("detector_name", "bse"),
                     tilt=0.0, srot=math.atan2(math.sin(-rot), math.cos(-rot)), bsX=0.0, bsY=0.0, mag=5000.0)
            als = LiveAlignmentSession(raw)
            cal = PreparedCalibrator(remedy="coat", survey_mag=200.0)        # coating is locked only in cone-angle (no prelude there)
            t0 = time.time()
            res = cal.align_column(als)
            sess.actions += int(als.cost.writes)        # the server counts them against the 150 actions
            sess.controls.update(sess.get())
            info = {"status": getattr(cal.last_result, "status", None), "stigmation": getattr(cal.last_result, "stigmation", None),
                    "writes": als.cost.writes, "frames": als.cost.frames, "wall_s": round(time.time() - t0, 1),
                    "stig": [sess.controls.get("stigX"), sess.controls.get("stigY")], "focus": sess.controls.get("focus")}
            (out / "prepared.json").write_text(json.dumps(info, indent=1, default=str))
            print(f"  prepared {json.dumps(info, default=str)[:300]}", flush=True)
            if info["status"] == "ready":
                params["stig_points"] = 0
    except _PASS:
        raise
    except Exception as exc:  # noqa: BLE001  (a prelude must never cost the policy its run)
        _prelude_failed(out, "prepared", exc)

    try:
        if flags.get("col_align") and spec:
            version = int(flags.get("col_align_version") or 1)
            kw = {}
            if version == 3:
                from ..col_align3 import align_column  # noqa: PLC0415

                if flags.get("col_align_xy"):
                    kw["xy"] = tuple(float(v) for v in str(flags["col_align_xy"]).split(","))
                if flags.get("col_align_mag"):
                    kw["mag"] = float(flags["col_align_mag"])
                if flags.get("col_align_dwell"):
                    kw["dwell"] = float(flags["col_align_dwell"])
                if flags.get("col_align_res"):
                    kw["res"] = str(flags["col_align_res"])
            else:
                from ..col_align import align_column  # noqa: PLC0415

            gun.align_gun()
            sess.phase = "col_align"
            info = align_column(gun, spec, **kw)
            info["version"] = version
            (out / "col_align.json").write_text(json.dumps(info, indent=1, default=str))
            print(f"  col_align {json.dumps(info, default=str)[:300]}", flush=True)
            if info.get("ok"):
                params["stig_points"] = 0
    except _PASS:
        raise
    except Exception as exc:  # noqa: BLE001  (a prelude must never cost the policy its run)
        _prelude_failed(out, "col_align", exc)

    try:
        if flags.get("prep_target"):
            import sys  # noqa: PLC0415
            sys.path.insert(0, str(Path.home() / "nano_jacket/wt-main/src"))      # main at 2354631: v2.2.1
            from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: PLC0415
            from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: PLC0415

            def prep_target():
                try:
                    return _prep_target()
                except _PASS:
                    raise
                except Exception as exc:  # noqa: BLE001
                    _prelude_failed(out, "prep_target_hook", exc)
                    return {"status": "error", "error": repr(exc)[:200]}

            def _prep_target():
                als = LiveAlignmentSession(raw)
                cal = PreparedCalibrator(remedy="coat", find_patch=False, return_to_start=False)
                t0 = time.time()
                m0 = float(sess.controls.get("mag") or 0.0)
                up = prep_mag > m0 > 0
                if up:      # v2.2.1 skips the stigmators below 5000x: align above it on the same field, then go back
                    sess.set(mag=float(prep_mag))
                cal.align_column(als)
                sess.actions += int(als.cost.writes)        # the server counts them against the budget
                if up:
                    sess.set(mag=m0)
                sess.controls.update(sess.get())
                r = cal.last_result
                info = {"status": getattr(r, "status", None), "stigmation": getattr(r, "stigmation", None),
                        "writes": als.cost.writes, "frames": als.cost.frames, "wall_s": round(time.time() - t0, 1),
                        "mag": sess.controls.get("mag"), "align_mag": prep_mag if up else m0,
                        "focus": sess.controls.get("focus"), "stig": [sess.controls.get("stigX"), sess.controls.get("stigY")]}
                (out / "prep_target.json").write_text(json.dumps(info, indent=1, default=str))
                print(f"  prep_target {json.dumps(info, default=str)[:300]}", flush=True)
                return info

            gun.prep_target = prep_target
            params["prep_target"] = True
    except _PASS:
        raise
    except Exception as exc:  # noqa: BLE001  (a prelude must never cost the policy its run)
        _prelude_failed(out, "prep_target", exc)

    try:
        get_policy(policy)(gun, task, np.random.default_rng(0), params)
    except RunOver:
        pass
    (out / "gun.json").write_text(json.dumps(gun.gun_log, indent=1))
    print(f"  gun {gun.gun_log}", flush=True)


def main(argv: list[str] | None = None) -> int:
    from semtwin import Session

    ap = argparse.ArgumentParser()
    ap.add_argument("--challenge", required=True)
    ap.add_argument("--params", default="{}", help="JSON merged over lab/data/live_params.json")
    ap.add_argument("--quiet-s", type=float, default=120.0)
    ap.add_argument("--policy", default=None, help="practice only: another policy than live_params (e.g. jie_gap)")
    add_flag_args(ap)
    args = ap.parse_args(argv)
    cid = args.challenge
    if not PRACTICE.match(cid):
        print(f"refused: {cid!r} is not a practice problem")
        return 3
    task = load_tasks()[cid[len("try-"):]]
    live = json.loads(Path(os.environ.get("NJ_LIVE_PARAMS") or Path(__file__).resolve().parents[1] / "data" / "live_params.json").read_text()).get(task.id, {})
    params = {**live.get("params", {}), **json.loads(args.params)}
    flags = resolve_flags(live, args)
    if os.environ.get("NJ_FLAGS"):              # practice only: try other prelude flags without editing live_params
        flags.update(json.loads(os.environ["NJ_FLAGS"]))
    op = Path(os.environ.get("NJ_ENV_FILE", ".env")).name.split(".")[-1]
    out = ROOT / "results" / "practice" / f"{time.strftime('%Y-%m-%d_%H%M')}_{cid}_{op}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"challenge": cid, "policy": args.policy or live.get("policy"), "params": params, "flags": flags},
                                                indent=1))
    client = SandboxClient(log_path=out / "requests.jsonl", max_rps=8.0)
    client.quiet_s = args.quiet_s
    client.context = {"block": "practice", "task": cid}
    http = client._client
    guard = PracticeGuard(http, cid)
    sess = raw = None
    try:
        client.wait_until_free()
        track = client.call("track", lambda: http.request("GET", "/v1/challenges").json(), idempotent=True)
        entry = next(e for e in track["challenges"] if e["id"] == cid)
        if not str(entry["title"]).startswith("Practice") or entry["status"] == "open":
            raise Blocked(f"{cid}: title {entry['title']!r}, status {entry['status']!r}")
        verb = "start" if entry["status"] == "available" else "restart"
        r = client.call(verb, lambda: http.request("POST", f"/v1/challenges/{cid}/{verb}").json(), retries=3)
        got = r["challenge"] if isinstance(r.get("challenge"), dict) else {"id": r.get("challenge")}
        if got.get("id") != cid:
            raise Blocked(f"the server opened {got.get('id')!r}")
        guard.sid = str(r["id"])
        raw = Session(http, r["id"], got.get("clock"), got)
        sess = PracticeLabSession(Sandbox(client, raw), task, cid, out)
        gun = GunGuard(sess)
        print(f"  {verb}; gun transmission at the start {sess.readouts().get('gunTransmission')}", flush=True)
        play(flags, task, args.policy or live.get("policy", "nj_fsm"), params, sess, gun, raw, out)
    except (SandboxBusy, SessionLost, ServerDown, Blocked) as exc:
        print(f"stopped: {type(exc).__name__}: {exc}", flush=True)
        return 2 if isinstance(exc, SessionLost) else 1
    finally:
        if sess is not None:
            sess.save()
        if raw is not None and not ((sess.submission or {}).get("response") or {}).get("correct"):
            try:                                     # a run left open keeps its slot and its clock
                client.call("give_up", raw.give_up, retries=2)
            except Exception as exc:  # noqa: BLE001
                print(f"  give-up: {type(exc).__name__}", flush=True)
    sub = sess.submission or {}
    print(f"{cid}: {sess.status}, {sess.actions} actions, {sess.t:.1f} s clock, {sess.wall_t:.1f} s wall, server t {(sess.submission or {}).get('server_t')}, {sess.n_frames} frames; "
          f"answer {sub.get('answer')}; verdict {sub.get('response')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
