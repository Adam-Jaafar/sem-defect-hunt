"""gap-particle with Jie Fan's chain (lab/jie, copied unchanged from jie-hackathon3-practice-agent 088844a).

His order, as in his run_practice.py for gap-particle (no coat):
  beam.Steady (re-aligns the gun after a picture with a lost beam) -> column.align (gun, aperture, stigmator centre,
  focus, both stigmators at the known place of the chip) -> the stigmators and focus found -> column.Undrift (charge
  drift taken off every stage position) -> grain.solve (overview, both combs at 1250x, a closer look at each candidate,
  focus on the grain, answer at >= 15 px).
His live practice record (report/practice_runs.csv): grain 3 of 4, the last 3 right; our own chain had no right answer.

It works on the raw semtwin Session of the run (the class his code was written for), through a proxy that sends every
request through our client: our rate limit, retries and the practice / scored guards on the http layer stay in force.
The answer goes through our session's submit (the same one-answer rule and logging as every policy). A sighting that is
"not sure" is still sent, as his agent sends a held answer when no other solver is sure; with no sighting, no answer.
"""
from __future__ import annotations

import json
import re
import math
import time
from typing import Any

IDEMPOTENT = {"get", "readouts", "image", "state"}


class Throttled:
    """The raw Session, every request through SandboxClient.call (rate limit, retries)."""

    def __init__(self, box: Any) -> None:
        self._c, self._s = box._c, box._s
        self.clock = getattr(self._s, "clock", {}) or {}

    def _call(self, name: str, *a: Any, **k: Any) -> Any:
        fn = getattr(self._s, name)
        return self._c.call(f"jie_{name}", lambda: fn(*a, **k), idempotent=name in IDEMPOTENT)

    def set(self, **v: Any) -> Any:
        return self._call("set", **v)

    def get(self) -> Any:
        return self._call("get")

    def readouts(self) -> Any:
        return self._call("readouts")

    def image(self) -> Any:
        return self._call("image")

    def state(self) -> Any:
        return self._call("state")

    def wait(self, seconds: float) -> Any:
        return self._call("wait", seconds)

    def act(self, name: str) -> Any:
        return self._call("act", name)

    def acquire(self, margin: float = 0.05) -> Any:
        """semtwin Session.acquire, request by request."""
        dt = min(float(self.readouts()["frameTime"]) + margin, 60.0)
        if self.clock.get("mode") == "simulated":
            ro = self.wait(dt)["readouts"]
        else:
            time.sleep(dt / self.clock.get("scale", 1.0))
            ro = self.readouts()
        return self.image(), ro


HELD_MAG = 16000.0        # a held sighting is answered here (8000x is grain.py's ceiling)
HELD_MIN_SIGNAL = 12.0    # signal of the sighting in its last frame (grain.py's LOOK floor)


def sync(sess: Any, th: Any) -> None:
    """Bring our session's action count and clock up to the server's (the chain writes through the raw session)."""
    try:
        st = th.state() or {}
    except Exception:  # noqa: BLE001  (bookkeeping only)
        return
    used = (st.get("run") or {}).get("actions_used")
    if used is not None:
        sess.actions = max(int(sess.actions), int(used))
    sess._clock(st.get("readouts"))


def run(gun: Any, task: Any, rng: Any, params: dict) -> None:
    from ..jie import beam, column, grain  # noqa: PLC0415

    sess = gun._s
    out = sess.out / "jie_gap"
    out.mkdir(parents=True, exist_ok=True)
    log: dict[str, Any] = {"t0": time.time()}
    th = Throttled(sess.box)
    session = beam.Steady(th, note=lambda m: print(m, flush=True))
    sess.phase = "jie_column"
    col: dict[str, Any] = {"ok": False}
    if params.get("skip_column"):              # speed variant: the solver plays with the start column (practice first)
        col = {"ok": False, "why": "skipped (skip_column)"}
        try:                                   # the start gun is dark (4-6 % on the scored starts): fix only that
            gun.align_gun()
            col["gun"] = getattr(gun, "gun_log", None)
        except Exception as exc:  # noqa: BLE001
            col["gun_error"] = f"{type(exc).__name__}: {exc}"[:200]
    else:
        try:
            col = column.align(session, "gap-particle", out=out, fine_rounds=int(params.get("col_fine_rounds", 4)),
                                 narrow=bool(params.get("col_narrow")),
                                 wide_mode=params.get("col_wide"), fine4=params.get("col_fine4"))
        except Exception as exc:  # noqa: BLE001  (as in his runner: the solver still plays with the start column)
            col = {"ok": False, "why": f"{type(exc).__name__}: {exc}"[:300]}
    (out / "column.json").write_text(json.dumps(col, indent=1, default=str))
    print("  jie column:", {k: v for k, v in col.items() if k in ("ok", "sure", "spec", "rms", "why", "actions")}, flush=True)
    if col.get("ok"):
        session.set(stigX=col["stigX"], stigY=col["stigY"], focus=col["focus"])
    way = (col.get("drift") or {}).get("direction")
    shown = column.Undrift(session, way) if way else session

    def send(sure: Any = None, seen: bool = True, **answer: Any) -> dict:
        log.update(sure=sure, seen=seen, answer=answer, repairs=session.repairs, wall_s=round(time.time() - log["t0"], 1))
        (out / "send.json").write_text(json.dumps(log, indent=1, default=str))
        if not seen or "x" not in answer:
            print("  jie grain: nothing seen, no answer", flush=True)
            return {"held": True}
        ro = shown.readouts()                  # the target must be in view when the answer arrives
        if max(abs(ro["stage"][k] - answer[k]) for k in "xy") > 250 * float(ro["pixel"]):
            shown.set(stageX=answer["x"], stageY=answer["y"])
            shown.wait(0.25)
            shown.acquire()
        sync(sess, th)
        print(f"  jie grain: answer ({answer['x'] * 1e6:.2f}, {answer['y'] * 1e6:.2f}) um, sure {sure}", flush=True)
        sess.submit(x=float(answer["x"]), y=float(answer["y"]))     # raises RunOver
        return {}

    grain.STIG_TOUCH = float(params.get("col_stig_touch", 0.) or 0.)   # speed variant; 0 = Jie's solver as it is
    grain.STIG_EXT = int(params.get("col_stig_ext", 2))
    seen_at: list[tuple[float, float, float]] = []

    def note(m: str) -> None:
        print(m, flush=True)
        g = re.match(r"\s*grain at \(([-\d.]+), ([-\d.]+)\) um: signal [-\d.]+, [-\d.]+, ([-\d.]+)", m)
        if g:
            seen_at.append((float(g[1]) * 1e-6, float(g[2]) * 1e-6, float(g[3])))

    sess.phase = "jie_grain"
    grain.solve(shown, out, send, note=note)
    log.update(answer=None, repairs=session.repairs, wall_s=round(time.time() - log["t0"], 1))
    (out / "send.json").write_text(json.dumps(log, indent=1, default=str))
    sync(sess, th)
    held = [q for q in seen_at if q[2] >= HELD_MIN_SIGNAL]
    if held and sess.status == "running":
        # smoke test 17:00 (soimems, (141.75, -36.10) um, signal 21/44/41): a clear grain below 15 px at 8000x was held
        # back and nothing was sent. Answer it at HELD_MAG, in view and twice the span of 8000x.
        x, y, z = max(held, key=lambda q: q[2])
        shown.set(stageX=x, stageY=y, mag=HELD_MAG)
        shown.wait(0.25)
        shown.acquire()
        sync(sess, th)
        print(f"  jie grain: held sighting answered ({x * 1e6:.2f}, {y * 1e6:.2f}) um at {HELD_MAG:.0f}x, signal {z:.1f}", flush=True)
        sess.submit(x=float(x), y=float(y))     # raises RunOver
        return
    print("  jie grain: no answer", flush=True)
    _ = math, rng, task, params
