"""Record a new sequence of 16-bit fields on the official unscored sandbox.
The plan uses rows of {sample, seed, args}. Stage coordinates are in micrometers.
Tilt is in degrees, dwell in microseconds, working distance in millimeters.
"""

import datetime
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "nine_tasks"))
import live_routes as live
from v4_sandbox import ROUTES, Client, Refused, matches, sandbox_path

ROUTES.update(schema=("GET", "/schema"), adjust=("POST", "/actions"))
P = Path("survey")
raw = P / "frames"
K = P / "owner.hash"
clock = time.monotonic


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def log(**e):
    with open(P / "events.jsonl", "a") as f:
        print(json.dumps({"utc": stamp(), **e}), file=f)


def store(n, x):
    (P / n).write_text(json.dumps(x, indent=1))


def ident(p):
    return hashlib.sha256(p.encode()).hexdigest()


def join(s, seed):
    c = Client(os.environ["SEMTWIN_KEY"], log, live.Connection(live.HOST, timeout=121))
    active = [
        x for x in c._call("list")["sessions"] if x.get("challenge", "missing") == None
    ]
    if active:
        if (
            len(active) != 1
            or not K.exists()
            or K.read_text() != ident(sandbox_path(active[0]))
        ):
            raise ValueError("Unrelated sandbox left unchanged")
        c.path = sandbox_path(active[0])
        q = c._call("state")
        if q.get("challenge") or q.get("run"):
            raise ValueError("Unverified session")
    else:
        c.path = sandbox_path(c._call("create", {"specimen": s, "seed": seed}))
        K.write_text(ident(c.path))
        log(op="created", sample=s, seed=seed)
        q = c._call("state")
    assert "controls" in q
    c.sample = q["controls"]["specimen"]
    c.seed = q["controls"]["seed"]
    print("OWNED", c.sample, q["controls"]["seed"], flush=True)
    return c


from pathlib import Path


def number(f):
    return int(f.stem[1:]) if f.stem[1:].isdigit() else 0


def samescene(s, d, scene):
    scene["controls"]
    return matches(scene, s, d)


def change(s, d):
    if s not in live.TASKS or type(d) is not int or not 1 <= d <= 999999:
        raise ValueError("Invalid specimen setting")
    if c.sample == s and getattr(c, "seed", 0) == d:
        return
    for _ in range(3):
        try:
            c._call("controls", {"values": {"specimen": s, "seed": d}})
        except Refused as exc:
            if exc.status != 503:
                raise
        state = c._call("state")
        if samescene(s, d, state):
            c.sample = s
            c.seed = d
            log(op="specimen", sample=s, seed=d)
            print("SWITCH", s, d)
            return
    raise RuntimeError("Specimen mismatch")


def getwait(dt):
    try:
        a = c._call("wait", {"seconds": float(dt)})
    except Refused as exc:
        if exc.status != 503:
            raise
        a = c._call("state")
    if not samescene(c.sample, c.seed, a):
        raise RuntimeError("sample changed")
    return a


def pose(r, t):
    return all(
        math.isclose(r[k], t[k], rel_tol=1e-6, abs_tol=1e-10) for k in ["mag", "dwell"]
    ) and all(
        abs(r["stage"][k] - t[v]) < 1e-8
        for k, v in [("x", "stageX"), ("y", "stageY"), ("tilt", "tilt")]
    )


def snap(kind, x, y, m, tilt=0, wd=None, tip=False, dwell=0.52, auto=False):
    start = clock()
    if not (0 <= tilt <= 45 and 0.05 <= dwell <= 5 and (wd is None or 8 <= wd <= 12)):
        raise ValueError("Invalid acquisition settings")
    n = 1 + max([number(p) for p in raw.glob("F*.json")] + [0])
    name = f"F{n:04d}"
    c.frame = name
    t = live.controls(x, y, m, tip)
    t["dwell"] = dwell * 1e-6
    t["tilt"] = math.radians(tilt)
    if wd is not None:
        t["focus"] = wd * 1e-3
    prev = getattr(c, "previous", None)
    for i in range(3):
        try:
            c._call("controls", {"values": t})
        except Refused as e:
            if e.status != 503:
                raise
        state = getwait(1.6)
        r = live.readout(state["readouts"])
        if pose(r, t):
            break
        print("SETTLE", name, r["stage"], r["mag"], r["dwell"])
        state = getwait(1.3)
        r = live.readout(state["readouts"])
        if pose(r, t):
            break
    else:
        raise ValueError("Unable to settle")
    if auto:
        for act in ["autoFocus", "autoStig", "autoFocus"]:
            c._call("adjust", {"name": act})
            state = getwait(2.2)
            r = live.readout(state["readouts"])
            log(op="alignment", name=act, t=r["t"], focus=r["focus"])
            print(act, r["focus"])
            if not pose(r, t):
                raise ValueError("Alignment changed pose")
    began = r["t"]
    observed = 0
    period = r["frameTime"]
    ok = False
    for step in range(12):
        state = getwait(period + 0.23)
        r = live.readout(state["readouts"])
        observed = r["t"] - began
        if not pose(r, t):
            raise ValueError("position lost")
        if observed < period + 0.08:
            continue
        a = c._call("image")
        if a.dtype != np.uint16 or a.shape != (768, 1024):
            raise ValueError("bad shape")
        if prev is not None and np.any(np.all(a == prev, axis=1)):
            log(op="stale", id=name, reason="identical scanlines")
            began = r["t"]
            continue
        if np.ptp(a) == 0:
            began = r["t"]
            continue
        ok = True
        break
    if not ok:
        raise ValueError("refresh failed")
    if state["controls"]["res"] != "1024x768":
        raise ValueError("Resolution mismatch")
    vals = {
        k: state["controls"].get(k)
        for k in [
            "stagX",
            "stagY",
            "hv",
            "focus",
            "stigX",
            "stigY",
            "detector",
            "spot",
            "res",
            "contrast",
            "brightness",
            "dwell",
            "seed",
            "specimen",
        ]
        if k in state["controls"]
    }
    fr = {
        "id": name,
        "utc": stamp(),
        "sample": c.sample,
        "seed": c.seed,
        "kind": kind,
        "read": r,
        "target": t,
        "settings": vals,
        "alignment": auto,
        "settled_scan_s": observed,
        "frame_s": period,
        "wall_s": clock() - start,
    }
    out = raw / (name + ".png")
    with out.open("xb") as g:
        Image.fromarray(a).save(g, format="PNG", compress_level=2)
    fr["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    store("frames/" + name + ".json", fr)
    log(op="accepted", **fr)
    c.previous = a
    print(
        "FRAME",
        name,
        kind,
        c.sample,
        c.seed,
        round(x, 2),
        round(y, 2),
        m,
        "wd",
        r["focus"],
        "wall",
        round(clock() - start, 2),
        flush=True,
    )
    return a, r


def scanqueue():
    while True:
        if (P / "stop").exists():
            break
        pending = [
            z
            for z in sorted((P / "queue").glob("*.json"))
            if not (P / "finished" / z.name).exists()
        ]
        if not pending:
            break
        j = pending[0]
        p = json.loads(j.read_text())
        if not any(
            json.loads(f.read_text()).get("job") == j.name for f in raw.glob("*.json")
        ):
            for attempt in range(3):
                try:
                    change(p["sample"], p["seed"])
                    _a, _r = snap(**p["args"])
                    break
                except (ValueError, RuntimeError) as ex:
                    log(op="recheck", job=j.name, reason=str(ex)[:120])
                    print("RECHECK", j.name, str(ex)[:120])
                    if attempt == 2:
                        raise
                    time.sleep(2)
                    st = c._call("state")
                    if not samescene(p["sample"], p["seed"], st):
                        raise RuntimeError("not our pose")
            fn = "frames/" + c.frame + ".json"
            u = json.loads((P / fn).read_text())
            store(fn, dict(u, job=j.name))
        store("finished/" + j.name, {"job": j.name, "frame": c.frame})


def main():
    import argparse

    global P, raw, K, c
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--sandbox", action="store_true", required=True)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not os.environ.get("SEMTWIN_KEY"):
        raise ValueError("Agent credential missing")
    plans = json.loads(args.plan.read_text())
    if not plans:
        raise ValueError("Empty acquisition plan")
    for row in plans:
        if (
            row["sample"] not in live.TASKS
            or type(row["seed"]) is not int
            or not 1 <= row["seed"] <= 999999
        ):
            raise ValueError("Bad row")
    P = args.out
    raw = P / "frames"
    K = P / "owner.hash"
    P.mkdir(exist_ok=False, parents=True)
    for a in ("queue", "frames", "finished"):
        (P / a).mkdir()
    for i, plan in enumerate(plans):
        store(f"queue/{i:06}.json", plan)
    c = join(plans[0]["sample"], plans[0]["seed"])
    try:
        scanqueue()
    finally:
        c.finish()


if __name__ == "__main__":
    main()
