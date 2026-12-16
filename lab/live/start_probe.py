"""Sandbox probe of the scored-challenge start states (no challenge is started).

For every hunt, the start controls published in materials/api/challenges.json are applied to a
sandbox of the same specimen, then:

1. frame at the start state;
2. beam shift set to 0: does the field of view move (it would offset reported stage positions)?
3. levelled: srot = -rot, tilt = 0;
4. sandbox-only autoFocus / autoStig at 3000x give the optimum focus and stigmator for that state:
   is optimum focus - wd stable, and is the optimum stigmator the same across starts?

Then ``misalign`` (sandbox only) a few times per specimen: which controls does it change, and how
do the optima move? Frames go to <out>/frames for offline registration.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .calibrate import ROOT, Calibrator, sharpness
from .safe_client import SandboxBusy, SandboxClient, ServerDown, SessionLost

GROUPS = {
    "mems": ["hunt-particle-find", "hunt-particle-size"],
    "soimems": ["hunt-pad-crack", "hunt-gap-particle"],
    "asic": ["hunt-track-crack", "hunt-track-short"],
    "metalens": ["hunt-patch-etched", "hunt-patch-unetched", "hunt-cone-angle"],
}
SKIP = {"gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY"}  # zero in every start; leave as is


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def probe_start(cal: Calibrator, hunt: str, start: dict) -> dict:
    s = cal.s
    out: dict = {"hunt": hunt, "start": start}
    ctrl = {k: v for k, v in start.items() if k not in SKIP}
    r = cal.set(op="set_start", **ctrl)
    out["start_errors"] = r.get("errors")
    img, rep = cal.acquire(f"{hunt}_start", purpose="start state")
    out["start_readouts"] = rep.get("readouts")
    out["start_sharpness"] = sharpness(img)
    cal.set(op="set_bs0", bsX=0.0, bsY=0.0)
    img, rep = cal.acquire(f"{hunt}_bs0", purpose="start state, beam shift 0")
    out["bs0_readouts_stage"] = (rep.get("readouts") or {}).get("stage")
    lv = {"srot": wrap(-float(start.get("rot", 0.0))), "tilt": 0.0}
    cal.set(op="set_level", **lv)
    img, rep = cal.acquire(f"{hunt}_level", purpose="levelled, beam shift 0")
    ro = rep.get("readouts") or {}
    out["level"] = lv
    out["level_readouts"] = {"stage": ro.get("stage"), "focus": ro.get("focus"), "wdMin": ro.get("wdMin")}
    cal.set(op="set_mag3000", mag=3000.0, res="512x384", dwell=1e-6)
    s.act("autoFocus")
    out["autofocus_wait_s"] = cal.settle("focus")
    s.act("autoStig")
    out["autostig_wait_s"] = cal.settle("stigX")
    c = s.get()
    cal.controls.update(c)
    img, rep = cal.acquire(f"{hunt}_auto", purpose="after autoFocus + autoStig at 3000x")
    ro = rep.get("readouts") or {}
    wd = float((ro.get("stage") or {}).get("wd", float("nan")))
    out["optimum"] = {"focus": c.get("focus"), "stigX": c.get("stigX"), "stigY": c.get("stigY"), "wd": wd,
                      "focus_minus_wd_um": (float(c.get("focus")) - wd) * 1e6,
                      "start_focus_minus_optimum_um": (float(start["focus"]) - float(c.get("focus"))) * 1e6,
                      "sharpness": sharpness(img)}
    print(f"  {hunt}: {json.dumps(out['optimum'], default=float)} errors={out['start_errors']}", flush=True)
    return out


def probe_misalign(cal: Calibrator, n: int) -> list[dict]:
    s = cal.s
    res = []
    for i in range(n):
        before = s.get()
        s.act("misalign")
        s.wait(1.0, op="wait_small")
        after = s.get()
        changed = {k: [before.get(k), after.get(k)] for k in after
                   if isinstance(after.get(k), (int, float)) and before.get(k) != after.get(k)}
        cal.controls.update(after)
        s.act("autoFocus")
        cal.settle("focus")
        s.act("autoStig")
        cal.settle("stigX")
        opt = s.get()
        ro = s.readouts()
        res.append({"changed": changed, "optimum": {k: opt.get(k) for k in ("focus", "stigX", "stigY")},
                    "wd": (ro.get("stage") or {}).get("wd")})
        print(f"  misalign {i}: changed {sorted(changed)} optimum {res[-1]['optimum']} wd {res[-1]['wd']}", flush=True)
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimens", default="mems,soimems,asic,metalens")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--misalign", type=int, default=3)
    ap.add_argument("--out", default=str(ROOT / "results" / "start_probe"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ch = json.loads((ROOT / "materials/api/challenges.json").read_text())
    client = SandboxClient(log_path=out / "requests.jsonl", max_rps=8.0)
    for i, spec in enumerate(args.specimens.split(",")):
        dest = out / f"{spec}.json"
        if dest.exists():
            print(f"{spec}: done already", flush=True)
            continue
        if i:
            time.sleep(120)  # leave a window for the owner between our sandboxes
        print(f"{time.strftime('%H:%M:%S')} [{spec}]", flush=True)
        res: dict = {"specimen": spec, "seed": args.seed, "hunts": [], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            with client.sandbox(spec, args.seed) as box:
                cal = Calibrator(client, box, spec, out, out / "frames" / spec)
                cal.ctx(block="start_probe")
                cal.controls.update(box.get())
                for hunt in GROUPS[spec]:
                    res["hunts"].append(probe_start(cal, hunt, ch[hunt]["start"]["controls"]))
                res["misalign"] = probe_misalign(cal, args.misalign)
                cal.finish()
        except (SandboxBusy, SessionLost, ServerDown) as exc:
            res["error"] = f"{type(exc).__name__}: {exc}"
            print(f"  stopped: {res['error']}", flush=True)
            (out / f"{spec}_partial.json").write_text(json.dumps(res, indent=1, default=float))
            if isinstance(exc, SessionLost):
                return 2  # someone closed our sandbox: stop and wait, as agreed
            continue
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        dest.write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
