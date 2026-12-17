"""What rewrites the gun controls? A lean probe in an open practice run (never submits).

On try-hunt-track-short two gun alignments, from different starts, found the same optimum,
(gtX, gtY, gsX, gsY) = (-0.0881, -0.352, 0.1886, -0.2806), T = 1.000, 32.7 pA at spot 7. Both times the
controls were later found at (-0.1975, -0.011, 0.124, -0.0266), T = 0.059, 1.9 pA, although none of our
code writes them after the alignment. In both runs it happened between the current-vs-spot read-out
and the first frame of v2.2 at 2000x. The optimum does not move; something rewrites the controls.

The run has little budget left (timing is wall time), so this probe does not search: it writes the
known optimum (4 writes), then applies one action at a time, in the order of v2.2's first steps, and
reads the gun controls and the transmission from the reply of a short wait (1 request):

    plan "scan":   res 256x192, dwell 3 us, mag 2000, frame, idle 5 s, spot 5, spot back, beamShiftReset,
                   hv +1 kV, hv back  (no rewrite: T stayed 1.000)
    plan "optics": the gun is aligned first (`align_gun`, whatever the challenge's optimum), then focus
                   -20 um, brightness +1, contrast +1, three frames, stigX to its own value, stigX +0.05,
                   stigY +0.05, focus back; after a rewrite the gun is re-aligned and the plan goes on
                   (try-hunt-gap-particle: the controls were rewritten between the focus and the
                   stigmator frames of the verification)

It stops at the first rewrite (a gun control that changed without our write) or when the run has less
than `MIN_TIME_LEFT_S` of its time budget left. Output: outputs/practice/<challenge>/gun_probe.json.

    PYTHONPATH=src python scripts/practice_gun_probe.py try-hunt-track-short [scan|optics]

The run is left open: no submit, give-up or restart.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.practice import PracticeClient  # noqa: E402
from sem_defect_hunt.specimen_prep import align_gun  # noqa: E402

OUT = ROOT / "outputs" / "practice"
GUN = ("gtX", "gtY", "gsX", "gsY")
OPTIMUM = {"gtX": -0.0881, "gtY": -0.352, "gsX": 0.1886, "gsY": -0.2806}
MIN_TIME_LEFT_S = 90.0


def main() -> None:
    cid = sys.argv[1] if len(sys.argv) > 1 else "try-hunt-track-short"
    plan = sys.argv[2] if len(sys.argv) > 2 else "scan"
    rec: dict = {"challenge": cid, "plan": plan, "submitted": False, "steps": []}
    with PracticeClient() as client:
        if cid not in [e["id"] for e in client.verify_practice()]:
            sys.exit(f"{cid} is not a practice challenge; stopping.")
        s = client.start(cid)  # resumes the open run

        def run_info() -> dict:
            return dict(s.state().get("run") or {})

        info = run_info()
        rec["run_before"] = info
        left = 1200.0 - float(info.get("time_used", 0.0))
        if left < MIN_TIME_LEFT_S + 30 or 420 - int(info.get("actions_used", 0)) < 20:
            sys.exit(f"[{cid}] not enough budget left for the probe: {info}")
        c0 = s.get()
        expected = dict(OPTIMUM)
        if plan == "optics":
            g = align_gun(LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05))
            expected = {k: round(float(g.get(k, c0[k])), 4) for k in GUN}
            rec["gun_aligned"] = {"T": g["T"], "writes": g["writes"], **expected}
            print(json.dumps({"step": "align_gun", **rec["gun_aligned"]}), flush=True)
        else:
            s.set(**OPTIMUM)

        def note(label: str) -> bool:
            w = s.wait(0.3)
            ro, c = w["readouts"], w["controls"]
            gun = {k: round(float(c[k]), 4) for k in GUN}
            rewritten = {k: gun[k] for k in GUN if abs(gun[k] - expected[k]) > 1e-3}
            row = {"step": label, "T": round(float(ro["gunTransmission"]), 4),
                   "pA": round(float(ro["probeCurrent"]) * 1e12, 2), "t": ro.get("t"), **gun,
                   "rewritten": rewritten}
            rec["steps"].append(row)
            print(json.dumps(row), flush=True)
            return bool(rewritten)

        note("start")
        scan = [
            ("res 256x192", lambda: s.set(res="256x192")),
            ("dwell 3 us", lambda: s.set(dwell=3e-6)),
            ("mag 2000", lambda: s.set(mag=2000.0)),
            ("frame", lambda: s.image()),
            ("idle 5 s", lambda: s.wait(5.0)),
            ("spot 5", lambda: s.set(spot=5)),
            ("spot back", lambda: s.set(spot=c0["spot"])),
            ("beamShiftReset", lambda: s.act("beamShiftReset")),
            ("hv +1 kV", lambda: s.set(hv=float(c0["hv"]) + 1000.0)),
            ("hv back", lambda: s.set(hv=c0["hv"])),
        ]
        optics = [
            ("focus -20 um", lambda: s.set(focus=float(c0["focus"]) - 20e-6)),
            ("brightness +1", lambda: s.set(brightness=float(c0["brightness"]) + 1.0)),
            ("contrast +1", lambda: s.set(contrast=float(c0["contrast"]) + 1.0)),
        ] + [(f"frame {i + 1}", lambda: (s.wait(0.2), s.image())) for i in range(3)] + [
            ("stigX to its own value", lambda: s.set(stigX=float(c0["stigX"]))),
            ("stigX +0.05", lambda: s.set(stigX=float(c0["stigX"]) + 0.05)),
            ("stigY +0.05", lambda: s.set(stigY=float(c0["stigY"]) + 0.05)),
            ("focus back", lambda: s.set(focus=float(c0["focus"]))),
        ]
        actions = {"scan": scan, "optics": optics}[plan]
        rec["rewrites"] = []
        for label, act in actions:
            if 1200.0 - float(run_info().get("time_used", 0.0)) < MIN_TIME_LEFT_S:
                rec["stopped"] = "time budget"
                break
            act()
            if note(label):
                rec["rewrites"].append(label)
                if plan != "optics" or len(rec["rewrites"]) >= 3:
                    rec["stopped"] = f"rewrite after {label}"
                    break
                g = align_gun(LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05))
                expected = {k: round(float(g.get(k, expected[k])), 4) for k in GUN}
                print(json.dumps({"step": "re-align", "T": g["T"], **expected}), flush=True)
        if plan == "optics":  # leave the optics as found
            s.set(stigX=c0["stigX"], stigY=c0["stigY"], focus=c0["focus"], brightness=c0["brightness"],
                  contrast=c0["contrast"])
        rec["run_after"] = run_info()
    out = OUT / cid / f"gun_probe_{plan}.json"
    out.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(f"[{cid}] rewrites after {rec['rewrites'] or 'nothing'} | run {rec['run_before']} -> {rec['run_after']} "
          f"| left open, not submitted")


if __name__ == "__main__":
    main()
