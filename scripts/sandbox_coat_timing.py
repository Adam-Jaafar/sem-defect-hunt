"""Sandbox: exact simulated time of vent -> coat -> pump -> beamOn, and focus before/after coating.

    PYTHONPATH=src python scripts/sandbox_coat_timing.py [specimen] [coat]

Polls the read-outs every 0.25 s of simulated time. autoFocus at 500x (no charging) before
and after coating. Writes outputs/sandbox/probe/look/coat_timing.json. Read-only use.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import optics, run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402


def main() -> None:
    spec = sys.argv[1] if len(sys.argv) > 1 else "insect"
    coat = sys.argv[2] if len(sys.argv) > 2 else "au"
    rec: dict = {}
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        s = client.session(spec, 11)
        live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
        try:
            live.set(mag=500, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
            live.acquire()
            for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                run_auto(live, a)
            rec["before"] = optics(live)

            def until(cond, limit_s=120.0) -> float:
                t0 = float(s.readouts()["t"])
                while True:
                    w = s.wait(0.25)
                    if cond(w["readouts"]) or float(w["readouts"]["t"]) - t0 > limit_s:
                        return float(w["readouts"]["t"]) - t0

            t_start = float(s.readouts()["t"])
            s.act("vent")
            rec["vent_s"] = until(lambda r: r.get("vacuum") == "vented")
            s.set(coat=coat)
            rec["coat_s"] = until(lambda r: r.get("coat") == coat, 30.0)
            s.act("pump")
            rec["pump_s"] = until(lambda r: r.get("vacuum") == "vac")
            s.act("beamOn")
            rec["beam_s"] = until(lambda r: bool(r.get("beam")), 30.0)
            rec["total_s"] = float(s.readouts()["t"]) - t_start
            rec["writes"] = 4
            rd = s.readouts()
            rec["after_readouts"] = {k: rd.get(k) for k in ("vacuum", "coat", "beam", "hv", "spot", "probeCurrent",
                                                            "stage", "charging")}
            rec["controls_after"] = {k: v for k, v in s.get().items() if k in ("focus", "stigX", "stigY", "mag",
                                                                                "brightness", "contrast", "hv")}
            live.set(mag=500)
            live.acquire()
            for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                run_auto(live, a)
            rec["after"] = optics(live)
            rec["focus_shift_um"] = (rec["after"]["focus"] - rec["before"]["focus"]) * 1e6
        finally:
            s.close()
    print(json.dumps(rec, indent=1, default=str))
    (ROOT / "outputs" / "sandbox" / "probe" / "look" / "coat_timing.json").write_text(
        json.dumps(rec, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
