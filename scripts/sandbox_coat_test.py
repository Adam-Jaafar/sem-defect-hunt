"""Sandbox: can the specimen be coated mid-session (vent, unload, coat, load, pump)? Read-only use.

    PYTHONPATH=src python scripts/sandbox_coat_test.py [specimen] [coat]

Logs every step's server reply, the simulated clock and read-outs, then images the specimen at
15 kV, 10,000x to see whether charging is gone. Writes outputs/sandbox/probe/look/coat_<coat>.json/.png.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "probe" / "look"


def main() -> None:
    spec = sys.argv[1] if len(sys.argv) > 1 else "insect"
    coat = sys.argv[2] if len(sys.argv) > 2 else "au"
    OUT.mkdir(parents=True, exist_ok=True)
    log = []
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        s = client.session(spec, 11)
        live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)

        def note(step: str, reply=None, error=None) -> None:
            rd = s.readouts()
            keep = {k: v for k, v in rd.items() if not isinstance(v, (list,)) and k not in ("histogram",)}
            log.append({"step": step, "t": rd.get("t"), "reply": reply, "error": error, "readouts": keep})
            print(f"[t={rd.get('t'):8.2f}s] {step:28s} error={error} | "
                  + ", ".join(f"{k}={keep[k]}" for k in keep if k in
                              ("vacuum", "pressure", "chamber", "beam", "loaded", "charging", "coat", "state",
                               "status", "vented", "pumped", "hv")), flush=True)

        try:
            note("start")
            print("readout keys:", sorted(s.readouts().keys()), flush=True)
            # vent -> coat (sample still loaded) -> pump; unloading first is refused ("Load a sample first").
            steps = [("act", "vent"), ("set", {"coat": coat}), ("act", "pump"), ("act", "beamOn")]
            for kind, arg in steps:
                try:
                    reply = s.act(arg) if kind == "act" else s.set(**arg)
                    note(f"{kind} {arg}", reply=str(reply)[:300])
                except Exception as exc:
                    note(f"{kind} {arg}", error=f"{type(exc).__name__}: {str(exc)[:300]}")
                for _ in range(40):  # let slow procedures (venting, pumping) finish on the sim clock
                    w = s.wait(5.0)
                    busy = any(str(v).lower() in ("venting", "pumping", "busy", "loading") for v in w["readouts"].values())
                    if not busy:
                        break
                note(f"after {arg}")
            live.set(mag=10000, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
            live.acquire()
            for a in ("autoCB", "autoFocus", "autoCB"):
                run_auto(live, a)
            img, rd = live.acquire()
            note("imaged at 10000x")
            res = {"charging": rd.get("charging"), "saturated_frac": float(np.mean(img >= 65535)),
                   "p1_p50_p99": [float(v) for v in np.percentile(img, [1, 50, 99])]}
            print("RESULT", res, flush=True)
            fig, ax = plt.subplots(figsize=(5, 4))
            lo, hi = np.percentile(img, [0.5, 99.5])
            ax.imshow(np.clip((img.astype(float) - lo) / max(hi - lo, 1), 0, 1) if hi > lo else img / 65535,
                      cmap="gray")
            ax.set_title(f"{spec} coated ({coat}), 15 kV, 10,000x: charging={res['charging']}", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            fig.tight_layout(); fig.savefig(OUT / f"coat_{coat}.png", dpi=90)
            log.append({"result": res})
        finally:
            s.close()
    (OUT / f"coat_{coat}.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    print("done", time.strftime("%H:%M"))


if __name__ == "__main__":
    main()
