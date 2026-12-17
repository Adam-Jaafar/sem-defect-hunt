"""Focus series and aperture wobble in an open practice run, raw frames saved (never submits).

Why: on try-hunt-cone-angle (metalens, low vacuum, lvd detector) v2.2's focus search ended at the edge
of its WD +- 1 mm window although the test structure was sharp near WD - 90 to - 290 um, and the field
moved with focus (a misaligned objective aperture shifts the image when the focus changes). This probe
records, at the alignment resolution (256 x 192, 3 us):

1. a focus series at the current stage position (offsets from the stage WD), to compare focus scores
   offline (the provider's Tenengrad + FFT score against v2.1's noise-aware `edge` score) and to measure
   the image shift between focus settings;
2. an aperture wobble: frames at focus F -+ 150 um for the start aperture (apX, apY) and for apX + 0.1 and
   apY + 0.1, to measure how the shift per unit focus responds to the aperture.

    PYTHONPATH=src python scripts/practice_focus_probe.py try-hunt-cone-angle --mag 2000

Output: outputs/practice/<challenge>/focus_probe_<mag>x/ (frames .npy, probe.json). The aperture and the
focus are restored at the end. The run is left open: no submit, give-up or restart.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from practice_image_test import png  # noqa: E402

from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.practice import PracticeClient  # noqa: E402

OUT = ROOT / "outputs" / "practice"
OFFSETS_UM = (-90, -190, -290, -390, -600, -900, 10, 110, 310)


def record_focus_probe(live, d: Path, mag: float, wd: float, wobble_um: float = 150.0, ap_step: float = 0.1,
                       offsets_um=OFFSETS_UM) -> dict:
    """Focus series (256 x 192, 3 us) and aperture wobble (512 x 384, 1 us) at `mag`; raw frames in `d`.
    Restores the aperture and puts the focus at WD - 90 um."""
    d.mkdir(parents=True, exist_ok=True)
    rec: dict = {"mag": mag, "wd": wd, "series": [], "wobble": []}
    c0 = live.get()

    def shot(name: str, **controls) -> dict:
        live.set(**controls)
        img, r = live.acquire()
        np.save(d / f"{name}.npy", img.astype(np.uint16))
        png(img, d / f"{name}.png")
        return {"name": name, "focus_um": round((float(r["focus"]) - wd) * 1e6, 1),
                "apX": r.get("apX"), "apY": r.get("apY"), "T": r.get("gunTransmission")}

    live.set(mag=mag, res="256x192", dwell=3e-6)
    for off in offsets_um:
        rec["series"].append(shot(f"f{off:+d}", focus=wd + off * 1e-6))
    f_mid = wd - 90e-6
    ax0, ay0 = float(c0.get("apX", 0.0)), float(c0.get("apY", 0.0))
    live.set(res="512x384", dwell=1e-6)
    for tag, apx, apy in (("ap0", ax0, ay0), ("apx", ax0 + ap_step, ay0), ("apy", ax0, ay0 + ap_step)):
        for sgn in (-1, 1):
            rec["wobble"].append(shot(f"wob_{tag}_{'m' if sgn < 0 else 'p'}", apX=apx, apY=apy,
                                      focus=f_mid + sgn * wobble_um * 1e-6))
    live.set(apX=ax0, apY=ay0, focus=f_mid, res="256x192", dwell=3e-6)
    (d / "probe.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("challenge")
    ap.add_argument("--mag", type=float, default=2000.0)
    ap.add_argument("--wobble-um", type=float, default=150.0)
    ap.add_argument("--ap-step", type=float, default=0.1)
    args = ap.parse_args()
    cid = args.challenge
    d = OUT / cid / f"focus_probe_{args.mag:.0f}x"
    d.mkdir(parents=True, exist_ok=True)
    rec: dict = {"challenge": cid, "submitted": False, "series": [], "wobble": []}
    with PracticeClient() as client:
        if cid not in [e["id"] for e in client.verify_practice()]:
            sys.exit(f"{cid} is not a practice challenge; stopping.")
        s = client.start(cid)  # resumes the open run
        live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
        rec["run_before"] = dict(live._call(s.state).get("run") or {})
        ro = live._call(s.readouts)
        wd = float(ro["stage"]["wd"])
        c0 = live.get()
        rec.update(wd=wd, controls_before={k: c0.get(k) for k in ("focus", "apX", "apY", "lowVac", "detector",
                                                                  "brightness", "contrast", "mag")},
                   readouts_before={k: ro.get(k) for k in ("gunTransmission", "pressure", "charging", "t")})
        live.set(mag=args.mag, res="256x192", dwell=3e-6)

        def shot(name: str, **controls) -> dict:
            if controls:
                live.set(**controls)
            img, r = live.acquire()
            np.save(d / f"{name}.npy", img.astype(np.uint16))
            png(img, d / f"{name}.png")
            return {"name": name, "focus_um": round((float(r["focus"]) - wd) * 1e6, 1),
                    "apX": r.get("apX"), "apY": r.get("apY"), "T": r.get("gunTransmission")}

        for off in OFFSETS_UM:
            rec["series"].append(shot(f"f{off:+d}", focus=wd + off * 1e-6))
        f_mid = wd - 90e-6
        ax0, ay0 = float(c0.get("apX", 0.0)), float(c0.get("apY", 0.0))
        for tag, apx, apy in (("ap0", ax0, ay0), ("apx", ax0 + args.ap_step, ay0), ("apy", ax0, ay0 + args.ap_step)):
            for sgn in (-1, 1):
                rec["wobble"].append(shot(f"wob_{tag}_{'m' if sgn < 0 else 'p'}", apX=apx, apY=apy,
                                          focus=f_mid + sgn * args.wobble_um * 1e-6))
        live.set(apX=ax0, apY=ay0, focus=f_mid)
        rec["run_after"] = dict(live._call(s.state).get("run") or {})
    (d / "probe.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(f"[{cid}] focus probe: {len(rec['series'])} series + {len(rec['wobble'])} wobble frames | run "
          f"{rec['run_before'].get('time_used'):.0f} -> {rec['run_after'].get('time_used'):.0f} s, actions "
          f"{rec['run_after'].get('actions_used')} | not submitted")


if __name__ == "__main__":
    main()
