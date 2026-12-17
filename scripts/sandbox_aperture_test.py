"""Sandbox: does `align_aperture` remove a deliberate aperture misalignment, and does it help v2.2?

metalens, low vacuum 60 Pa with the lvd detector (the practice cone-angle condition), 2000x. The
reference focus F* and aperture come from autoFocus / autoStig and the seed's aperture (sandbox only).
For each deliberate aperture offset:

1. wobble shift before, `align_aperture`, wobble shift after, aperture error;
2. v2.2 at 2000x (`aperture=False` and `aperture=True`) from the same misaligned aperture and a focus
   400 um off; final focus error against F*.

    PYTHONPATH=src python scripts/sandbox_aperture_test.py

Output: outputs/sandbox/aperture/results.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_concerns_probe import open_live  # noqa: E402
from sandbox_validate_alignment import optics, run_auto  # noqa: E402

from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402
from sem_defect_hunt.specimen_prep import _shift_px, align_aperture  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "aperture"
OFFSETS = ((0.3, -0.25), (-0.2, 0.35))
WOBBLE_M = 140e-6


def wobble_shift(live, f0: float) -> float:
    live.set(focus=f0 - WOBBLE_M)
    a, _ = live.acquire()
    live.set(focus=f0 + WOBBLE_M)
    b, _ = live.acquire()
    live.set(focus=f0)
    return float(np.hypot(*_shift_px(a, b)))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec: dict = {"runs": []}
    with SandboxClient() as client:
        s, live = open_live(client, "metalens", mag=2000, res="1024x768", dwell=1e-6)
        try:
            live.set(lowVac=True, pres=60.0, detector="lvd")
            for _ in range(60):
                r = live.wait(0.5)["readouts"]
                if r.get("lowVac") and float(r.get("pressure", 0)) >= 54:
                    break
            for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                run_auto(live, a)
            ref = optics(live)
            c = live.get()
            ap_ref = (float(c.get("apX", 0.0)), float(c.get("apY", 0.0)))
            f_star = float(ref["focus"])
            live.set(res="256x192", dwell=3e-6)
            live.acquire()
            run_auto(live, "autoCB")
            rec.update(reference=ref, ap_ref=ap_ref, wd=float(s.readouts()["stage"]["wd"]),
                       shift_at_ref_px=wobble_shift(live, f_star))
            print(f"reference: F* = WD {(f_star - rec['wd']) * 1e6:+.0f} um, ap {ap_ref}, wobble shift "
                  f"{rec['shift_at_ref_px']:.1f} px", flush=True)
            for off in OFFSETS:
                ap_bad = (ap_ref[0] + off[0], ap_ref[1] + off[1])
                run: dict = {"offset": off}
                live.set(apX=ap_bad[0], apY=ap_bad[1], focus=f_star, stigX=ref["stigX"], stigY=ref["stigY"])
                run["shift_before_px"] = wobble_shift(live, f_star)
                a = align_aperture(live, wobble_m=WOBBLE_M)
                run["align"] = a
                run["shift_after_px"] = wobble_shift(live, f_star)
                run["ap_error_after"] = [a["apX"] - ap_ref[0], a["apY"] - ap_ref[1]]
                print(f"offset {off}: wobble shift {run['shift_before_px']:.1f} -> {run['shift_after_px']:.1f} px, "
                      f"ap error {np.round(run['ap_error_after'], 3).tolist()}, frames {a['frames']}", flush=True)
                for use in (False, True):
                    live.set(apX=ap_bad[0], apY=ap_bad[1], focus=f_star - 400e-6, stigX=ref["stigX"],
                             stigY=ref["stigY"], mag=2000, res="256x192", dwell=3e-6)
                    cal = PreparedCalibrator(coat="never", find_patch=False, aperture=use)
                    res = cal.align_column(live)
                    err = (res.focus_m - f_star) * 1e6
                    run[f"v22_aperture_{use}"] = {"status": cal.last_result.status, "focus_err_um": err,
                                                  "frames": res.frames_used,
                                                  "ap_end": [live.get().get("apX"), live.get().get("apY")]}
                    print(f"   v2.2 aperture={use}: {cal.last_result.status}, focus error {err:+.0f} um, "
                          f"{res.frames_used} frames", flush=True)
                rec["runs"].append(run)
            live.set(lowVac=False, detector="etd", apX=ap_ref[0], apY=ap_ref[1])
        finally:
            s.close()
    (OUT / "results.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
