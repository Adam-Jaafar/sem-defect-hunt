"""Sandbox: which focus score survives low-vacuum noise, and does the field move with focus?

Why: in the practice cone-angle run (metalens, coating locked, low vacuum 60 Pa with the lvd
detector) v2.2's focus search ended at the edge of its WD +- 1 mm window although the test structure
was sharp near WD - 90 um, and the field moved with focus (the symptom of a misaligned objective
aperture). The practice run is over, so this reproduces the condition in the sandbox, where autoFocus
gives the true focus F* (sandbox only).

Per specimen and magnification, at the alignment setting (256 x 192, 3 us), after autoCB / autoFocus /
autoStig / autoFocus under the condition:

1. focus series at F* + offsets (raw frames saved), for offline scoring with the provider's score and
   v2.1's noise-aware `edge` score, and for the image shift between frames;
2. aperture wobble: F* -+ delta at the start aperture and at apX + 0.1 and apY + 0.1.

    PYTHONPATH=src python scripts/sandbox_focus_metric_probe.py

Output: outputs/sandbox/focus_metric/<spec>_<cond>_<mag>.npz and probe.json.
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

from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "focus_metric"
OFFSETS_UM = {2000: (0, -100, 100, -200, 200, -400, 400, -700, 700, -1000, 1000),
              10000: (0, -15, 15, -30, 30, -60, 60, -120, 120, -250, 250, -500, 500)}
WOBBLE_UM = {2000: 150.0, 10000: 40.0}
CONDITIONS = (("low60_lvd", {"lowVac": True, "pres": 60.0, "detector": "lvd"}),
              ("high_etd", {"lowVac": False, "detector": "etd"}))


def settle_vacuum(live, cond: dict) -> None:
    for _ in range(60):
        w = live.wait(0.5)
        r = w["readouts"]
        if not cond.get("lowVac") and r.get("vacuum") == "vac" and not r.get("lowVac"):
            return
        if cond.get("lowVac") and r.get("lowVac") and float(r.get("pressure", 0.0)) >= 0.9 * cond["pres"]:
            return


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec: dict = {"runs": []}
    with SandboxClient() as client:
        for spec in ("metalens",):
            s, live = open_live(client, spec, mag=2000, res="1024x768", dwell=1e-6)
            try:
                for cname, cond in CONDITIONS:
                    live.set(**cond)
                    settle_vacuum(live, cond)
                    for mag in (2000, 10000):
                        live.set(mag=mag, res="1024x768", dwell=1e-6)
                        for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                            run_auto(live, a)
                        ref = optics(live)
                        live.set(res="256x192", dwell=3e-6)
                        live.acquire()
                        run_auto(live, "autoCB")
                        c = live.get()
                        f_star, ax0, ay0 = float(ref["focus"]), float(c.get("apX", 0.0)), float(c.get("apY", 0.0))
                        frames, meta = [], []
                        for off in OFFSETS_UM[mag]:
                            live.set(focus=f_star + off * 1e-6)
                            img, r = live.acquire()
                            frames.append(img.astype(np.uint16))
                            meta.append({"kind": "series", "offset_um": off, "charging": r.get("charging")})
                        dw = WOBBLE_UM[mag]
                        for tag, apx, apy in (("ap0", ax0, ay0), ("apx", ax0 + 0.1, ay0), ("apy", ax0, ay0 + 0.1)):
                            for sgn in (-1, 1):
                                live.set(apX=apx, apY=apy, focus=f_star + sgn * dw * 1e-6)
                                img, r = live.acquire()
                                frames.append(img.astype(np.uint16))
                                meta.append({"kind": "wobble", "ap": tag, "apX": apx, "apY": apy,
                                             "offset_um": sgn * dw})
                        live.set(apX=ax0, apY=ay0, focus=f_star)
                        name = f"{spec}_{cname}_{mag}"
                        np.savez_compressed(OUT / f"{name}.npz", frames=np.stack(frames))
                        run = {"name": name, "specimen": spec, "condition": cname, "mag": mag, "reference": ref,
                               "apX0": ax0, "apY0": ay0, "wd": float(s.readouts()["stage"]["wd"]), "frames": meta}
                        rec["runs"].append(run)
                        print(f"{name}: F* = WD {(f_star - run['wd']) * 1e6:+.0f} um, ap ({ax0:.3f}, {ay0:.3f}), "
                              f"{len(frames)} frames", flush=True)
                live.set(lowVac=False, detector="etd")
            finally:
                s.close()
    (OUT / "probe.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
