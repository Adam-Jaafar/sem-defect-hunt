"""One v2.2 alignment in an open practice run with every frame recorded (never submits).

Why: on try-hunt-gap-particle the 10,000x alignment ended "hold_focus_unverified" with the focus at
14.6 mm, 3.6 mm past the stage WD, and only summaries were saved. This script resumes the run, puts
the focus where the 2000x alignment ended ("ready"), runs v2.2 at the given magnification and records,
for every frame: phase order, controls (focus, stigmators, exposure, magnification, stage), gun
transmission, sharpness, and the image (PNG). It also saves v2.2's own log and preparation steps, and
a contact sheet of all frames.

    PYTHONPATH=src python scripts/practice_align_trace.py try-hunt-gap-particle --focus 0.0107514 --mag 10000

Output: outputs/practice/<challenge>/trace_<mag>x/. The run is left open: no submit, give-up or restart.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from practice_image_test import frame_stats, png  # noqa: E402

from sem_defect_hunt.provider_baseline import sharpness_objective  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.practice import PracticeClient  # noqa: E402
from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: E402

OUT = ROOT / "outputs" / "practice"
KEYS = ("focus", "stigX", "stigY", "brightness", "contrast", "mag", "stageX", "stageY")


def contact_sheet(frames: list[dict], path: Path, cols: int = 8) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = int(np.ceil(len(frames) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 1.75 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, f in zip(axes.flat, frames):
        ax.imshow(f["img"], cmap="gray", vmin=np.percentile(f["img"], 1), vmax=np.percentile(f["img"], 99))
        ax.set_title(f"#{f['i']} {f['mag']:.0f}x f{(f['focus'] - f['wd']) * 1e6:+.0f}um\nT {f['T']:.2f}",
                     fontsize=7, color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("challenge")
    ap.add_argument("--focus", type=float, default=None, help="focus [m] to start from")
    ap.add_argument("--mag", type=float, default=10000.0)
    ap.add_argument("--survey-mag", type=float, default=200.0)
    args = ap.parse_args()
    cid = args.challenge
    d = OUT / cid / f"trace_{args.mag:.0f}x"
    (d / "frames").mkdir(parents=True, exist_ok=True)
    rec: dict = {"challenge": cid, "submitted": False, "frames": []}
    with PracticeClient() as client:
        if cid not in [e["id"] for e in client.verify_practice()]:
            sys.exit(f"{cid} is not a practice challenge; stopping.")
        detail = client.challenge(cid)
        remedy = "lowvac" if "coat" in (detail.get("locked") or []) else "coat"
        s = client.start(cid)  # resumes the open run
        live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
        rec["run_before"] = dict(live._call(s.state).get("run") or {})
        wd = float(live._call(s.readouts)["stage"]["wd"])
        rec["wd"] = wd
        if args.focus is not None:
            live.set(focus=args.focus)
        live.set(mag=args.mag)
        acquire = live.acquire
        frames: list[dict] = []

        def recorded():
            img, ro = acquire()
            i = len(frames) + 1
            row = {"i": i, "wall": round(time.time(), 2), "T": round(float(ro.get("gunTransmission", np.nan)), 4),
                   "sharpness": float(sharpness_objective(img)), **{k: ro.get(k) for k in KEYS}, "wd": wd,
                   "stats": frame_stats(img)}
            png(img, d / "frames" / f"{i:03d}.png")
            frames.append({**row, "img": np.asarray(img)})
            rec["frames"].append(row)
            return img, ro

        live.acquire = recorded
        cal = PreparedCalibrator(remedy=remedy, fast_res="256x192", survey_mag=args.survey_mag)
        t0 = time.time()
        try:
            cal.align_column(live)
        except Exception as exc:  # record and go on
            rec["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            live.acquire = acquire
        r = cal.last_result
        rec.update(status=r.status if r else "error", stigmation=r.stigmation if r else "", prep=r.prep if r else None,
                   moved_um=r.moved_um if r else None, log=r.log if r else None, wall_s=round(time.time() - t0, 1),
                   end={k: live.get()[k] for k in KEYS})
        live.set(res="512x384", dwell=1e-6)
        img, ro = live.acquire()
        png(img, d / "final.png")
        rec["final"] = {**frame_stats(img), "T": ro.get("gunTransmission")}
        rec["run_after"] = dict(live._call(s.state).get("run") or {})
    (d / "trace.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    contact_sheet(frames, d / "contact_sheet.png")
    print(f"[{cid}] {args.mag:.0f}x: {rec['status']} {rec['stigmation']} | {len(frames)} frames | end focus "
          f"{(rec['end']['focus'] - wd) * 1e6:+.0f} um from WD | moved {rec['moved_um']} | prep "
          f"{[p.get('step') for p in (rec['prep'] or [])]} | run {rec['run_before'].get('time_used'):.0f} -> "
          f"{rec['run_after'].get('time_used'):.0f} s, actions {rec['run_after'].get('actions_used')} | not submitted")


if __name__ == "__main__":
    main()
