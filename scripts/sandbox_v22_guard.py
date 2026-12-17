"""Live test of the v2.2 charging guard on uncoated, charging specimens (unscored sandbox only).

Per specimen and trial, in a fresh (uncoated) session:
  1. a perturbed start (seeded: focus 100-300 um off, stigmators 0.1-0.3 off, brightness / contrast
     off) at 10,000x, fast scan;
  2. v2.1 from that start on the uncoated specimen;
  3. v2.2 from the same start: its charging guard decides whether to coat ("v22": as validated, no
     streak gate or remedy retry; "v221": the current defaults, which coat and align again when the
     first pass holds on a charging specimen; run last because it may coat; "v221_noguard": v2.2.1 with
     the guard thresholds out of reach, so the first pass runs uncoated and only the streak gate and the
     remedy retry can coat: a live test of those two paths);
  4. then the reference (autoCB, autoFocus, autoStig, autoFocus) on the specimen as it is then (coated if v2.2 coated it; coating moved autoFocus by <= 1 um in the atlas), and an
     optical-quality frame at each method's end focus / stigmators with the reference exposure.

    PYTHONPATH=src python scripts/sandbox_v22_guard.py [--specimens insect pic metalens] [--trials 2]

Writes outputs/sandbox/validation/v22_guard/trials.csv and logs. SandboxClient blocks challenge
endpoints, submit and give-up.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import CHECK, FAST, OPTICS, optics, run_auto, sharp  # noqa: E402
from sem_defect_hunt.coarse_to_fine_alignment import CoarseToFineCalibrator  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
import sem_defect_hunt.prepared_alignment as prepared_alignment  # noqa: E402
from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: E402
from sem_defect_hunt.specimen_prep import charging_guard  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402


def run_trial(client: SandboxClient, name: str, seed: int, k: int, rng: np.random.Generator, out: Path,
              methods=("v21", "v22")) -> list:
    s = client.session(name, seed)
    live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
    rows, ends = [], []
    try:
        live.set(mag=10000, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
        live.acquire()
        c = live.get()
        stage0 = {kk: float(c[kk]) for kk in ("stageX", "stageY")}
        # Perturb around the column optimum (the stigmator optimum is global; focus from the start read-out).
        df = rng.choice([-1, 1]) * rng.uniform(100, 300) * 1e-6
        sm, sa = rng.uniform(0.1, 0.3), rng.uniform(0, 2 * np.pi)
        start = {"focus": float(c["focus"]) + df, "stigX": float(np.clip(-0.226 + sm * np.cos(sa), -1, 1)),
                 "stigY": float(np.clip(-0.281 + sm * np.sin(sa), -1, 1)),
                 "brightness": float(np.clip(c["brightness"] + rng.uniform(-15, 15), -50, 50)),
                 "contrast": float(np.clip(c["contrast"] + rng.uniform(-12, 12), 0, 100))}
        for method in methods:
            live.set(**FAST, mag=10000, **start, **stage0)
            live.acquire()
            live.reset_cost()
            coat0 = s.readouts().get("coat")
            if method == "v21":
                cal = CoarseToFineCalibrator()
                stage = live._call(live.session.readouts).get("stage")
                cal.align_column(live, init_readouts={**{kk: start[kk] for kk in OPTICS}, "mag": 10000.0, "stage": stage})
                status, stig, info = cal.last_result.status, cal.last_result.stigmation, {}
            else:
                on = method in ("v221", "v221_noguard")
                cal = PreparedCalibrator(streak_gate=on, retry_remedy=on)
                if method == "v221_noguard":  # the guard never finds the frame spoiled (test only)
                    prepared_alignment.charging_guard = functools.partial(charging_guard, sat_limit=1.01,
                                                                          streak_screen=None)
                try:
                    cal.align_column(live)
                finally:
                    prepared_alignment.charging_guard = charging_guard
                r = cal.last_result
                status, stig = r.status, r.stigmation
                info = {"prep": r.prep, "line_foci": r.line_foci, "moved_um": r.moved_um}
            cost = live.cost
            end = optics(live)
            live.set(**stage0)
            coat1 = s.readouts().get("coat")
            ends.append((method, end, status, stig, cost, coat0, coat1))
            (out / f"log_{name}_t{k}_{method}.json").write_text(json.dumps(info, indent=0, default=str), encoding="utf-8")
            print(f"[{name} t{k}] {method} frames {cost.frames} sim {cost.sim_s:.1f}s | {status} {stig} | coat {coat0} -> "
                  f"{coat1} | prep {[str(st.get('step')) + ':' + str(st.get('spoiled', st.get('decision', ''))) for st in info.get('prep', [])]}",
                  flush=True)
        # Reference on the specimen as it is now (coated if v2.2 coated it).
        live.set(mag=10000, res="1024x768", dwell=1e-6, **stage0)
        live.acquire()
        for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
            run_auto(live, a)
        ref = optics(live)
        live.set(**CHECK)
        sharp_ref = float(np.mean([sharp(live.acquire()[0]) for _ in range(2)]))
        for method, end, status, stig, cost, coat0, coat1 in ends:
            live.set(**CHECK, brightness=ref["brightness"], contrast=ref["contrast"], focus=end["focus"],
                     stigX=end["stigX"], stigY=end["stigY"])
            oq = sharp(live.acquire()[0]) / sharp_ref if sharp_ref > 0 else float("nan")
            row = {"specimen": name, "trial": k, "method": method, "status": status, "stig_mode": stig,
                   "coat_before": coat0, "coat_after": coat1, "frames": cost.frames, "sim_s": round(cost.sim_s, 2),
                   "start_focus_err_um": (start["focus"] - ref["focus"]) * 1e6,
                   "focus_err_um": (end["focus"] - ref["focus"]) * 1e6,
                   "stig_err": float(np.hypot(end["stigX"] - ref["stigX"], end["stigY"] - ref["stigY"])),
                   "optical_quality": oq, "ref_coat": s.readouts().get("coat")}
            rows.append(row)
            print({kk: (round(v, 3) if isinstance(v, float) else v) for kk, v in row.items()}, flush=True)
    finally:
        s.close()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specimens", nargs="+", default=["insect", "pic", "metalens"])
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tag", default="v22_guard")
    ap.add_argument("--methods", nargs="+", default=["v21", "v22"], choices=["v21", "v22", "v221", "v221_noguard"],
                    help="in this order; put v221 last (it may coat)")
    args = ap.parse_args()
    out = ROOT / "outputs" / "sandbox" / "validation" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with SandboxClient() as client:
        for wait_round in range(41):
            if not client.sandbox_sessions():
                break
            if wait_round == 40:
                sys.exit("A sandbox session stayed open for 20 min; not touching it.")
            time.sleep(30)
        for si, name in enumerate(args.specimens):
            rng = np.random.default_rng(5000 * args.seed + si)
            for k in range(args.trials):  # a fresh (uncoated) session per trial
                rows += run_trial(client, name, args.seed, k, rng, out, args.methods)
    with (out / "trials.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Results in", out)


if __name__ == "__main__":
    main()
