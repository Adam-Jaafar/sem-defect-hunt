"""Offline start-offset sweep for the v2.1 coarse-to-fine controller (no network).

Uses the magnification-aware session mock from tests/test_coarse_to_fine_alignment.py.
A run is a *silent failure* when it reports "ready" but ends more than 20 um from focus.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests")]

from test_coarse_to_fine_alignment import TRUE_FOCUS, MagSession  # noqa: E402
from sem_defect_hunt.coarse_to_fine_alignment import CoarseToFineCalibrator  # noqa: E402

OFFSETS_UM = [-1300, -800, -500, -300, -150, -60, -20, 20, 60, 150, 300, 500, 800, 1300]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--stig", type=float, default=0.25, help="max |stig| per axis at the start")
    ap.add_argument("--out", default="outputs/alignment/v21_offline_sweep.csv")
    a = ap.parse_args()
    rows = []
    for d in OFFSETS_UM:
        for seed in a.seeds:
            st = tuple(np.random.default_rng(seed).uniform(-a.stig, a.stig, 2))
            for prior in (True, False):
                s = MagSession(TRUE_FOCUS + d * 1e-6, stig=st, seed=seed)
                cal = CoarseToFineCalibrator(use_wd_prior=prior)
                out = cal.align_column(s, init_readouts={**s.get(), "stage": {"wd": s.wd}})
                r = cal.last_result
                rows.append(dict(start_um=d, seed=seed, wd_prior=prior, status=r.status, stig=r.stigmation,
                                 focus_err_um=round(1e6 * (out.focus_m - TRUE_FOCUS), 2),
                                 stig0=round(float(np.hypot(*st)), 3),
                                 stig1=round(float(np.hypot(out.stig_x, out.stig_y)), 3), frames=s.frames))
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for prior in (True, False):
        sub = [r for r in rows if r["wd_prior"] == prior]
        ready = [r for r in sub if r["status"] == "ready"]
        good = [r for r in ready if abs(r["focus_err_um"]) <= 20]
        silent = [r for r in ready if abs(r["focus_err_um"]) > 20]
        print(f"wd_prior={prior}: n={len(sub)} ready={len(ready)} within20={len(good)} silent_fail={len(silent)} "
              f"holds={len(sub) - len(ready)} median|err|(ready)={np.median([abs(r['focus_err_um']) for r in ready]):.1f}um "
              f"stig {np.mean([r['stig0'] for r in sub]):.3f}->{np.mean([r['stig1'] for r in sub]):.3f} "
              f"frames median={np.median([r['frames'] for r in sub]):.0f} max={max(r['frames'] for r in sub)}")
        for r in silent + [r for r in sub if r["status"] != "ready"]:
            print("   ", r)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
