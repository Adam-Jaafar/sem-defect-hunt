"""Offline comparison of v2.1 and v2.2 (line-focus probe vs walk) on the mock instrument.

Same starts for every method: stigmator errors 0.08 to 0.40 in random directions, focus 60 to 150 um
off, at 10,000x. Reports frames, final stigmator error and focus error. The mock follows the offline
line-focus model (tests/test_prepared_alignment.py `SYNTH`), not the sandbox's, so this checks the
logic, not the live numbers.

    python scripts/benchmark_v22_offline.py [--starts 12] [--seeds 0 1 2] [--quiet]

Methods: v21; v2.2 with the probe or the walk and v2.1's stigmator stage (`_v21stig`); v2.2 as
shipped (walk and `stig_revisit`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from test_coarse_to_fine_alignment import TRUE_FOCUS  # noqa: E402
from test_prepared_alignment import SYNTH, StageSession  # noqa: E402

from sem_defect_hunt.coarse_to_fine_alignment import CoarseToFineCalibrator  # noqa: E402
from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: E402


def run(method: str, stig: tuple[float, float], focus_off_um: float, seed: int) -> dict:
    s = StageSession(TRUE_FOCUS + focus_off_um * 1e-6, stig=stig, seed=seed)
    if method == "v21":
        r = CoarseToFineCalibrator().align_column(s, init_readouts={**s.get(), "stage": {"wd": s.wd}})
        dec = ""
    else:
        old_stig = {"stig_fresh": False, "stig_revisit": False} if method.endswith("_v21stig") else {}
        cal = PreparedCalibrator(coat="never", find_patch=False, lfa_model=SYNTH,
                                 lfa_method="probe" if method.startswith("v22_probe") else "walk", **old_stig)
        r = cal.align_column(s)
        dec = (cal.last_result.line_foci or {}).get("decision", "")
    return {"amp": float(np.hypot(*stig)), "frames": r.frames_used, "stig": float(np.hypot(r.stig_x, r.stig_y)),
            "focus_um": (r.focus_m - TRUE_FOCUS) * 1e6, "decision": dec}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--starts", type=int, default=12, help="starts per seed")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quiet", action="store_true", help="summary table only")
    args = ap.parse_args()
    methods = ("v21", "v22_probe_v21stig", "v22_walk_v21stig", "v22_walk")
    out = {m: [] for m in methods}
    if not args.quiet:
        print("start (|A|, focus um) | " + " | ".join(f"{m}: frames, stig, focus" for m in methods))
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        for i in range(args.starts):
            amp, ang = rng.uniform(0.08, 0.40), rng.uniform(0, 2 * np.pi)
            df = rng.choice([-1, 1]) * rng.uniform(60, 150)
            stig = (amp * np.cos(ang), amp * np.sin(ang))
            row = [f"{amp:.3f}, {df:+5.0f}"]
            for m in methods:
                r = run(m, stig, df, seed=5 + i)
                out[m].append(r)
                row.append(f"{r['frames']:2d}, {r['stig']:.3f}, {r['focus_um']:+5.1f} {r['decision'][:22]}")
            if not args.quiet:
                print(" | ".join(row))
    print()
    print("| | " + " | ".join(methods) + " |")
    print("|---|" + "---:|" * len(methods))
    for label, fn in (("Stigmator error < 0.06", lambda rs: f"{sum(r['stig'] < 0.06 for r in rs)} / {len(rs)}"),
                      ("Stigmator error < 0.03", lambda rs: f"{sum(r['stig'] < 0.03 for r in rs)} / {len(rs)}"),
                      ("Line-focus starts (|A| >= 0.24) < 0.06",
                       lambda rs: f"{sum(r['stig'] < 0.06 for r in rs if r['amp'] >= 0.24)} / "
                                  f"{sum(r['amp'] >= 0.24 for r in rs)}"),
                      ("Median stigmator error", lambda rs: f"{np.median([r['stig'] for r in rs]):.3f}"),
                      ("Median focus error (µm)", lambda rs: f"{np.median([abs(r['focus_um']) for r in rs]):.1f}"),
                      ("Median frames", lambda rs: f"{np.median([r['frames'] for r in rs]):.1f}"),
                      ("Mean frames", lambda rs: f"{np.mean([r['frames'] for r in rs]):.1f}")):
        print(f"| {label} | " + " | ".join(fn(out[m]) for m in methods) + " |")


if __name__ == "__main__":
    main()
