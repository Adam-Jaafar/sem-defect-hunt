"""Paired offline comparison: provider baseline vs v1 optimize_sem vs v2 DirectionalSplitCalibrator.

All three methods receive the same field, starting controls, noise level and noise seed.
The provider and v2 run through the same session mock (set/acquire); v1 uses its
capture interface. Writes outputs/alignment/directional_comparison_<first>_<last>.csv.

Example:
    python scripts/compare_directional_alignment.py --first-seed 801 --count 30
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter

import numpy as np

from benchmark_alignment import ROOT, SimulatedField, samples
from compare_alignment import Mock
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator
from sem_defect_hunt.image_control import Settings, optimize_sem
from sem_defect_hunt.provider_baseline import ColumnCalibrator

TRUE_FOCUS = SimulatedField.true_focus
METHODS = ("provider", "v1", "v2")


def start_for(seed: int) -> tuple[float, Settings]:
    """Same start-condition generator as compare_alignment.py."""
    rng = np.random.default_rng(seed)
    noise = rng.uniform(.01, .035)
    start = Settings(TRUE_FOCUS + rng.uniform(-220, 220) * 1e-6, float(rng.choice([-35., 0., 35.])),
                     rng.uniform(30, 80), *rng.uniform(-.18, .18, 2))
    return noise, start


def errors(s: Settings) -> tuple[float, float]:
    return abs(s.focus_m - TRUE_FOCUS) * 1e6, float(np.hypot(s.stig_x, s.stig_y))


def run_pair(field: np.ndarray, seed: int) -> dict:
    noise, start = start_for(seed)
    row: dict = {}

    mock = Mock(SimulatedField(field, seed, noise=noise), start)
    ColumnCalibrator().align_column(mock, init_readouts=mock.get())
    row["provider_frames"] = mock.sim.count
    row["provider_focus_um"], row["provider_stig"] = errors(mock.s)

    sim = SimulatedField(field, seed, noise=noise)
    v1 = optimize_sem(sim, start)
    row["v1_frames"] = sim.count
    row["v1_focus_um"], row["v1_stig"] = errors(v1.frame.actual)
    row["v1_status"] = v1.status

    mock = Mock(SimulatedField(field, seed, noise=noise), start)
    calibrator = DirectionalSplitCalibrator()
    calibrator.align_column(mock, init_readouts=mock.get())
    row["v2_frames"] = mock.sim.count
    row["v2_focus_um"], row["v2_stig"] = errors(mock.s)
    row["v2_status"] = calibrator.last_result.status
    row["v2_stig_mode"] = calibrator.last_result.stigmation
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-seed", type=int, default=501)
    parser.add_argument("--count", type=int, default=15)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("count must be positive")
    seeds = range(args.first_seed, args.first_seed + args.count)

    rows = []
    for name, field in samples():
        for seed in seeds:
            rows.append({"field": name, "seed": seed, **run_pair(field, seed)})

    out = ROOT / "outputs" / "alignment"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"directional_comparison_{seeds.start}_{seeds.stop - 1}.csv"
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Offline paired comparison, seeds {seeds.start}-{seeds.stop - 1}, n={len(rows)}. Medians:")
    for m in METHODS:
        fr = np.array([r[f"{m}_frames"] for r in rows])
        fe = np.array([r[f"{m}_focus_um"] for r in rows])
        st = np.array([r[f"{m}_stig"] for r in rows])
        print(f"  {m:8s} frames {np.median(fr):5.1f} (max {fr.max():2d}) | focus {np.median(fe):6.2f} um "
              f"(p90 {np.percentile(fe, 90):5.1f}, >20 um: {int((fe > 20).sum())}) | stig {np.median(st):.4f}")
    for name in dict.fromkeys(r["field"] for r in rows):
        sub = [r for r in rows if r["field"] == name]
        cells = [f"{m} {np.median([r[f'{m}_focus_um'] for r in sub]):.2f} um / {np.median([r[f'{m}_stig'] for r in sub]):.3f}"
                 for m in METHODS]
        print(f"  {name:14s} " + " | ".join(cells))
    for k in ("frames", "focus_um", "stig"):
        wins = sum(r[f"v2_{k}"] < r[f"provider_{k}"] for r in rows)
        print(f"  v2 lower {k} than provider in {wins}/{len(rows)} pairs")
    print("  v2 status", dict(Counter(r["v2_status"] for r in rows)),
          "stig", dict(Counter(r["v2_stig_mode"] for r in rows)))
    print("Results in", path)


if __name__ == "__main__":
    main()
