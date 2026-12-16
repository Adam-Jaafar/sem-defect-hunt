"""Extra offline experiments for the v2-vs-provider report.

Runs the provider baseline (ColumnCalibrator), v1 (optimize_sem) and v2
(DirectionalSplitCalibrator) on the same simulated field, start controls,
noise level and noise seed, under conditions outside the standard benchmark:

* robustness: simulator depth of field 60/85/130 um x detector noise x1/x2,
  standard start distribution (seeds 101-115).
* stress: larger start errors than the standard benchmark (seeds 801-815):
  focus offsets of 300/450/600 um (each +/-50 um, uniform, random sign), or
  stigmator magnitudes of 0.30/0.50 at a random angle. The focus offsets are
  jittered because exact multiples of 150 um would put v1/v2 coarse-grid points
  exactly on the true focus.

Writes report/alignment/data/robustness.csv and report/alignment/data/stress.csv. No server access.

    python report/alignment/run_experiments.py [--only robustness|stress]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from benchmark_alignment import SimulatedField, samples  # noqa: E402
from compare_alignment import Mock  # noqa: E402
from compare_directional_alignment import errors, start_for  # noqa: E402
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator  # noqa: E402
from sem_defect_hunt.image_control import Settings, optimize_sem  # noqa: E402
from sem_defect_hunt.provider_baseline import ColumnCalibrator  # noqa: E402

TRUE_FOCUS = SimulatedField.true_focus


def run_methods(field, seed, noise, start, depth_m=85e-6):
    """Return one row per method for a single paired start."""
    def sim():
        return SimulatedField(field, seed, noise=noise, depth_m=depth_m)

    rows = []
    mock = Mock(sim(), start)
    ColumnCalibrator().align_column(mock, init_readouts=mock.get())
    rows.append(("provider", mock.sim.count, *errors(mock.s), "n/a"))

    capture = sim()
    v1 = optimize_sem(capture, start)
    rows.append(("v1", capture.count, *errors(v1.frame.actual), v1.status))

    mock = Mock(sim(), start)
    calibrator = DirectionalSplitCalibrator()
    calibrator.align_column(mock, init_readouts=mock.get())
    rows.append(("v2", mock.sim.count, *errors(mock.s), calibrator.last_result.status))
    return rows


def stress_start(seed, base, focus_um=None, stig_mag=None):
    rng = np.random.default_rng(seed + 10_000)
    focus = base.focus_m
    sx, sy = base.stig_x, base.stig_y
    if focus_um is not None:
        focus = TRUE_FOCUS + float(rng.choice([-1.0, 1.0])) * rng.uniform(focus_um - 50, focus_um + 50) * 1e-6
    if stig_mag is not None:
        angle = rng.uniform(0, 2 * np.pi)
        sx, sy = stig_mag * np.cos(angle), stig_mag * np.sin(angle)
    return Settings(focus, base.brightness, base.contrast, sx, sy)


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    print("wrote", path, len(rows), "rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=("robustness", "stress"))
    args = parser.parse_args()
    fields = list(samples())
    header = ["condition", "field", "seed", "method", "frames", "focus_um", "stig", "status"]
    if args.only != "stress":
        robustness(fields, header)
    if args.only != "robustness":
        stress(fields, header)


def robustness(fields, header):
    rows = []
    for depth in (60e-6, 85e-6, 130e-6):
        for scale in (1.0, 2.0):
            cond = f"dof{depth * 1e6:.0f}_noise{scale:.0f}"
            for name, field in fields:
                for seed in range(101, 116):
                    noise, start = start_for(seed)
                    for r in run_methods(field, seed, noise * scale, start, depth):
                        rows.append([cond, name, seed, *r])
            print("done", cond)
    write(HERE / "data" / "robustness.csv", header, rows)


def stress(fields, header):
    conditions = [("focus300", dict(focus_um=300)), ("focus450", dict(focus_um=450)),
                  ("focus600", dict(focus_um=600)), ("stig0.30", dict(stig_mag=.30)),
                  ("stig0.50", dict(stig_mag=.50))]
    rows = []
    for cond, kw in conditions:
        for name, field in fields:
            for seed in range(801, 816):
                noise, base = start_for(seed)
                start = stress_start(seed, base, **kw)
                for r in run_methods(field, seed, noise, start):
                    rows.append([cond, name, seed, *r])
        print("done", cond)
    write(HERE / "data" / "stress.csv", header, rows)


if __name__ == "__main__":
    main()
