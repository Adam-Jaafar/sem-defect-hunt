"""Tables for the live v2.2 validation (report section 7, docs/alignment/v2_2_improvement_report.md).

    python report/alignment/sandbox/v22_validation.py

Copies outputs/sandbox/validation/<run>/{trials.csv,args.json,reference_*.json} for the v2.2 runs into
data/<run>/ and writes data/v22/v22_tables.md. Runs:
  v22_10k_far   provider, v2.1 and v2.2 with the line-focus probe ("v22" there), 10,000x, start defocus
                100-300 um, stigmators 0.1-0.3, seed 11; pic and insect Au-coated before the reference.
  v22w_10k_far  v2.2 as shipped (walk + stigmator revisit, "v22_walk"), the same starts (--draw-as 3).

Success = focus within 20 um and stigmator error within 0.05 of the reference (the simulator's autoFocus /
autoStig), as in the earlier sections. cpu trials 3-5 are reported apart: by then the uncoated, charging cpu
field had lost its structure (near-focus scores 2.5-3x lower than in trial 1 at a similar stigmator error)
and all three methods held or failed there.
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "outputs" / "sandbox" / "validation"
DATA = HERE / "data"
RUNS = {"v22_10k_far": {"v22": "v22_probe"}, "v22w_10k_far": {}}
METHODS = ("provider", "v21", "v22_probe", "v22_walk")
LABELS = {"provider": "Provider baseline", "v21": "v2.1", "v22_probe": "v2.2, line-focus probe",
          "v22_walk": "v2.2 (walk + revisit)"}


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def load() -> list[dict]:
    rows = []
    for run, rename in RUNS.items():
        src, dst = SRC / run, DATA / run
        if not (src / "trials.csv").is_file():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for p in [src / "trials.csv", src / "args.json", *src.glob("reference_*.json")]:
            if p.is_file():
                shutil.copy2(p, dst / p.name)
        with (dst / "trials.csv").open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                r = {k: num(v) for k, v in r.items()}
                r["method"] = rename.get(r["method"], r["method"])
                r["run"] = run
                r["abs_focus"] = abs(r["focus_err_um"])
                r["ok"] = r["abs_focus"] <= 20 and r["stig_err"] <= 0.05
                r["held"] = str(r["status"]).startswith("hold_") or r["status"] == "error"
                r["trap"] = r["start_stig_err"] >= 0.24
                r["degraded"] = r["specimen"] == "cpu" and int(r["trial"]) >= 3
                rows.append(r)
    return rows


def med(a) -> float:
    a = [x for x in a if isinstance(x, float) and np.isfinite(x)]
    return float(np.median(a)) if a else float("nan")


def table(rows: list[dict], title: str) -> list[str]:
    out = [f"### {title}", "",
           "| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error "
           "| Median frames | Median requests | Median wall time (s) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        sub = [r for r in rows if r["method"] == m]
        if sub:
            out.append(f"| {LABELS[m]} | {len(sub)} | {sum(r['ok'] for r in sub)} | {sum(r['abs_focus'] <= 20 for r in sub)} "
                       f"| {sum(r['held'] for r in sub)} | {med([r['abs_focus'] for r in sub]):.1f} "
                       f"| {med([r['stig_err'] for r in sub]):.3f} | {med([r['frames'] for r in sub]):.0f} "
                       f"| {med([r['requests'] for r in sub]):.0f} | {med([r['wall_s'] for r in sub]):.0f} |")
    return out + [""]


def per_trial(rows: list[dict]) -> list[str]:
    out = ["### Every trial: focus error (µm) / stigmator error, frames", "",
           "| Specimen | Trial | Start defocus (µm) | Start stig | " + " | ".join(LABELS[m] for m in METHODS) + " |",
           "|---|---:|---:|---:|" + "---|" * len(METHODS)]
    key = {(r["specimen"], int(r["trial"]), r["method"]): r for r in rows}
    for spec, t in sorted({(r["specimen"], int(r["trial"])) for r in rows}, key=lambda x: (x[0] != "cpu", x)):
        first = next(r for r in rows if r["specimen"] == spec and int(r["trial"]) == t)
        cells = []
        for m in METHODS:
            r = key.get((spec, t, m))
            cells.append("-" if r is None else
                         f"{'**' if r['ok'] else ''}{r['focus_err_um']:+.0f} / {r['stig_err']:.3f}{'**' if r['ok'] else ''}"
                         f", {int(r['frames'])}{' (hold)' if r['held'] else ''}")
        out.append(f"| {spec}{' (degraded)' if first['degraded'] else ''} | {t} | {first['start_focus_err_um']:+.0f} "
                   f"| {first['start_stig_err']:.3f} | " + " | ".join(cells) + " |")
    return out + ["", "Bold: success (focus within 20 µm and stigmator error within 0.05).", ""]


def main() -> None:
    rows = load()
    good = [r for r in rows if not r["degraded"]]
    lines = ["# v2.2 live validation, 10,000x, far starts (seed 11)", ""]
    lines += table(good, "All specimens, without the degraded cpu trials (3-5)")
    for spec in sorted({r["specimen"] for r in rows}):
        lines += table([r for r in good if r["specimen"] == spec], spec)
    lines += table([r for r in good if r["trap"]], "Starts with a stigmator error of 0.24 or more (line-focus trap)")
    lines += table([r for r in rows if r["degraded"]], "Degraded cpu field (trials 3-5)")
    lines += per_trial(rows)
    out = DATA / "v22"
    out.mkdir(parents=True, exist_ok=True)
    (out / "v22_tables.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
