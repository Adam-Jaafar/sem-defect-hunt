"""Figures and a table for the coated-first specimen atlas (scripts/sandbox_specimen_atlas.py --coated).

Every specimen Au-coated first (vent, coat, pump, beam on), then 2000x and 10,000x after autoCB /
autoFocus, a fast-scan focus sweep, stigmator probes and a drift measurement at 10,000x.

    PYTHONPATH=src python report/alignment/sandbox/atlas_coated_figure.py

Writes atlas/overview_coated_{2000,10000}x.png and data/atlas/atlas_coated_table.md.
"""
from __future__ import annotations

import json
import shutil

import numpy as np

from atlas_figure import DATA, NAMES, ORDER, OUT, TEXT, plt, show, sweep_exposure

from pathlib import Path

SRC = Path(__file__).resolve().parents[3] / "outputs" / "sandbox" / "atlas_coated"


def title(rec: dict, mag: int) -> str:
    m = rec["mags"][str(mag)]
    flags = (["charging"] if m["charging"] else []) + ([f"{100 * m['sat_hi']:.0f}% white"] if m["sat_hi"] > 0.05 else []) \
        + ([f"{100 * m['sat_lo']:.0f}% black"] if m["sat_lo"] > 0.05 else []) + (["autoCB at ceiling"] if m["contrast"] >= 99 else [])
    return ", ".join(flags) if flags else "well exposed"


def verdict(rec: dict) -> str:
    m = rec["mags"]["10000"]
    ok, _ = sweep_exposure(rec)
    if m["contrast"] >= 99 and m["sat_lo"] > 0.3:
        return "signal-limited (dark at the autoCB ceiling)"
    if not ok:
        return "not usable"
    if rec["focus_contrast"] >= 3 and rec["stig_drop"] >= 0.3:
        return "alignable"
    if rec["focus_contrast"] >= 3:
        return "focus only (weak stigmator signal)"
    return "flat field"


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    recs, imgs = {}, {}
    for s in ORDER:
        j, z = SRC / f"{s}.json", SRC / f"{s}.npz"
        if j.is_file() and z.is_file():
            recs[s] = json.loads(j.read_text(encoding="utf-8"))
            imgs[s] = np.load(z)
            shutil.copy(j, DATA / f"coated_{j.name}")
    specs = [s for s in ORDER if s in recs]
    for mag in (2000, 10000):
        cols = 4
        rows = int(np.ceil(len(specs) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.25 * rows))
        for ax in np.atleast_1d(axes).ravel():
            ax.axis("off")
        for ax, s in zip(np.atleast_1d(axes).ravel(), specs):
            ax.axis("on")
            show(ax, imgs[s][f"m{mag}"], f"{NAMES[s]}\n{title(recs[s], mag)}")
        fig.suptitle(f"All specimens Au-coated first, {mag:,}x (field {127000 / mag:.0f} µm), seed 11, stage centre, "
                     "after autoCB / autoFocus", x=0.01, ha="left", fontsize=10.5, color=TEXT)
        fig.tight_layout()
        fig.savefig(OUT / f"overview_coated_{mag}x.png")
        plt.close(fig)
    lines = ["| Specimen | 10,000x brightness / contrast | Median | White | Black | Fast-scan sweep | Focus peak / floor | "
             "Stig ±0.3 drop | Drift (nm/s) | Verdict |",
             "|---|---|---:|---:|---:|---|---:|---:|---:|---|"]
    for s in specs:
        r = recs[s]
        m = r["mags"]["10000"]
        ok, note = sweep_exposure(r)
        v = verdict(r)
        usable = v == "alignable" or v.startswith("focus only")
        lines.append(f"| {s} | {m['brightness']:.0f} / {m['contrast']:.0f} | {m['p1_p50_p99'][1]:.0f} | "
                     f"{100 * m['sat_hi']:.0f} % | {100 * m['sat_lo']:.0f} % | {'usable' if ok else 'not usable'}"
                     f"{(', ' + note) if note else ''} | {r['focus_contrast']:.1f} | {100 * r['stig_drop']:.0f} % | "
                     f"{float(r['drift_nm_per_s']):.0f}{'' if usable else ' (n/a: no usable structure)'} | {v} |")
    (DATA / "atlas_coated_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
