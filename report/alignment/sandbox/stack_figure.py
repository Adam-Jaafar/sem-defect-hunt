"""Focus-stack curves for the sandbox report (figure fig_s3_focus_stack_curves.png).

    python report/alignment/sandbox/stack_figure.py

If the raw stack (outputs/sandbox/stack/stack1/*.npz from scripts/sandbox_focus_stack.py) is
present, the curves are recomputed into data/stack1_curves.csv; the figure is always drawn
from that CSV, so the report can be regenerated without the 10 MB-per-specimen raw frames.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT / "outputs" / "sandbox" / "stack" / "stack1"
CSV = HERE / "data" / "stack1_curves.csv"
FIG = HERE / "figures" / "fig_s3_focus_stack_curves.png"
SPECIMENS = ("cpu", "mems", "pic")
BLUE, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def build_csv() -> None:
    sys.path[:0] = [str(ROOT / "src")]
    from sem_defect_hunt.coarse_to_fine_alignment import edge_score
    from sem_defect_hunt.provider_baseline import sharpness_objective

    rows = []
    for spec in SPECIMENS:
        meta = json.loads((RAW / f"{spec}.json").read_text(encoding="utf-8"))
        frames = np.load(RAW / f"{spec}.npz")["frames"].round().astype(np.uint16)
        for i, r in enumerate(meta["frames"]):
            if r["kind"] != "focus":
                continue
            im = frames[i]
            rows.append({"specimen": spec, "mag": int(r["mag"]), "df_um": r["df_um"],
                         "provider_metric": sharpness_objective(im), "edge_score": edge_score(im)[0],
                         "median_frac": float(np.median(im)) / 65535,
                         "saturated_frac": float(np.mean(im >= 65535))})
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot() -> None:
    with CSV.open() as fh:
        rows = [{k: (v if k == "specimen" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]
    plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": .8, "axes.axisbelow": True, "legend.frameon": False,
                         "savefig.dpi": 160, "figure.facecolor": "white"})
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), sharex=True, sharey=True)
    for j, spec in enumerate(SPECIMENS):
        for i, mag in enumerate((10000, 2000)):
            ax = axes[i, j]
            sub = sorted((r for r in rows if r["specimen"] == spec and r["mag"] == mag), key=lambda r: r["df_um"])
            x = np.array([r["df_um"] for r in sub])
            for key, style in (("edge_score", dict(color=TEXT2, lw=1.4, ls="--", label="Edge score (rejected)")),
                               ("provider_metric", dict(color=BLUE, lw=2, marker="o", ms=4,
                                                        label="Provider metric (used by v2.1)"))):
                y = np.array([r[key] for r in sub])
                ax.plot(x, y / y.max(), **style)
            sat = float(np.median([r["saturated_frac"] for r in sub]))
            ax.set_title(f"{spec}, {mag:,}×" + (f"  ({100 * sat:.0f} % px saturated)" if sat > 0.05 else ""),
                         loc="left", fontsize=9.5, color=TEXT)
            ax.set_xscale("symlog", linthresh=50)
            ax.set_ylim(0, 1.05)
            ax.set_xticks([-1000, -100, 0, 100, 1000])
            ax.set_xticklabels(["−1000", "−100", "0", "100", "1000"])
    for ax in axes[1]:
        ax.set_xlabel("Focus offset from autoFocus reference (µm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Score / max")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=2, fontsize=9)
    fig.suptitle("Live sandbox focus stacks (256 × 192, 3 µs, autoCB exposure from a slow scan)",
                 x=0.01, ha="left", fontsize=10.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG)
    plt.close(fig)
    print("wrote", FIG.relative_to(ROOT))


if __name__ == "__main__":
    if RAW.is_dir():
        build_csv()
    plot()
