"""Figure for the line-focus astigmatism (LFA) calibration (report section 7.2).

Left: orientation of the lower line focus against the direction phi of a stigmator error of 0.3, for
every run, with the model theta = 90 - phi / 2 (scan-rotation coupling 0). Right: half the line-focus
distance against the error size, with the k = 150 um per unit used by v2.2 and the fitted k.

    PYTHONPATH=src python report/alignment/sandbox/lfa_analysis.py   # writes lfa_analysis.json
    python report/alignment/sandbox/lfa_figure.py

Writes figures/fig_lfa_calibration.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "concerns" / "lfa_analysis.json"
OUT = HERE / "figures" / "fig_lfa_calibration.png"

COLORS = ["#257de0", "#f47230", "#00b894", "#ee7fac"]  # same order as the other report figures
MARKERS = ["o", "s", "^", "D"]  # second encoding: identity never by color alone
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "figure.facecolor": "white",
})


def angdiff(a: float, b: float) -> float:
    return (a - b + 90.0) % 180.0 - 90.0


def main() -> None:
    runs = json.loads(DATA.read_text(encoding="utf-8"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    phi = np.arange(0, 360, 1.0)
    ax1.plot(phi, 90 - phi / 2, color=TEXT2, lw=1.2, ls="--", zorder=1, label="model 90° - φ/2")
    amps = np.linspace(0, 0.5, 11)
    ax2.plot(amps, 150 * amps, color=TEXT2, lw=1.2, ls="--", zorder=1, label="k = 150 µm (v2.2)")
    all_a, all_h = [], []
    for i, run in enumerate(runs):
        name = f"{run['specimen']} seed {run['seed']}" + (f", srot {run['srot']:.1f} rad" if run["srot"] else "")
        rows = [r for r in run["rows"] if abs(r["amp"] - 0.3) < 1e-9]
        p = np.array([r["phi"] for r in rows], float)
        pred = 90 - p / 2
        # draw each measurement on the branch of the model nearest to it (orientations are mod 180)
        th = pred + np.array([angdiff(r["theta_low"], q) for r, q in zip(rows, pred)])
        ax1.scatter(p + (i - 1.5) * 3, th, s=34, color=COLORS[i], marker=MARKERS[i], edgecolor="white",
                    linewidth=1.2, zorder=3, label=name)
        a = np.array([r["amp"] for r in run["rows"]])
        h = np.array([(r["high_um"] - r["low_um"]) / 2 for r in run["rows"]])
        all_a.append(a)
        all_h.append(h)
        ax2.scatter(a + (i - 1.5) * 0.006, h, s=34, color=COLORS[i], marker=MARKERS[i], edgecolor="white",
                    linewidth=1.2, zorder=3, label=name)
    a, h = np.concatenate(all_a), np.concatenate(all_h)
    k_fit = float(np.sum(a * h) / np.sum(a * a))
    ax2.plot(amps, k_fit * amps, color=TEXT, lw=1.2, zorder=2, label=f"fit k = {k_fit:.0f} µm")
    ax1.set(xlabel="Stigmator error direction φ (deg), |A| = 0.3", ylabel="Lower line focus: edge orientation θ (deg)",
            xticks=range(0, 361, 45), yticks=range(-90, 91, 45), xlim=(-12, 330), ylim=(-100, 100))
    ax1.set_title("Orientation gives the direction (44 errors, 4 runs)", loc="left", color=TEXT, fontsize=10.5)
    ax2.set(xlabel="Stigmator error size |A|", ylabel="Half line-focus distance (µm)", xlim=(0, 0.5), ylim=(0, 75))
    ax2.set_title("Distance gives the size", loc="left", color=TEXT, fontsize=10.5)
    ax1.legend(loc="lower left", fontsize=8.5)
    ax2.legend(loc="upper left", fontsize=8.5)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(OUT, f"k_fit {k_fit:.1f}")


if __name__ == "__main__":
    main()
