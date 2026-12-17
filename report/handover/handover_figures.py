"""Figures for the handover report (report/handover/README.md), from saved sandbox outputs.

    python report/handover/handover_figures.py

Reads outputs/sandbox/ (git-ignored); writes report/handover/figures/ and report/handover/data/.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SB = ROOT / "outputs" / "sandbox"
HERE = Path(__file__).resolve().parent
FIG, DATA = HERE / "figures", HERE / "data"
FIG.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill, light mode): text inks, categorical slots 1-2 (validated).
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": TEXT2, "axes.titlesize": 9,
                     "axes.titleweight": "bold", "figure.facecolor": "white"})


def trials(run: str) -> dict:
    with open(SB / "validation" / run / "trials.csv", encoding="utf-8") as f:
        return {(r["specimen"], int(r["trial"]), r["method"]): r for r in csv.DictReader(f)}


def sandbox_trial0() -> None:
    """Final frames of trial 0 per specimen: provider, v2.1 and v2.2 as shipped, with the errors."""
    old, new = trials("v22_10k_far"), trials("v22w_10k_far")
    specs = ("cpu", "mems", "pic", "insect")
    rows = (("provider", "Provider", "v22_10k_far", old), ("v21", "v2.1", "v22_10k_far", old),
            ("v22_walk", "v2.2 as shipped", "v22w_10k_far", new))
    fig, axes = plt.subplots(len(rows), len(specs), figsize=(10, 6.2))
    for i, (m, label, run, tab) in enumerate(rows):
        for j, sp in enumerate(specs):
            ax = axes[i, j]
            img = Image.open(SB / "validation" / run / f"{sp}_trial0_{m}.png")
            ax.imshow(np.asarray(img), cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            r = tab[(sp, 0, m)]
            fe, se = float(r["focus_err_um"]), float(r["stig_err"])
            ok = abs(fe) <= 20 and se <= 0.05
            ax.set_xlabel(f"focus {fe:+.0f} µm, stig {se:.3f}  {'(success)' if ok else '(miss)'}",
                          color=TEXT if ok else TEXT2, fontsize=8)
            if i == 0:
                start = float(r["start_focus_err_um"]), float(r["start_stig_err"])
                ax.set_title(f"{sp}{' (coated)' if sp in ('pic', 'insect') else ''}\n"
                             f"start {start[0]:+.0f} µm, stig {start[1]:.2f}")
            if j == 0:
                ax.set_ylabel(label, fontweight="bold")
    fig.suptitle("Sandbox, 10,000x, far starts, trial 0: final frame of each method (256 x 192)",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig_h1_sandbox_trial0.png", dpi=130)
    plt.close(fig)


LINE = re.compile(r"signal (\w+) (\w+) (\d+) (\d+)kV (\w+) (\d+) B/C (\d+) (\d+) med (\d+) white ([\d.]+) "
                  r"black ([\d.]+) .* charging (\w+)")


def signal_probe() -> None:
    """Black fraction of coated, dark specimens against kV (spot 3) and spot (15 kV), ETD against BSE."""
    rows = []
    for line in (SB / "concerns_probe3.log").read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if m:
            sp, coat, mag, kv, det, spot, b, c, med, white, black, charging = m.groups()
            rows.append(dict(specimen=sp, coat=coat, mag=int(mag), kV=int(kv), detector=det, spot=int(spot),
                             brightness=int(b), contrast=int(c), median=int(med), white=float(white),
                             black=float(black), charging=charging))
    with open(DATA / "signal_probe.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    specs = ("tpp", "asic", "photonic", "resist")
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), sharey=True)
    for j, sp in enumerate(specs):
        for det, col in (("etd", BLUE), ("bse", ORANGE)):
            sel = sorted((r["kV"], 100 * r["black"]) for r in rows if r["specimen"] == sp and r["coat"] == "au"
                         and r["mag"] == 10000 and r["detector"] == det and r["spot"] == 3)
            ax = axes[0, j]
            ax.plot(*zip(*sel), color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=det.upper())
            ax.annotate(det.upper(), sel[-1], textcoords="offset points", xytext=(4, 4), fontsize=8, color=TEXT)
            sel = sorted((r["spot"], 100 * r["black"]) for r in rows if r["specimen"] == sp and r["coat"] == "au"
                         and r["mag"] == 10000 and r["detector"] == det and r["kV"] == 15)
            ax = axes[1, j]
            ax.plot(*zip(*sel), color=col, lw=2, marker="o", ms=6, mec="white", mew=1.5, label=det.upper())
            ax.annotate(det.upper(), sel[0], textcoords="offset points", xytext=(6, 5), fontsize=8, color=TEXT)
        axes[0, j].set_title(f"{sp}, Au-coated, 10,000x")
        axes[0, j].set_xticks([10, 15, 20, 30])
        axes[0, j].set_xlabel("beam voltage (kV), spot 3")
        axes[1, j].set_xticks([3, 6, 9])
        axes[1, j].set_xlabel("spot, 15 kV")
    for ax in axes.flat:
        ax.set_ylim(-3, 103)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0, 0].set_ylabel("black pixels after autoCB (%)")
    axes[1, 0].set_ylabel("black pixels after autoCB (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, ["ETD (secondary electrons)", "BSE (backscattered electrons)"], frameon=False,
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.945))
    fig.suptitle("Dark coated specimens: raising kV helps only with BSE; a larger spot helps both",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "fig_h2_signal_probe.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    sandbox_trial0()
    signal_probe()
    print("figures in", FIG)
