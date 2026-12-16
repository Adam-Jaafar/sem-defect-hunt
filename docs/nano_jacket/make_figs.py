"""Figures for docs/nano_jacket/REPORT_decision.md (static PNG, light surface).
Data: sandbox rehearsal logs (results/rehearsal/*/rehearsal.json) and numbers quoted in the report."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1])
REH = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "axes.titlelocation": "left", "savefig.dpi": 160,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


# 1. Actions used per hunt type in the sandbox rehearsals (point = latest run, whisker = range over seeds)
hunts = [("pad-crack", 27, 27), ("track-crack", 30, 30), ("track-short", 30, 30), ("gap-particle", 59, 83),
         ("particle-find", 13, 14), ("particle-size", 11, 21), ("patch-etched", 6, 6), ("patch-unetched", 8, 8),
         ("cone-angle", 60, 69)]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y = np.arange(len(hunts))[::-1]
for yi, (name, lo, hi) in zip(y, hunts):
    mid = 0.5 * (lo + hi)
    if hi > lo:
        ax.plot([lo, hi], [yi, yi], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot([mid], [yi], "o", ms=8, color=BLUE, mec=SURF, mew=0.8)
    ax.text(hi + 3, yi, f"{lo}" if hi == lo else f"{lo}-{hi}", va="center", color=TEXT, fontsize=9)
ax.axvline(150, color=TEXT2, lw=1, ls=(0, (4, 3)))
ax.text(148, y[0] + 0.6, "budget 150", ha="right", va="bottom", color=TEXT2, fontsize=9)
ax.set_yticks(y, [h[0] for h in hunts])
ax.set_xlim(0, 160)
ax.set_ylim(-0.7, len(hunts) - 0.1)
ax.set_xlabel("actions used (sandbox rehearsal, no submission)")
ax.grid(axis="y", visible=False)
ax.set_title("Every hunt type runs end to end well inside the action budget")
save(fig, "fig1_actions.png")


# 2. Cone-angle: two focal lines, then the stigmator ring (sandbox metalens seed 731)
log = json.load(open(REH / "2026-12-16_0450_hunt-cone-angle_nj_cone_s731" / "rehearsal.json"))["policy_log"]
coarse = next(e for e in log if e.get("lattice_bracket") == "focus")
ring = next(e for e in log if "stig_ring" in e)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.2), sharey=True, gridspec_kw={"wspace": 0.08})
x, v = np.array(coarse["offsets"]), np.array(coarse["contrast"])
a1.plot(x, v, color=BLUE, lw=2, marker="o", ms=6, mec=SURF, mew=1.5)
a1.axvline(0, color=TEXT2, lw=1, ls=(0, (4, 3)))
a1.annotate("focal line", (-45, 0.344), (-58, 0.48), color=TEXT, fontsize=9, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
a1.annotate("focal line", (45, 0.396), (24, 0.52), color=TEXT, fontsize=9, arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
a1.text(-3, 0.66, "focus set to\nthe midpoint", color=TEXT2, fontsize=9, ha="right")
a1.set_xlabel("focus offset from the prior (µm), 5000x")
a1.set_ylabel("lattice contrast")
a1.set_title("a. Focus sweep: two peaks = astigmatism")
ang = np.arange(len(ring["contrast"])) * 360 / len(ring["contrast"])
a2.plot(ang, ring["contrast"], color=BLUE, lw=2, marker="o", ms=6, mec=SURF, mew=1.5)
i = int(np.argmax(ring["contrast"]))
a2.annotate("stigmator found", (ang[i], ring["contrast"][i]), (ang[i] + 40, 0.7), color=TEXT, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
a2.set_xticks([0, 90, 180, 270, 330])
a2.set_xlabel(f"direction on the stigmator ring (deg), radius {ring['stig_ring']}")
a2.set_title("b. Ring scan at the midpoint focus")
a2.set_ylim(0, 0.85)
save(fig, "fig2_cone_astigmatism.png")


# 3. Cone-angle fine stage at 30000x: fall width w1090 vs offset (same run)
ws = [e for e in log if "w_bracket" in e]
fig, axs = plt.subplots(1, 3, figsize=(9.0, 2.8), sharey=True, gridspec_kw={"wspace": 0.08})
units = {"stigX": "StigX offset", "stigY": "StigY offset", "focus": "focus offset (µm)"}
for axp, e in zip(axs, ws):
    o = np.array(e["offsets"], float)
    w = np.array([np.nan if q is None else q for q in e["w1090_nm"]], float)
    k = np.argsort(o)
    axp.plot(o[k], w[k], color=BLUE, lw=2, marker="o", ms=6, mec=SURF, mew=1.5)
    axp.set_xlabel(units[e["w_bracket"]])
    axp.set_title(e["w_bracket"])
axs[0].set_ylabel("pillar edge width w1090 (nm)")
fig.suptitle("Fine stage at 30000x: each setting is tuned to the narrowest pillar edge (sandbox metalens seed 731)",
             x=0.125, ha="left", fontsize=10.5, fontweight="bold", color=TEXT, y=1.04)
save(fig, "fig3_cone_fine_stage.png")


# 4. Offline proxy: share of seeds solved, control vs our policy tuned by Bayesian optimisation
tasks = ["particle-find", "pad-crack", "track-crack", "track-short", "gap-particle"]
ctrl = [75, 5, 55, 0, 5]
ours = [80, 85, 92, 100, 47]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
xx = np.arange(len(tasks))
bw = 0.36
ax.bar(xx - bw / 2 - 0.01, ctrl, bw, color=ORANGE, label="team's state machine, rotation fixed")
ax.bar(xx + bw / 2 + 0.01, ours, bw, color=BLUE, label="our policy, tuned by Bayesian optimisation")
for xi, c, o in zip(xx, ctrl, ours):
    ax.text(xi - bw / 2 - 0.01, c + 2, f"{c}", ha="center", fontsize=8.5, color=TEXT)
    ax.text(xi + bw / 2 + 0.01, o + 2, f"{o}", ha="center", fontsize=8.5, color=TEXT)
ax.set_xticks(xx, tasks)
ax.set_ylim(0, 128)
ax.set_ylabel("seeds solved (%)")
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=2, bbox_to_anchor=(0, 1.0))
ax.set_yticks([0, 20, 40, 60, 80, 100])
ax.set_title("Offline proxy only (20 seeds per task); not a prediction of live scores")
save(fig, "fig4_bo_offline.png")
print("ok", sorted(p.name for p in OUT.glob("*.png")))
