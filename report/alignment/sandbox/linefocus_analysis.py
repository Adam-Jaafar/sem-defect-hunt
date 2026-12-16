"""Offline analysis of the line-focus sweeps (scripts/sandbox_concerns_probe.py linefocus).

Question: with a stigmator error, does the provider metric peak at one of the two astigmatic line
foci instead of the circle of least confusion, and would a direction-balanced metric (geometric
mean of the structure-tensor eigenvalues, `Quality.balanced_energy`) avoid that?

Per specimen and stigmator offset, for each metric: the focus of the peak (parabolic refinement in
log score on the 15 um grid), the peak value relative to the stigmated (0, 0) peak, the
peak-to-floor ratio, and the number of local maxima above half the peak. Also the structure-tensor
direction ratio across focus: 1 = isotropic blur, small = blur along one direction.

    PYTHONPATH=src python report/alignment/sandbox/linefocus_analysis.py

Writes figures/fig_linefocus.png and data/concerns/linefocus_table.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from sem_defect_hunt.image_control import quality  # noqa: E402
from sem_defect_hunt.provider_baseline import sharpness_objective  # noqa: E402

SRC = ROOT / "outputs" / "sandbox" / "concerns"
DATA = HERE / "data" / "concerns"
FIG = HERE / "figures"
OFFSET_COLORS = ["#257de0", "#f47230", "#00b894", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "figure.facecolor": "white",
})
METRICS = {
    "provider": lambda im, q: sharpness_objective(im),
    "balanced": lambda im, q: q.balanced_energy,
    "tenengrad": lambda im, q: q.tenengrad,
}


def peak(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    k = int(np.argmax(ys))
    if 0 < k < len(xs) - 1 and min(ys[k - 1:k + 2]) > 0:
        y = np.log(ys[k - 1:k + 2])
        d = y[0] - 2 * y[1] + y[2]
        if d < 0:
            return float(xs[k] + 0.5 * (y[0] - y[2]) / d * (xs[1] - xs[0])), float(ys[k])
    return float(xs[k]), float(ys[k])


def local_maxima(ys: np.ndarray, frac: float = 0.5) -> int:
    top = ys.max()
    return int(sum(1 for i in range(1, len(ys) - 1)
                   if ys[i] >= ys[i - 1] and ys[i] >= ys[i + 1] and ys[i] >= frac * top))


def analyse(spec: str, meta: dict) -> dict:
    frames = np.load(SRC / f"linefocus_{spec}.npz")["frames"]
    rows = meta[spec]["frames"]
    offsets = [tuple(o) for o in meta["stig_offsets"]]
    df = np.asarray(meta["focus_offsets_um"], float)
    n = len(df)
    vals = {m: np.zeros((len(offsets), n)) for m in METRICS}
    ratio = np.zeros((len(offsets), n))
    for i, (img, r) in enumerate(zip(frames, rows)):
        a, b = divmod(i, n)
        q = quality(img)
        for m, fn in METRICS.items():
            vals[m][a, b] = fn(img, q)
        ratio[a, b] = q.direction_ratio
    out = {"offsets": offsets, "df_um": df.tolist(), "ratio": ratio.tolist(),
           "values": {m: v.tolist() for m, v in vals.items()}, "summary": []}
    for m, v in vals.items():
        _, ref_peak = peak(df, v[0])
        for a, off in enumerate(offsets):
            x, y = peak(df, v[a])
            floor = float(np.median(np.sort(v[a])[:5]))
            out["summary"].append({"metric": m, "offset": off, "peak_um": x, "peak_vs_stigmated": y / ref_peak,
                                   "peak_floor": y / max(floor, 1e-30), "maxima": local_maxima(v[a])})
    return out


def figure(res: dict) -> Path:
    specs = list(res)
    fig, axes = plt.subplots(3, len(specs), figsize=(5.2 * len(specs), 9.6), sharex=True)
    for j, spec in enumerate(specs):
        r = res[spec]
        df = np.asarray(r["df_um"])
        for i, m in enumerate(("provider", "balanced")):
            ax = axes[i, j]
            v = np.asarray(r["values"][m])
            norm = v[0].max()
            for a, off in enumerate(r["offsets"]):
                ax.plot(df, v[a] / norm, color=OFFSET_COLORS[a], lw=2, marker="o", ms=3.5,
                        label=f"stig offset ({off[0]:+.2f}, {off[1]:+.2f})")
            ax.set_yscale("log")  # the astigmatic curves are 5-15x below the stigmated peak on cpu
            ax.set_ylabel(f"{m} metric / stigmated peak (log)")
            ax.set_title(f"{spec}: {m} metric", loc="left", color=TEXT, fontsize=10.5)
        ax = axes[2, j]
        rat = np.asarray(r["ratio"])
        for a, off in enumerate(r["offsets"]):
            ax.plot(df, rat[a], color=OFFSET_COLORS[a], lw=2, marker="o", ms=3.5)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("direction ratio (1 = isotropic)")
        ax.set_xlabel("focus - reference focus (µm)")
        ax.set_title(f"{spec}: structure-tensor direction ratio", loc="left", color=TEXT, fontsize=10.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "fig_linefocus.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def table(res: dict) -> str:
    lines = ["| specimen | metric | stig offset | peak focus (µm) | peak / stigmated peak | peak / floor | maxima > half |",
             "|---|---|---|---:|---:|---:|---:|"]
    for spec, r in res.items():
        for s in r["summary"]:
            if s["metric"] == "tenengrad":
                continue
            lines.append(f"| {spec} | {s['metric']} | ({s['offset'][0]:+.2f}, {s['offset'][1]:+.2f}) | "
                         f"{s['peak_um']:+.0f} | {s['peak_vs_stigmated']:.2f} | {s['peak_floor']:.1f} | {s['maxima']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    meta = json.loads((SRC / "linefocus.json").read_text(encoding="utf-8"))
    res = {spec: analyse(spec, meta) for spec in ("cpu", "mems") if spec in meta}
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "linefocus_analysis.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (DATA / "linefocus_table.md").write_text(table(res), encoding="utf-8")
    print(table(res))
    print(figure(res))


if __name__ == "__main__":
    main()
