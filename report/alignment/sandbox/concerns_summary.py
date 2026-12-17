"""Tables and a drift figure from the follow-up sandbox probes (scripts/sandbox_concerns_probe.py).

    PYTHONPATH=src python report/alignment/sandbox/concerns_summary.py

Reads outputs/sandbox/concerns/*.json, copies them to data/concerns/, writes
data/concerns/concerns_tables.md and figures/fig_drift.png.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SRC = ROOT / "outputs" / "sandbox" / "concerns"
DATA = HERE / "data" / "concerns"
FIG = HERE / "figures"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#ee7fac"]
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "figure.facecolor": "white",
})


def load(name: str):
    p = SRC / f"{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def freshness_table(d: dict) -> str:
    lines = ["| Write | Old rows, 1st frame | Sharpness change, 1st frame vs settled | Median change, 1st frame vs settled |",
             "|---|---:|---:|---:|"]
    for w in d["writes"]:
        lines.append(f"| {w['write']} | {100 * w.get('old_rows_f1', 0):.1f} % | {100 * w.get('f1_score_vs_B', 0):+.1f} % | "
                     f"{100 * w.get('f1_median_vs_B', 0):+.1f} % |")
    return "\n".join(lines)


def drift_rate(frames: list[dict], pixel_nm: float) -> tuple[float, float]:
    """Linear fit of the shift (nm) over time; returns (nm/s, direction in degrees, image axes)."""
    t = np.array([f["t"] for f in frames])
    xy = np.array([f["shift_px"] for f in frames]) * pixel_nm
    if len(t) < 3 or np.ptp(t) <= 0:
        return float("nan"), float("nan")
    vx, vy = np.polyfit(t, xy[:, 0], 1)[0], np.polyfit(t, xy[:, 1], 1)[0]
    return float(np.hypot(vx, vy)), float(np.degrees(np.arctan2(vy, vx)))


def drift_series(drift: dict | None, drift2: dict | None) -> list[tuple[str, list[dict], float]]:
    """(label, frames, pixel nm) per run; drift: 512 x 384 frames, drift2: 512 x 384 at 10,000x."""
    out = []
    px10k, px2k = 0.127 / 10000 / 512 * 1e9, 0.127 / 2000 / 512 * 1e9
    if drift:
        for key, rec in drift.items():
            px = px2k if "2000" in key else px10k
            before = [f for f in rec["frames"] if f["tag"] == "before"]
            out.append((f"{key.replace('_', ' ')} (charging)", before, px))
            after = [f for f in rec["frames"] if f["tag"] != "before"]
            if after:
                out.append((f"{key.replace('_', ' ')} after clearHistory", after, px))
    if drift2:
        for spec, frames in drift2.items():
            before = [f for f in frames if f["tag"] == "before"]
            after = [f for f in frames if f["tag"] != "before"]
            out.append((f"{spec} 10000x{' (no charging)' if spec == 'mems' else ', second session'}", before, px10k))
            if after:
                out.append((f"{spec} 10000x after home", after, px10k))
    return out


def drift_table(series) -> str:
    lines = ["| Run | Frames | Time span (s) | Drift (nm/s) | Direction (deg) | Sharpness, last / first |",
             "|---|---:|---:|---:|---:|---:|"]
    for label, frames, px in series:
        v, ang = drift_rate(frames, px)
        span = frames[-1]["t"] - frames[0]["t"]
        lines.append(f"| {label} | {len(frames)} | {span:.1f} | {v:.0f} | {ang:+.0f} | "
                     f"{frames[-1]['score'] / frames[0]['score']:.2f} |")
    return "\n".join(lines)


def drift_figure(series) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    keep = [s for s in series if "clearHistory" not in s[0]]
    for i, (label, frames, px) in enumerate(keep[:4] + keep[4:]):
        t = np.array([f["t"] for f in frames])
        d = np.hypot(*np.array([f["shift_px"] for f in frames]).T) * px
        ax.plot(t - t[0], d, marker="o", ms=4, lw=2, color=SERIES[i % len(SERIES)] if i < 4 else TEXT2,
                ls="-" if i < 4 else "--", label=label)
    ax.set_xlabel("time since the first frame (s)")
    ax.set_ylabel("image shift from the first frame (nm)")
    ax.set_title("Charging drift at fixed settings (sandbox, seed 11)", loc="left", color=TEXT, fontsize=10.5)
    ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "fig_drift.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def shift_table(d: dict) -> str:
    """Image shift per micrometre from differences of two steps of the same control: the frames are
    all compared with one early reference, so each raw shift also holds the charging drift
    accumulated since then (cpu: about 4.5 px/s); a difference of two steps taken seconds apart
    cancels most of it."""
    by: dict[str, dict[float, list[float]]] = {}
    for m in d["moves"]:
        by.setdefault(m["control"], {})[m["value_um"]] = m["shift_px"]
    lines = ["| Control | Steps used (µm) | Image shift per µm (px, 512 x 384 at 10,000x; x right, y down) |",
             "|---|---|---|"]
    for c, steps in by.items():
        if 3.0 in steps and -3.0 in steps:
            a, b, dv = steps[3.0], steps[-3.0], 6.0
            used = "+3 and -3"
        elif 3.0 in steps and 1.0 in steps:
            a, b, dv = steps[3.0], steps[1.0], 2.0
            used = "+3 and +1"
        else:
            continue
        lines.append(f"| {c} | {used} | ({(a[0] - b[0]) / dv:+.1f}, {(a[1] - b[1]) / dv:+.1f}) |")
    lines += ["", f"Pixel at 10,000x, 512 x 384: {d['pixel_nm']:.1f} nm."]
    return "\n".join(lines)


def stig_table(d: dict) -> str:
    lines = ["| Specimen | Magnification | Stage (µm) | autoStig stigX | autoStig stigY | autoFocus (mm) |",
             "|---|---:|---|---:|---:|---:|"]
    for o in d["stig"]:
        lines.append(f"| {o['specimen']} | {o['mag']} | ({o['stage_um'][0]:+.0f}, {o['stage_um'][1]:+.0f}) | "
                     f"{o['stigX']:+.4f} | {o['stigY']:+.4f} | {o['focus'] * 1e3:.4f} |")
    return "\n".join(lines)


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for p in SRC.glob("*.json"):
        shutil.copy2(p, DATA / p.name)
    parts = []
    if (d := load("freshness")):
        parts += ["## Frame freshness (cpu, 10,000x, 256 x 192, 3 µs)", "", freshness_table(d), ""]
    series = drift_series(load("drift"), load("drift2"))
    if series:
        parts += ["## Drift at fixed settings", "", drift_table(series), ""]
        print(drift_figure(series))
    if (d := load("shift")):
        parts += ["## Beam shift and stage: image shift", "", shift_table(d), ""]
    if (d := load("stig")):
        parts += ["## Stigmator optimum and best focus across positions and magnifications", "", stig_table(d), "",
                  f"Simulated time of the built-in procedures (s): {d.get('autos_sim_s')}", ""]
    if (d := load("lens")):
        parts += ["## Final-lens alignment (cpu, 10,000x, 512 x 384)", "",
                  f"- Image shift between -25 and +25 µm defocus at apX = apY = 0: {np.round(d['s0_px'], 1).tolist()} px",
                  f"- Jacobian (px per unit of apX, apY): {np.round(d['jacobian_px_per_unit'], 2).tolist()}",
                  f"- One-step solution: {d['solution']}",
                  f"- autoLens: {d['autoLens_ap']}, swing {d['autoLens_swing']}",
                  f"- Best-focus sharpness, aligned / start: {d['sharpness_best_aligned_vs_start']}", ""]
    text = "\n".join(parts)
    (DATA / "concerns_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
