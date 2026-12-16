"""Summary tables and figures for the live sandbox validation (report/alignment/sandbox/README.md).

    python report/alignment/sandbox/summarize.py

Reads data/<run>/trials.csv and data/<run>/reference_<specimen>.json (copied from
outputs/sandbox/validation/<run>/) and writes data/summary_tables.md and figures/*.png.
Offline only.

A specimen's reference is treated as invalid when autoCB drove contrast to its ceiling
(>= 99 %): the field at the stage centre was saturated or featureless, and autoFocus
there is not trustworthy. It is invalid when the reference frame itself scores zero sharpness
(fully saturated, as on the charging insect at 10,000x). It is also invalid when the dense focus sweep disagrees with
autoFocus by more than 50 um (a flat focus curve); runs of the same specimen at the same
magnification and seed share that verdict. Error statistics use valid references only.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGS = HERE / "figures"
REGIMES = {  # label -> (runs, description)
    "10k_far": (["main_10k", "main_10k_b", "v21b_10k_far"], "10,000x, start defocus 100-300 um, stigmators 0.1-0.3"),
    "10k_near": (["near_10k", "near_10k_b", "v21b_10k_near"], "10,000x, start defocus 20-80 um, stigmators 0.05-0.15"),
    "2k_far": (["low_2k", "v21c_2k_far"], "2,000x, start defocus 100-300 um, stigmators 0.1-0.3"),
    "dwell": (["near_10k_dwell"], "10,000x near starts: v2 at 1 us vs 3 us scan dwell (diagnostic)"),
    "v21_stale": (["v21_10k_far", "v21_10k_near", "v21_2k_far"],
                  "v2.1 before the adapter waited an extra frame after a magnification change (diagnostic; "
                  "same starts as the v21b runs for cpu and mems)"),
}
METHODS = ("provider", "v1", "v2", "v2_d3", "v21", "v21_np")
LABELS = {"provider": "Provider baseline", "v1": "v1", "v2": "v2", "v2_d3": "v2, 3 us dwell",
          "v21": "v2.1", "v21_np": "v2.1 without WD prior"}
# Categorical slots 1-6 of the reference palette, fixed order (slots 1-3 as in make_figures.py).
COLORS = {"provider": "#257de0", "v1": "#f47230", "v2": "#00b894", "v2_d3": "#f2a600",
          "v21": "#ee7fac", "v21_np": "#008a17"}
MARKERS = {"provider": "o", "v1": "s", "v2": "D", "v2_d3": "^", "v21": "P", "v21_np": "X"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "figure.facecolor": "white",
})


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def ref_ok(ref: dict) -> bool:
    """autoCB below its contrast ceiling, and the reference frame is not fully saturated."""
    sharp = ref.get("check_sharp_ref")
    return float(ref["auto"]["contrast"]) < 99.0 and (sharp is None or max(sharp) > 0.0)


def load_run(run: str, regime: str) -> tuple[list[dict], dict]:
    d = DATA / run
    if not (d / "trials.csv").is_file():
        return [], {}
    refs = {p.stem.removeprefix("reference_"): json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(d.glob("reference_*.json"))}
    with (d / "trials.csv").open(encoding="utf-8") as fh:
        rows = [{k: num(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    for r in rows:
        ref = refs.get(r["specimen"], {})
        r["run"], r["regime"] = run, regime
        r["valid_ref"] = bool(ref) and ref_ok(ref)
        r["abs_focus"] = abs(r["focus_err_um"])
        r["abs_start"] = abs(r["start_focus_err_um"])
        r["held"] = str(r["status"]).startswith("hold_") or r["status"] == "error"
        r["converged"] = r["abs_focus"] <= 20 and r["stig_err"] <= 0.05
        r["focus_ok"] = r["abs_focus"] <= 20
    return rows, refs


def med(a) -> float:
    a = [x for x in a if isinstance(x, float) and np.isfinite(x)]
    return float(np.median(a)) if a else float("nan")


def method_table(rows: list[dict], title: str) -> list[str]:
    out = [f"### {title}", "",
           "| Method | Runs | Focus within 20 um | Focus within 20 um and stig within 0.05 | Held | Median frames "
           "| Median writes | Median wall time (s) | Median abs focus error (um) | Median stig error "
           "| Median optical quality |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for m in METHODS:
        sub = [r for r in rows if r["method"] == m]
        if not sub:
            continue
        out.append(f"| {LABELS[m]} | {len(sub)} | {sum(r['focus_ok'] for r in sub)} | {sum(r['converged'] for r in sub)} "
                   f"| {sum(r['held'] for r in sub)} | {med([r['frames'] for r in sub]):.0f} "
                   f"| {med([r['writes'] for r in sub]):.0f} | {med([r['wall_s'] for r in sub]):.1f} "
                   f"| {med([r['abs_focus'] for r in sub]):.1f} | {med([r['stig_err'] for r in sub]):.3f} "
                   f"| {med([r['optical_quality'] for r in sub]):.2f} |")
    return out + [""]


def paired_table(rows: list[dict], title: str) -> list[str]:
    key = {(r["run"], r["specimen"], r["trial"], r["method"]): r for r in rows}
    trials = sorted({(r["run"], r["specimen"], r["trial"]) for r in rows})
    out = [f"### {title}", "",
           "| Method vs provider | Pairs | Fewer frames | Lower abs focus error | Lower stig error | Higher optical quality |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for m in METHODS[1:]:
        pairs = [(key[t + (m,)], key[t + ("provider",)]) for t in trials
                 if t + (m,) in key and t + ("provider",) in key]
        if pairs:
            out.append(f"| {LABELS[m]} | {len(pairs)} | {sum(a['frames'] < b['frames'] for a, b in pairs)} "
                       f"| {sum(a['abs_focus'] < b['abs_focus'] for a, b in pairs)} "
                       f"| {sum(a['stig_err'] < b['stig_err'] for a, b in pairs)} "
                       f"| {sum(a['optical_quality'] > b['optical_quality'] for a, b in pairs)} |")
    return out + [""]


def status_table(rows: list[dict], title: str) -> list[str]:
    out = [f"### {title}", "", "| Method | End status counts |", "| --- | --- |"]
    for m in METHODS:
        c = Counter(str(r["status"]) for r in rows if r["method"] == m)
        if c:
            out.append(f"| {LABELS[m]} | {', '.join(f'{k}: {v}' for k, v in c.most_common())} |")
    return out + [""]


SWEEP_TOL_UM = 50.0


def run_mag(run: str) -> float | None:
    p = DATA / run / "args.json"
    return float(json.loads(p.read_text(encoding="utf-8"))["mag"]) if p.is_file() else None


def sweep_disagrees(ref: dict) -> bool:
    d = ref.get("sweep_minus_auto") or {}
    return abs(float(d.get("focus_um", 0.0))) > SWEEP_TOL_UM


def reference_table(all_refs: list[tuple[str, str, dict]], bad: set) -> list[str]:
    out = ["### Reference per run and specimen", "",
           "| Run | Specimen | autoCB brightness / contrast | Valid | Focus curve FWHM (um) | Sweep - auto focus (um) "
           "| Sweep - auto stig (x, y) | Texture ratio at 4 us |",
           "| --- | --- | --- | --- | ---: | ---: | --- | ---: |"]
    for run, name, r in all_refs:
        a = r["auto"]
        ok = ref_ok(r) and (name, run_mag(run)) not in bad
        cells = [run, name, f"{a['brightness']:.1f} / {a['contrast']:.1f}", "yes" if ok else "no"]
        d = r.get("sweep_minus_auto")
        if d:
            cells += [f"{r['focus_curve_width_um']:.0f}", f"{d['focus_um']:+.1f}",
                      f"{d['stigX']:+.3f}, {d['stigY']:+.3f}", f"{r['field']['texture_ratio']:.2f}"]
        else:
            cells += ["-", "-", "-", "-"]
        out.append("| " + " | ".join(cells) + " |")
    return out + [""]


def fig_focus_vs_start(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for m in ("provider", "v1", "v2", "v21", "v21_np"):
        for held in (False, True):
            pts = [r for r in rows if r["method"] == m and r["held"] == held]
            if pts:
                ax.scatter([r["abs_start"] for r in pts], [max(r["abs_focus"], 0.3) for r in pts], s=34,
                           marker=MARKERS[m], linewidths=1.4, facecolors="none" if held else COLORS[m],
                           edgecolors=COLORS[m], label=LABELS[m] + (" (held)" if held else ""))
    ax.plot([15, 310], [15, 310], color=TEXT2, lw=1, ls="--")
    ax.text(212, 150, "end = start", color=TEXT2, ha="right", fontsize=9)
    ax.axhline(20, color=TEXT2, lw=.8, ls=":")
    ax.text(312, 21.5, "20 µm", color=TEXT2, ha="right", fontsize=9)
    ax.set_yscale("log")
    ax.set_xlabel("Start defocus from reference (µm)")
    ax.set_ylabel("End focus error (µm, log)")
    ax.set_title("Live sandbox, 10,000× (valid references): end focus error by start defocus",
                 loc="left", color=TEXT, fontsize=10.5)
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_cost_quality(rows: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    for m in ("provider", "v1", "v2", "v21", "v21_np"):
        sub = [r for r in rows if r["method"] == m and np.isfinite(r["optical_quality"])]
        if sub:
            ax.scatter([r["frames"] for r in sub], [r["optical_quality"] for r in sub], s=34, marker=MARKERS[m],
                       facecolors=[("none" if r["held"] else COLORS[m]) for r in sub], edgecolors=COLORS[m],
                       linewidths=1.4, label=LABELS[m])
    ax.axhline(1, color=TEXT2, lw=.8, ls=":")
    ax.text(14.5, 1.03, "reference sharpness", color=TEXT2, ha="left", fontsize=9)
    ax.set_xlabel("Frames used")
    ax.set_ylabel("Optical quality (sharpness / reference)")
    ax.set_title("Cost and result per run, all regimes, valid references (hollow = held)",
                 loc="left", color=TEXT, fontsize=10.5)
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    rows, all_refs = [], []
    for regime, (runs, _) in REGIMES.items():
        for run in runs:
            r, refs = load_run(run, regime)
            rows += r
            all_refs += [(run, name, ref) for name, ref in refs.items()]
    bad = {(name, run_mag(run)) for run, name, ref in all_refs if sweep_disagrees(ref)}
    for r in rows:
        if (r["specimen"], run_mag(r["run"])) in bad:
            r["valid_ref"] = False
    valid = [r for r in rows if r["valid_ref"]]
    lines = ["# Live sandbox validation: summary tables", "",
             "Generated by `summarize.py`. Errors are measured from the sandbox reference (autoCB, then autoFocus "
             "and autoStig, repeated). Only specimens with a valid reference are included in the method tables "
             "(see the last table). Optical quality = sharpness at the end focus and stigmators, with reference "
             "brightness/contrast, 256 x 192 at 4 us, divided by the sharpness at the reference.", ""]
    for regime, (runs, desc) in REGIMES.items():
        sub = [r for r in valid if r["regime"] == regime]
        if not sub:
            continue
        specs = sorted({r["specimen"] for r in sub})
        lines += [f"## {regime}: {desc}", "", f"Specimens with a valid reference: {', '.join(specs)}.", ""]
        lines += method_table(sub, "All runs")
        lines += paired_table(sub, "Paired with the provider (same start)")
        lines += status_table(sub, "End status")
        if regime == "dwell":
            lines += ["Median texture ratio of the first frame: " + ", ".join(
                f"{LABELS[m]} {med([r['texture0'] for r in sub if r['method'] == m]):.2f}"
                for m in ("v2", "v2_d3")) + " (v2 holds below 1.1).", ""]
        for spec in specs:
            lines += method_table([r for r in sub if r["specimen"] == spec], f"Specimen: {spec}")
        same = [r for r in sub if str(r["run"]).startswith(("v21b", "v21c"))]
        for spec in sorted({r["specimen"] for r in same}):
            lines += method_table([r for r in same if r["specimen"] == spec],
                                  f"Specimen: {spec}, v2.1 run only (all methods from the same starts)")
    invalid = [r for r in rows if not r["valid_ref"]]
    lines += ["## Runs on specimens with an invalid reference (not used above)", ""]
    lines += status_table(invalid, "End status")
    lines += reference_table(all_refs, bad)
    DATA.mkdir(exist_ok=True)
    (DATA / "summary_tables.md").write_text("\n".join(lines), encoding="utf-8")
    FIGS.mkdir(exist_ok=True)
    fig_focus_vs_start([r for r in valid if r["regime"] in ("10k_far", "10k_near")],
                       FIGS / "fig_s1_focus_error_vs_start.png")
    fig_cost_quality([r for r in valid if r["regime"] not in ("dwell", "v21_stale")], FIGS / "fig_s2_cost_vs_quality.png")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
