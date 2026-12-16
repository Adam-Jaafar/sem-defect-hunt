"""Build the figures and summary tables for report/alignment/README.md from report/alignment/data/*.csv.

    python report/alignment/make_figures.py

Writes report/alignment/figures/*.png and report/alignment/data/summary_tables.md. Offline only.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, FIGS = HERE / "data", HERE / "figures"
METHODS = ("provider", "v1", "v2")
LABELS = {"provider": "Provider baseline", "v1": "v1 (PDF)", "v2": "v2 (this work)"}
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
COLORS = {"provider": "#257de0", "v1": "#f47230", "v2": "#00b894"}
MARKERS = {"provider": "o", "v1": "s", "v2": "D"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SETS = [("101_130", "Dev 101-130"), ("501_515", "501-515 (PDF set)"), ("601_630", "601-630"),
        ("701_730", "701-730"), ("801_830", "801-830 (fresh)")]
HELD_OUT = [s for s, _ in SETS if s != "101_130"]
FIELD_LABELS = {"texture": "Synthetic texture", "cpu_aligned": "CPU", "mems_overview": "MEMS",
                "resist_bridge": "Resist"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 160, "figure.facecolor": "white",
})


def load(name):
    with (DATA / name).open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def paired(sets):
    rows = []
    for s in sets:
        for r in load(f"paired_{s}.csv"):
            r["set"] = s
            rows.append(r)
    return rows


def col(rows, method, key):
    return np.array([float(r[f"{method}_{key}"]) for r in rows])


def long_by(rows, cond):
    """Long-format rows (robustness/stress) grouped by method for one condition."""
    out = defaultdict(list)
    for r in rows:
        if r["condition"] == cond:
            out[r["method"]].append(r)
    return out


def stats(frames, focus, stig):
    return dict(frames=np.median(frames), frames_max=frames.max(), focus=np.median(focus),
                p90=np.percentile(focus, 90), max=focus.max(), over20=int((focus > 20).sum()),
                stig=np.median(stig), stig_p90=np.percentile(stig, 90), n=len(frames))


def wins(rows, a, b, key):
    x, y = col(rows, a, key), col(rows, b, key)
    return int((x < y).sum()), int((x == y).sum()), int((x > y).sum())


def dot_panel(ax, labels, values, xlabel, log=False):
    """Cleveland dot plot: one row per label, one marker per method."""
    y = np.arange(len(labels))[::-1]
    offsets = {"provider": .18, "v1": 0., "v2": -.18}
    for m in METHODS:
        ax.plot(values[m], y + offsets[m], MARKERS[m], ms=8, color=COLORS[m], mec="white", mew=1.2,
                label=LABELS[m], linestyle="none")
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelcolor=TEXT)
    if log:
        ax.set_xscale("log")
    else:
        ax.set_xlim(left=0)


def finish(fig, ax, title, fname):
    """Title and one shared legend above the panels, with a fixed margin in inches."""
    height = fig.get_size_inches()[1]
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.75 / height))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1 - 0.3 / height))
    fig.suptitle(title, x=.01, ha="left", y=1 - 0.02 / height, va="top", fontsize=11, color=TEXT)
    fig.savefig(FIGS / fname, bbox_inches="tight")
    plt.close(fig)


def fig_headline():
    names = [label for _, label in SETS]
    panels = [("frames", "Median frames per alignment"), ("focus_um", "Median |focus error|, µm"),
              ("stig", "Median stigmator error, control units")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), sharey=True)
    for ax, (key, xlabel) in zip(axes, panels):
        vals = {m: [np.median(col(paired([s]), m, key)) for s, _ in SETS] for m in METHODS}
        dot_panel(ax, names, vals, xlabel)
    finish(fig, axes[0], "Median over each seed set: v2 uses fewer frames and has lower errors on all five sets "
           "(120 paired starts per set; 60 for 501-515)", "fig1_headline_by_seed_set.png")


def fig_ecdf():
    rows = paired(HELD_OUT)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for m in METHODS:
        x = np.sort(col(rows, m, "focus_um"))
        ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", lw=2, color=COLORS[m], label=LABELS[m])
    ax.axvline(20, color=TEXT2, lw=1, ls="--")
    ax.text(22, .45, "20 µm", color=TEXT2, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 200)
    ax.set_xlabel("|Final focus error|, µm (log scale)")
    ax.set_ylabel("Fraction of starts at or below")
    ax.set_ylim(0, 1.01)
    ax.legend(loc="upper left")
    ax.set_title(f"Focus error distribution, held-out seeds 501-830 (n = {len(rows)} per method)",
                 loc="left", fontsize=11, color=TEXT)
    fig.savefig(FIGS / "fig2_focus_error_ecdf.png", bbox_inches="tight")
    plt.close(fig)


def fig_by_field():
    rows = paired(HELD_OUT)
    fields = list(FIELD_LABELS)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
    for ax, (key, xlabel, log) in zip(axes, [("focus_um", "Median |focus error|, µm (log scale)", True),
                                            ("stig", "Median stigmator error, control units", False)]):
        vals = {m: [np.median(col([r for r in rows if r["field"] == f], m, key)) for f in fields]
                for m in METHODS}
        dot_panel(ax, [FIELD_LABELS[f] for f in fields], vals, xlabel, log=log)
    finish(fig, axes[0], f"By specimen, held-out seeds 501-830 ({len(rows) // 4} starts per field)", "fig3_by_field.png")


def fig_conditions(rows, conds, labels, title, fname):
    fig, axes = plt.subplots(1, 3, figsize=(12, .55 * len(conds) + 1.9), sharey=True)
    panels = [("frames", "Median frames", False), ("focus_um", "Median |focus error|, µm (log)", True),
              ("stig", "Median stigmator error", False)]
    for ax, (key, xlabel, log) in zip(axes, panels):
        vals = {m: [np.median([float(r[key]) for r in long_by(rows, c)[m]]) for c in conds] for m in METHODS}
        dot_panel(ax, labels, vals, xlabel, log=log)
    finish(fig, axes[0], title, fname)


def table(header, body):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in body]
    return "\n".join(lines)


def fmt(st):
    return (f"{st['frames']:.0f} ({st['frames_max']:.0f})", f"{st['focus']:.2f}", f"{st['p90']:.1f}",
            f"{st['max']:.1f}", str(st["over20"]), f"{st['stig']:.4f}", f"{st['stig_p90']:.3f}")


def summary_tables():
    out = []
    head = ["Seeds", "Method", "Frames med (max)", "Focus med µm", "Focus p90", "Focus max", ">20 µm",
            "Stig med", "Stig p90"]
    body = []
    for s, label in SETS + [("held", "Held-out pooled 501-830")]:
        rows = paired(HELD_OUT) if s == "held" else paired([s])
        for m in METHODS:
            body.append([label, m, *fmt(stats(col(rows, m, "frames"), col(rows, m, "focus_um"),
                                              col(rows, m, "stig")))])
    out += ["## Paired benchmark (default simulator)", table(head, body)]

    body = []
    for s, label in SETS + [("held", "Held-out pooled 501-830")]:
        rows = paired(HELD_OUT) if s == "held" else paired([s])
        for other in ("provider", "v1"):
            cells = [f"{w}/{t}/{l}" for w, t, l in (wins(rows, "v2", other, k) for k in ("frames", "focus_um", "stig"))]
            body.append([label, other, len(rows), *cells])
    out += ["## Pairwise v2 vs other (v2 better / tie / v2 worse)",
            table(["Seeds", "vs", "n", "Frames", "Focus", "Stig"], body)]

    rows = paired(HELD_OUT)
    body = []
    for f, fl in FIELD_LABELS.items():
        sub = [r for r in rows if r["field"] == f]
        for m in METHODS:
            st = stats(col(sub, m, "frames"), col(sub, m, "focus_um"), col(sub, m, "stig"))
            body.append([fl, m, *fmt(st)])
    out += ["## By field, held-out pooled 501-830", table(["Field", "Method", *head[2:]], body)]

    body = []
    for f, fl in FIELD_LABELS.items():
        sub = [r for r in rows if r["field"] == f]
        for other in ("provider", "v1"):
            cells = [f"{w}/{t}/{l}" for w, t, l in (wins(sub, "v2", other, k) for k in ("frames", "focus_um", "stig"))]
            body.append([fl, other, len(sub), *cells])
    out += ["## By field pairwise, held-out pooled (v2 better / tie / v2 worse)",
            table(["Field", "vs", "n", "Frames", "Focus", "Stig"], body)]

    v2_status = Counter((r["v2_status"], r["v2_stig_mode"]) for r in paired([s for s, _ in SETS]))
    out += ["## v2 status over all 540 paired starts", str(dict(v2_status))]

    for name in ("robustness", "stress"):
        path = DATA / f"{name}.csv"
        if not path.is_file():
            continue
        rows = load(f"{name}.csv")
        conds = list(dict.fromkeys(r["condition"] for r in rows))
        body = []
        for c in conds:
            g = long_by(rows, c)
            for m in METHODS:
                st = stats(*(np.array([float(r[k]) for r in g[m]]) for k in ("frames", "focus_um", "stig")))
                status = dict(Counter(r["status"] for r in g[m])) if m != "provider" else ""
                body.append([c, m, *fmt(st), status])
            # pairwise v2 vs provider within the condition (rows are aligned by field/seed)
            p, v = g["provider"], g["v2"]
            pw = [f"{sum(float(a[k]) < float(b[k]) for a, b in zip(v, p))}/{len(v)}" for k in ("frames", "focus_um", "stig")]
            body.append([c, "v2<provider", "", *pw, "", "", "", ""])
        out += [f"## {name}", table(["Condition", "Method", *head[2:], "Status"], body)]

    (DATA / "summary_tables.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")
    print("\n\n".join(out))


def main():
    FIGS.mkdir(exist_ok=True)
    fig_headline()
    fig_ecdf()
    fig_by_field()
    if (DATA / "robustness.csv").is_file():
        rows = load("robustness.csv")
        conds = list(dict.fromkeys(r["condition"] for r in rows))
        labels = [c.replace("dof", "DoF ").replace("_noise", " µm, noise ×") for c in conds]
        fig_conditions(rows, conds, labels, "Simulator robustness: depth of field and noise (seeds 101-115, 60 starts each)",
                       "fig4_robustness.png")
    if (DATA / "stress.csv").is_file():
        rows = load("stress.csv")
        conds = list(dict.fromkeys(r["condition"] for r in rows))
        labels = [c.replace("focus", "Start defocus ").replace("stig", "Start stig |s| = ") +
                  (" ± 50 µm" if c.startswith("focus") else "") for c in conds]
        fig_conditions(rows, conds, labels, "Stress: start errors beyond the benchmark range (seeds 801-815, 60 starts each)",
                       "fig5_stress.png")
    summary_tables()


if __name__ == "__main__":
    main()
