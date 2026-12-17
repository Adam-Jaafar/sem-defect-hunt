"""Figures for the practice-run report (report/practice/README.md), from the saved practice outputs.

    python report/practice/practice_figures.py

Reads outputs/practice/ (frames as .npy / .png, result.json, trace.json); writes report/practice/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "outputs" / "practice"
TS, GP, CA = P / "try-hunt-track-short", P / "try-hunt-gap-particle", P / "try-hunt-cone-angle"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Reference palette (dataviz skill, light mode): text inks, categorical slots 1-2.
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 9, "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.edgecolor": TEXT2, "axes.titlesize": 9,
                     "axes.titleweight": "bold", "figure.facecolor": "white"})


def load(path: Path) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path).astype(float)
    a = np.asarray(Image.open(path).convert("L"), dtype=float)
    return a


def show(ax, img: np.ndarray, title: str, note: str = "") -> None:
    lo, hi = np.percentile(img, 1), np.percentile(img, 99)
    if hi - lo < 1e-3 * max(abs(hi), 1.0):  # uniform (saturated) frame: absolute scale, white stays white
        lo, hi = 0.0, (65535.0 if img.max() > 255 else 255.0)
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_title(title, loc="left")
    if note:  # wrapped, so a long note does not make tight_layout shrink every panel
        import textwrap
        ax.text(0.01, -0.02, "\n".join(textwrap.wrap(note, 34)), transform=ax.transAxes, va="top", ha="left",
                fontsize=8, color=TEXT2)
    ax.set_xticks([])
    ax.set_yticks([])


def save(fig, name: str) -> None:
    fig.savefig(FIG / name, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG / name)


def fig_gun_start() -> None:
    fig, ax = plt.subplots(2, 2, figsize=(9, 7))
    show(ax[0, 0], load(TS / "start.npy"), "track-short: start, 10,000x",
         "gun transmission 0.036, probe current 1.2 pA: noise only")
    show(ax[0, 1], load(TS / "column" / "look_start_200x.npy"), "track-short: after align_gun, 200x",
         "T 1.000, 32.7 pA: structure visible")
    show(ax[1, 0], load(GP / "column" / "start.npy"), "gap-particle: start, 880x",
         "T 0.044, 1.5 pA: noise only")
    show(ax[1, 1], load(GP / "column" / "look_start_200x.npy"), "gap-particle: after align_gun, 200x",
         "T 1.000, 34.3 pA (12 writes)")
    fig.suptitle("Problem 1. Both practice runs start with the gun misaligned", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig1_gun_at_start.png")


def gun_points():
    opt = {"gtX": -0.0881, "gtY": -0.352, "gsX": 0.1886, "gsY": -0.2806}
    k = {"gtX": 16.7, "gtY": 16.7, "gsX": 10.0, "gsY": 10.0}
    pts = []
    for sub in ("column", "column_s200"):
        r = json.loads((TS / sub / "result.json").read_text(encoding="utf-8"))
        c = {a: r["gun_log"][0][a] for a in opt}
        for g in r["gun_log"][1:]:
            axis = g["step"].split()[0]
            for x, t in g["points"].items():
                cc = dict(c, **{axis: float(x)})
                pred = float(np.exp(-sum(k[a] * (cc[a] - opt[a]) ** 2 for a in opt)))
                pts.append((axis, pred, float(t)))
            c[axis] = g[axis]
    return pts


def fig_gun_model() -> None:
    pts = gun_points()
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    lo = 1e-4
    ax.plot([lo, 1.2], [lo, 1.2], color=TEXT2, lw=1, ls="--", label="measured = model")
    for group, color, marker, label in ((("gtX", "gtY"), BLUE, "o", "tilt axis varied (k = 16.7)"),
                                        (("gsX", "gsY"), ORANGE, "s", "shift axis varied (k = 10)")):
        sel = [(p, t) for a, p, t in pts if a in group]
        ax.scatter([p for p, _ in sel], [t for _, t in sel], s=40, color=color, marker=marker,
                   edgecolor="white", linewidth=0.8, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, 1.5)
    ax.set_ylim(lo, 1.5)
    ax.set_xlabel("model: exp(-sum k (x - x*)^2)")
    ax.set_ylabel("measured gunTransmission")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title(f"Gun transmission is an exact separable Gaussian ({len(pts)} read-outs, track-short)",
                 loc="left")
    save(fig, "fig2_gun_model.png")


def fig_gun_rewrite() -> None:
    r = json.loads((GP / "column" / "result.json").read_text(encoding="utf-8"))
    cps = r["checkpoints"]
    fig = plt.figure(figsize=(11, 4.2))
    ax = fig.add_axes([0.05, 0.16, 0.36, 0.7])
    x = [c["time_used"] for c in cps]
    y = [c["T"] for c in cps]
    ax.plot(x, y, color=BLUE, lw=2, marker="o", ms=8, markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for c in cps:
        txt = (f"{c['label']}\nT {c['T']:.3f}, {c['pA']:.1f} pA" if c["T"] >= 0.01
               else f"{c['label']}\nT {c['T']:.4f}, {c['pA']:.2f} pA")
        ax.annotate(txt, (c["time_used"], c["T"]),
                    textcoords="offset points", xytext=(4, -26 if c["T"] > 0.5 else 8), fontsize=7.5, color=TEXT)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 3)
    ax.set_xlim(-5, 150)
    ax.set_xlabel("run time used [s] (server budget clock)")
    ax.set_ylabel("gunTransmission")
    ax.grid(color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("gap-particle: aligned, then rewritten during the verification", loc="left")
    a2 = fig.add_axes([0.45, 0.08, 0.26, 0.8])
    show(a2, load(TS / "column_s200" / "after_2000x.npy"), "track-short 2000x after the rewrite",
         "gun at (-0.198, -0.011, 0.124, -0.027)\n1.9 pA")
    a3 = fig.add_axes([0.73, 0.08, 0.26, 0.8])
    show(a3, load(GP / "column" / "final_10000x.npy"), "gap-particle 10,000x after the rewrite",
         "gun at (0.123, 0.227, 0.203, 0.136)\n0.34 pA")
    fig.suptitle("Problem 2. The gun controls are rewritten during the run, without a write of ours", x=0.01,
                 ha="left", fontweight="bold")
    save(fig, "fig3_gun_rewrite.png")


def fig_survey_rotation() -> None:
    tr = json.loads((GP / "trace_10000x" / "trace.json").read_text(encoding="utf-8"))
    survey = load(GP / "trace_10000x" / "frames" / "025.png")
    h, w = survey.shape
    c = json.loads((GP / "column" / "result.json").read_text(encoding="utf-8"))["controls_before"]
    a = float(c["srot"]) + float(c["rot"])
    px = 0.127 / 200.0 / w * 1e6  # um per survey pixel
    dx, dy = tr["moved_um"]
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    p = -(rot @ np.array([dx, dy])) / px  # chosen patch, pixel offset from the centre
    p_old = rot @ p  # where the unrotated move put the field centre
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
    show(ax[0], survey, f"200x survey at the start field (srot + rot = {np.degrees(a):.0f} deg)")
    cx, cy = w / 2, h / 2
    ax[0].plot(cx, cy, marker="+", ms=12, color="white", mew=2)
    ax[0].plot(cx + p[0], cy + p[1], marker="o", ms=14, mfc="none", mec=BLUE, mew=2.5,
               label="chosen patch: where the rotation-aware move goes")
    ax[0].plot(cx + p_old[0], cy + p_old[1], marker="X", ms=12, color=ORANGE, mec="white", mew=1,
               label="where the old unrotated move went (~250 um off)")
    ax[0].plot([], [], marker="+", ms=10, color=TEXT, ls="none", mew=2, label="field centre (start)")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False, fontsize=8)
    show(ax[1], load(GP / "trace_10000x" / "frames" / "017.png"), "start field, 10,000x (WD -90 um)",
         "focus scan -570 to +330 um: no peak, so a hold")
    show(ax[2], load(GP / "trace_10000x" / "frames" / "045.png"), "chosen patch, 10,000x, after the fix",
         "ready, stigmators corrected, focus WD -164 um")
    fig.suptitle("Problem 3. The survey move ignored the scan and stage rotation (fixed)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig4_survey_rotation.png")


def fig_stage_and_tilt() -> None:
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.9))
    show(ax[0], load(GP / "trace_10000x" / "frames" / "051.png"), "last frame at the patch (#51)",
         "focus WD -164 um: sharp")
    show(ax[1], load(GP / "trace_10000x" / "frames" / "052.png"), "first frame after the move back (#52)",
         "rows from both fields: no settle after a stage move")
    show(ax[2], load(GP / "trace_10000x" / "final.png"), "start field with the patch's focus",
         "stage tilted 28 deg: 277 um of travel ~ 130 um of height")
    fig.suptitle("Problems 4 and 5. Torn frame after a stage move (fixed); focus does not transfer on a "
                 "tilted stage (open)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig5_stage_move_and_tilt.png")


def fig_charging() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.9))
    show(ax[0], load(TS / "column" / "look_start_1000x.npy"), "track-short (asic), 1000x",
         "white line streaks and a dark square left by earlier 10,000x scans")
    show(ax[1], load(GP / "trace_10000x" / "frames" / "047.png"), "gap-particle (soimems), 10,000x",
         "streaks on the right half while the stigmators are searched")
    fig.suptitle("Problem 6. Charging streaks are not caught by the charging guard", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig6_charging_streaks.png")


def fig_cone_angle() -> None:
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    show(ax[0], load(CA / "column" / "frames_2000x" / "004.png"), "metalens 2000x, first run",
         "charging streaks fill the frame; 0 % clipped")
    show(ax[1], load(CA / "column" / "frames_2000x" / "016.png"), "first run: focus search at 400x",
         "focus WD -7.7 mm: the search ran to the lens limit")
    show(ax[2], load(CA / "column_fix" / "frames_2000x" / "024.png"), "low vacuum, after a 230 um survey move",
         "60 Pa, lvd; streak-free on the fresh area (not at the start)")
    show(ax[3], load(CA / "column_fix" / "frames_2000x" / "041.png"), "after the fix: focus WD -1000 um",
         "window edge; the field moved with focus (aperture?)")
    fig.suptitle("Problem 8. cone-angle (coating locked): streaks fooled the focus search; with the fixes "
                 "the search stays in the window but still does not converge", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig7_cone_angle.png")


def streak_rows_of(paths) -> list[float]:
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from sem_defect_hunt.specimen_prep import streak_fraction
    return [100 * streak_fraction(load(p_).astype(float)) for p_ in paths]


def fig_retest() -> None:
    """cone-angle re-test after a restart: what each stage saw."""
    R = CA / "column_retest"
    panels = [
        (R / "start.png", "1. start (1180x)", "gun misaligned: T 0.057, noise"),
        (R / "after_gun.png", "2. after align_gun (1180x)", "T 1.000, 30 pA; streaks at once"),
        (R / "look_start_200x.png", "3. start position, 200x", "bright metalens disc, streaks"),
        (R / "focus_probe_2000x" / "f-290.png", "4. focus probe, 2000x, WD -290 um", "high vacuum: streaks only"),
        (R / "frames_2000x" / "020.png", "5. low vacuum (60 Pa, lvd), 2000x", "still streaks: 19-29 % of rows"),
        (R / "frames_10000x" / "013.png", "6. 500x survey", "structure found 92 um away"),
        (R / "frames_10000x" / "022.png", "7. patch, 2000x, WD -90 um", "test structure, sharp, few streaks"),
        (R / "frames_10000x" / "017.png", "8. patch, 10,000x, WD -90 um", "lvd noise, almost no edges: hold"),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(13, 6.4))
    for a, (path, title, note) in zip(ax.flat, panels):
        show(a, load(path), title, note)
    fig.suptitle("cone-angle re-test after restart: streaks at the start position survive low vacuum; the "
                 "test structure 92 um away is clean at 2000x but too noisy at 10,000x", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig8_cone_angle_retest.png")


def fig_streak_timeline() -> None:
    """Bright-line rows per alignment frame in both low-vacuum cone-angle runs."""
    runs = [
        ("Earlier run (2000x stage)", sorted((CA / "column_fix" / "frames_2000x").glob("*.png")),
         [(2.5, "low vacuum on"), (21.5, "survey move 230 um"), (42.5, "back to start")]),
        ("Re-test (2000x, then 10,000x stage)", sorted((CA / "column_retest" / "frames_2000x").glob("*.png"))
         + sorted((CA / "column_retest" / "frames_10000x").glob("*.png")),
         [(2.5, "low vacuum on"), (36.5, "survey move 92 um"), (51.5, "back to start")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for a, (title, paths, events) in zip(axes, runs):
        y = streak_rows_of(paths)
        x = np.arange(1, len(y) + 1)
        a.plot(x, y, color=BLUE, lw=2, marker="o", ms=4, mec="white", mew=1)
        a.axhline(10, color=TEXT2, lw=1, ls="--")
        a.text(len(y), 11, "streak screen 10 %", ha="right", va="bottom", fontsize=8, color=TEXT2)
        for xe, label in events:
            a.axvline(xe, color=ORANGE, lw=1.5)
            a.text(xe + 0.5, 33, label, rotation=90, va="top", ha="left", fontsize=8, color=TEXT)
        a.set_title(title, loc="left")
        a.set_xlabel("alignment frame")
        a.set_ylim(-1, 34)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    axes[0].set_ylabel("bright-line rows (%)")
    fig.suptitle("Streaks build up with dose on any area, even in low vacuum; only a fresh or rested area "
                 "starts clean",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, "fig9_streak_timeline.png")


def _status(a: dict | None) -> str:
    if not a:
        return "not run"
    moved = a.get("moved_um") or [0, 0]
    far = float(np.hypot(*moved))
    return f"{a.get('status')}, {a.get('frames')} frames" + (f", moved {far:.0f} um" if far > 1 else "")


def fig_batch(tag: str = "batch") -> None:
    """Practice batch: per problem, row 1 the reconnaissance (start, gun, looks at the start position and the
    stage centre), row 2 the v2.2.1 alignments: the last frame on the aligned field next to the frame back at
    the start field (on a tilted stage the focus does not carry back)."""
    for d in sorted(P.glob(f"try-hunt-*/column_{tag}")):
        f = d / "result.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        short = r["challenge"].replace("try-hunt-", "")
        t0 = (r.get("before") or {}).get("gunTransmission")

        def pick(name):
            q = d / name
            return q.with_suffix(".npy") if q.with_suffix(".npy").exists() else q

        row1 = [("start.png", "start", f"T {t0:.3f}, frames are noise" if isinstance(t0, float) else ""),
                ("after_gun.png", "after align_gun", f"T {r.get('gun_T') or 0:.3f}"),
                ("look_start_100x.png", "start position, 100x", ""),
                ("look_start_1000x.png", "start position, 1000x", ""),
                ("look_centre_100x.png", "stage centre, 100x", ""),
                ("look_centre_1000x.png", "stage centre, 1000x", "")]
        row1 = [(pick(n), t, note) for n, t, note in row1 if (d / n).exists()]
        row2 = []
        for mag, final in ((2000, "after_2000x.png"), (10000, "final_10000x.png")):
            frames = sorted((d / f"frames_{mag}x").glob("*.png"))
            a = r.get(f"align_{mag}")
            if len(frames) >= 2:
                row2.append((frames[-2], f"{mag:,}x: last frame on the field", _status(a)))
            if (d / final).exists():
                row2.append((pick(final), f"{mag:,}x: back at the start field", ""))
        if not row1 and not row2:
            continue
        ncol = max(len(row1), len(row2), 1)
        fig, ax = plt.subplots(2, ncol, figsize=(2.45 * ncol, 5.6))
        for k, items in enumerate((row1, row2)):
            for c in range(ncol):
                if c < len(items):
                    path, title, note = items[c]
                    show(ax[k, c], load(path), title, note)
                else:
                    ax[k, c].axis("off")
        brief = " ".join((r.get("brief") or "").split())
        fig.suptitle(f"{short} ({r.get('specimen')}): {brief[:150]}{'...' if len(brief) > 150 else ''}",
                     x=0.01, ha="left", fontweight="bold")
        fig.tight_layout()
        save(fig, f"batch_{short}.png")


def fig_exposure_after_coat(tag: str = "batch") -> None:
    """Problem 13: per frame of the 2000x pass, the signal (median, saturated fraction) and the brightness
    setting; the coat and the coarse-magnification frames marked."""
    cases = [("gap-particle", "gap-particle"), ("patch-unetched", "patch-unetched")]
    fig, ax = plt.subplots(2, 2, figsize=(12, 5.6), sharex="col", gridspec_kw={"height_ratios": [1.3, 1]})
    for c, (short, label) in enumerate(cases):
        fm = json.loads((P / f"try-hunt-{short}" / f"column_{tag}" / "frames_2000x" / "frames.json").read_text())
        i = np.array([f["i"] for f in fm])
        med = np.array([f["median"] for f in fm])
        white = np.array([f["white"] for f in fm])
        bright = np.array([f["set"].get("brightness", np.nan) for f in fm], dtype=float)
        mag = np.array([f["set"].get("mag", 2000.0) for f in fm], dtype=float)
        coat = next((f["i"] for f in fm if f["set"].get("coat")), None)
        for a in ax[:, c]:
            for k, m in zip(i, mag):  # coarse / survey frames shaded
                if m < 2000:
                    a.axvspan(k - 0.5, k + 0.5, color=GRID, lw=0)
            if coat:
                a.axvline(coat - 0.5, color=TEXT2, lw=1, ls="--")
            a.grid(axis="y", color=GRID, lw=0.8)
            a.set_axisbelow(True)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
        a = ax[0, c]
        a.plot(i, med, color=BLUE, lw=2, marker="o", ms=4, label="median signal")
        a.plot(i, white, color=ORANGE, lw=2, marker="s", ms=4, label="saturated fraction")
        a.set_ylim(-0.03, 1.05)
        a.set_title(f"{label}: v2.2.1 at 2000x, every frame", loc="left")
        if coat:
            a.text(coat - 0.3, 1.02, "coat", color=TEXT2, fontsize=8, va="top")
        a = ax[1, c]
        a.plot(i, bright, color=BLUE, lw=2, drawstyle="steps-mid")
        a.set_ylim(-5, 55)
        a.set_xlabel("frame (shaded: 400x / 200x frames)")
    ax[0, 0].set_ylabel("fraction of full scale")
    ax[1, 0].set_ylabel("brightness setting")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", frameon=False, ncol=2)
    fig.suptitle("After a coat the signal keeps rising, and nothing re-checks the exposure during a search: frames saturate",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig10_exposure_after_coat.png")


if __name__ == "__main__":
    fig_gun_start()
    fig_gun_model()
    fig_gun_rewrite()
    fig_survey_rotation()
    fig_stage_and_tilt()
    fig_charging()
    fig_cone_angle()
    fig_retest()
    fig_streak_timeline()
    fig_batch()
    fig_exposure_after_coat()
