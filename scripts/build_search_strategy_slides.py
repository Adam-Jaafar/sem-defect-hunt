"""Build an illustrated PowerPoint slide deck documenting the Center-Out SEM Search Strategy."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "search_strategy"
FIG_DIR = OUT_DIR / "figures"
PROBES_DIR = Path(
    r"C:\Users\ajaafar6\.gemini\antigravity\brain\e1083dad-5268-4f00-a259-06d5594ceb4a\scratch\sandbox_probes"
)

# Color palette (clean technical navy / slate / teal)
NAVY = (15 / 255, 29 / 255, 56 / 255)
TEAL = (14 / 255, 138 / 255, 152 / 255)
CORAL = (214 / 255, 79 / 255, 59 / 255)
AMBER = (217 / 255, 130 / 255, 24 / 255)
GREEN = (34 / 255, 139 / 255, 94 / 255)
SLATE = (71 / 255, 85 / 255, 105 / 255)
LIGHT_BG = (244 / 255, 247 / 255, 251 / 255)

C_NAVY = RGBColor(15, 29, 56)
C_TEAL = RGBColor(14, 138, 152)
C_DARK = RGBColor(30, 41, 59)
C_MUTED = RGBColor(90, 104, 122)
C_BG = RGBColor(246, 248, 252)
C_CARD = RGBColor(255, 255, 255)
C_BORDER = RGBColor(214, 222, 235)
C_GREEN = RGBColor(26, 127, 86)
C_AMBER = RGBColor(180, 100, 15)
C_WHITE = RGBColor(255, 255, 255)


def _norm_img(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path)).astype(np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, :3].mean(axis=2)
    p1, p99 = np.percentile(arr, [1.0, 99.0])
    if p99 > p1:
        arr = np.clip((arr - p1) / (p99 - p1), 0.0, 1.0)
    else:
        arr = arr / max(1.0, float(arr.max()))
    return arr


def make_figures() -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. Search Architecture: Naive Grid vs Center-Out + Overview ROI + Loose-Particle Screening
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.0), dpi=200)
    for ax in axes:
        ax.set_xlim(-620, 620)
        ax.set_ylim(-620, 620)
        ax.set_aspect("equal")
        ax.add_patch(patches.Rectangle((-600, -600), 1200, 1200, fill=True, facecolor="#eef2f7", edgecolor="#94a3b8", lw=1.2))
        ax.add_patch(patches.Circle((0, 0), 230, fill=True, facecolor="#cbd5e1", edgecolor="#475569", lw=1.2, alpha=0.8))
        ax.set_xlabel("stageX [µm]", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("stageY [µm]", fontsize=8)

    # Panel A: Naive top-left raster
    xs_g = np.linspace(-480, 480, 5)
    ys_g = np.linspace(480, -480, 5)
    pts_x, pts_y = [], []
    for j, yv in enumerate(ys_g):
        row_x = xs_g if j % 2 == 0 else xs_g[::-1]
        for xv in row_x:
            pts_x.append(xv)
            pts_y.append(yv)
    axes[0].plot(pts_x, pts_y, "-o", color=CORAL, ms=4, lw=1.1, alpha=0.85)
    axes[0].scatter([45], [-55], s=90, color="#dc2626", marker="*", zorder=5, label="Defect")
    axes[0].set_title("Naive Top-Left Grid\n(~12–25 wasted empty corner tiles)", fontsize=9.5, fontweight="bold", color="#991b1b")

    # Panel B: 120x ROI + Center-Out Spiral
    axes[1].add_patch(patches.Rectangle((-529, -396), 1058, 792, fill=False, edgecolor=TEAL, lw=1.6, ls="--"))
    axes[1].add_patch(patches.Rectangle((-254, -190), 508, 381, fill=True, facecolor="#99f6e4", edgecolor=TEAL, lw=1.6, alpha=0.45))
    axes[1].scatter([0, 28], [0, -49], c=[NAVY, GREEN], s=[45, 95], zorder=5)
    axes[1].annotate("120x ROI -> 250x Lock\n(2 tiles scanned)", xy=(28, -49), xytext=(-320, -490),
                     arrowprops=dict(arrowstyle="->", color="#0f766e", lw=1.3), fontsize=8, fontweight="bold", color="#0f766e")
    axes[1].set_title("Center-Out ROI Discovery (Metalens)\n(120x overview -> 250x -> 630x -> 900x)", fontsize=9.5, fontweight="bold", color="#0f766e")

    # Panel C: 100x Wide Particle Screening (Y = +/- 180 um)
    axes[2].add_patch(patches.Rectangle((-635, -180 - 476), 1270, 952, fill=False, edgecolor="#2563eb", lw=1.3, ls="-."))
    axes[2].add_patch(patches.Rectangle((-635, 180 - 476), 1270, 952, fill=False, edgecolor="#7c3aed", lw=1.3, ls=":"))
    axes[2].scatter([0, 0, 43], [-180, 180, 543], c=["#2563eb", "#7c3aed", CORAL], s=[45, 45, 110], zorder=5)
    axes[2].annotate("Sandbox mems (seed=7)\n43.18, +543.24 µm @ 4200x", xy=(43, 543), xytext=(-470, 390),
                     arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.3), fontsize=7.5, fontweight="bold", color="#991b1b")
    axes[2].set_title("100x Wide Screening (±180 µm)\n(100% stage coverage in 2 frames)", fontsize=9.5, fontweight="bold", color="#1e3a8a")

    plt.tight_layout()
    p_arch = FIG_DIR / "fig_search_architecture.png"
    fig.savefig(p_arch, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths["arch"] = p_arch

    # 2. Metalens Solve Progression (2 rows x 3 cols)
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 4.75), dpi=200)
    top_items = [
        (PROBES_DIR / "pe2_step_26_0x.png", "120x Overview (512x384, 1.0 us)\nCenter on metalens disk"),
        (PROBES_DIR / "pe2_step_27_0x.png", "250x Coarse (1024x768, 1.5 us)\nDark void: u=495.8, v=248.3 (21% drop)"),
        (PROBES_DIR / "pe2_step_28_0x.png", "630x -> 900x Verify (Solved 16.4 s)\nCentered at (+28.54, -49.23) um"),
    ]
    bot_items = [
        (PROBES_DIR / "pu_step_1_0x.png", "120x Overview (512x384, 1.0 us)\nIsolate metalens interior"),
        (PROBES_DIR / "pu_step_2_0x.png", "250x Coarse (1024x768, 1.5 us)\nBright film: ~61k vs 21k DN pillars"),
        (PROBES_DIR / "pu_zoom_900.png", "900x Sub-pixel Measure (Solved 17.55 s)\nSide=47.00 um (trace) / 50.08 um (live)"),
    ]
    for col, (p, title) in enumerate(top_items):
        axes[0, col].imshow(_norm_img(p), cmap="gray")
        axes[0, col].set_title(title, fontsize=8.2, fontweight="bold", color="#0f1d38", pad=3)
        axes[0, col].axis("off")
    for col, (p, title) in enumerate(bot_items):
        axes[1, col].imshow(_norm_img(p), cmap="gray")
        axes[1, col].set_title(title, fontsize=8.2, fontweight="bold", color="#0f766e", pad=3)
        axes[1, col].axis("off")
    axes[0, 0].text(20, 62, "try-hunt-patch-etched", color="#fde047", fontsize=8.0, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f1d38", alpha=0.88))
    axes[1, 0].text(20, 62, "try-hunt-patch-unetched", color="#5eead4", fontsize=8.0, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", facecolor="#0f1d38", alpha=0.88))
    plt.subplots_adjust(hspace=0.24, wspace=0.06, left=0.01, right=0.99, top=0.90, bottom=0.02)
    p_prog = FIG_DIR / "fig_metalens_progression.png"
    fig.savefig(p_prog, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths["prog"] = p_prog

    # 3. Diagnostics: fastMove=True 8x8 blocks vs Stale Frame Flush vs Dwell Noise
    fig, axes = plt.subplots(1, 4, figsize=(12.2, 3.3), dpi=200)
    diag_items = [
        (PROBES_DIR / "trace_840.png", "Bug 1: fastMove=True\nLocked in 128x96 (8x8 blocks)\nFix: fastMove=False"),
        (PROBES_DIR / "flush_im1.png", "Bug 2: No Wait Flush\n1-frame stale 250x buffer\nafter mag=800x set()"),
        (PROBES_DIR / "flush_im2.png", "Fix: Wait >= 2*frameTime\nSynchronized 800x frame\n(RetryingSession.acquire)"),
        (PROBES_DIR / "pu_zoom_630.png", "Fix: 1024x768 @ 1.5 us\nClean 630x edge gradient\n(46.850 um sub-pixel)"),
    ]
    for ax, (p, t) in zip(axes, diag_items):
        ax.imshow(_norm_img(p), cmap="gray")
        ax.set_title(t, fontsize=8.2, fontweight="bold", color="#1e293b")
        ax.axis("off")
    plt.tight_layout(pad=0.6)
    p_diag = FIG_DIR / "fig_diagnostics.png"
    fig.savefig(p_diag, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths["diag"] = p_diag

    # 4. Sandbox Verification Images: mems + metalens (seed=7)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.65), dpi=200)
    sb_items = [
        (
            FIG_DIR / "sandbox_mems_final.png",
            "Sandbox: mems (seed=7) — 4200x ETD\n"
            "stage=(+43.18, +543.24) um | tiles=8 | sim_t=20.35 s | snr=9.33",
        ),
        (
            FIG_DIR / "sandbox_metalens_final.png",
            "Sandbox: metalens (seed=7) — 900x ETD\n"
            "stage=(-27.51, +22.31) um | tiles=2 | sim_t=22.20 s | snr=2.21 (clean sample)",
        ),
    ]
    for ax, (p, t) in zip(axes, sb_items):
        ax.imshow(_norm_img(p), cmap="gray")
        ax.set_title(t, fontsize=8.8, fontweight="bold", color="#0f1d38")
        ax.axis("off")
    plt.tight_layout(pad=0.8)
    p_sb = FIG_DIR / "fig_sandbox_results.png"
    fig.savefig(p_sb, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths["sandbox"] = p_sb

    # 5. Practice Scoreboard Bar Chart (Solved sim_t vs Remaining 7/9 baseline)
    fig, ax = plt.subplots(figsize=(6.4, 4.1), dpi=200)
    labels = [
        "patch-etched\n(SOLVED)",
        "patch-unetched\n(SOLVED)",
        "particle-find\n(pending)",
        "particle-size\n(pending)",
        "pad-crack\n(pending)",
        "cone-angle\n(pending)",
        "track-crack\n(pending)",
        "track-short\n(pending)",
        "gap-particle\n(pending)",
    ]
    tiles = [2, 2, 8, 8, 7, 3, 4, 4, 0]
    colors = [GREEN, GREEN] + ["#94a3b8"] * 7
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, tiles, color=colors, height=0.62, edgecolor="#334155", lw=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Stage-2 Tiles Scanned (lower = faster exploration)", fontsize=8.5)
    ax.set_title("9 Practice Tasks: 2/9 Solved vs. Prior Baseline Tiles", fontsize=9.5, fontweight="bold", color="#0f1d38")
    ax.set_xlim(0, 12.5)
    notes = [
        "2 tiles | 16.4s sim | 16.0s wall",
        "2 tiles | 17.55s sim | 50.08 um",
        "8 tiles (prior run)",
        "8 tiles (prior run)",
        "7 tiles (prior run)",
        "3 tiles (prior run)",
        "4 tiles (prior run)",
        "4 tiles (prior run)",
        "not yet re-run",
    ]
    for bar, note in zip(bars, notes):
        w = bar.get_width()
        ax.text(w + 0.2, bar.get_y() + bar.get_height() / 2, note, va="center", fontsize=7.2, color="#1e293b")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    p_score = FIG_DIR / "fig_practice_scoreboard.png"
    fig.savefig(p_score, dpi=200, bbox_inches="tight")
    plt.close(fig)
    paths["score"] = p_score
    return paths


def _add_header(slide, title: str, subtitle: str, page_num: int) -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_BG
    bg.line.fill.background()

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.02))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_NAVY
    bar.line.fill.background()

    accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.02), Inches(13.333), Inches(0.06))
    accent.fill.solid()
    accent.fill.fore_color.rgb = C_TEAL
    accent.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.14), Inches(11.6), Inches(0.8))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(22)
    p0.font.bold = True
    p0.font.color.rgb = C_WHITE

    p1 = tf.add_paragraph()
    p1.text = subtitle
    p1.font.size = Pt(12)
    p1.font.color.rgb = RGBColor(198, 225, 232)

    ft = slide.shapes.add_textbox(Inches(0.55), Inches(7.15), Inches(12.2), Inches(0.28))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"ML for Microscopy Hackathon 3 · SEM Defect Hunt (feat/center-out-pipeline) · Slide {page_num}/7"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = C_MUTED


def _add_card(slide, left: float, top: float, width: float, height: float, title: str, bullets: list[str], title_color: RGBColor = C_NAVY, font_pt: int = 12) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = C_CARD
    card.line.color.rgb = C_BORDER
    card.line.width = Pt(1.0)

    tb = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.12), Inches(width - 0.36), Inches(height - 0.22))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(font_pt + 2)
    p0.font.bold = True
    p0.font.color.rgb = title_color
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(font_pt)
        p.font.color.rgb = C_DARK
        p.space_after = Pt(4)


def _add_table(slide, left: float, top: float, width: float, height: float, rows: list[list[str]], col_widths: list[float], font_pt: int = 10.5) -> None:
    tbl_shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    for idx, cw in enumerate(col_widths):
        tbl.columns[idx].width = Inches(cw)
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = tbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = C_NAVY
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = C_CARD
            else:
                cell.fill.fore_color.rgb = RGBColor(238, 243, 249)
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(font_pt)
            p.font.bold = r_idx == 0
            p.font.color.rgb = C_WHITE if r_idx == 0 else C_DARK


def build_deck() -> Path:
    figs = make_figures()
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- Slide 1: Executive Overview ---
    s1 = prs.slides.add_slide(blank)
    _add_header(
        s1,
        "Center-Out & ROI-Guided Search Strategy for SEM Defect Hunt",
        "Architecture, Instrument Settings, Simulator Sync Fixes, Practice Solves & Sandbox Results",
        1,
    )
    kpis = [
        ("2 / 9", "Practice Solved", "patch-etched & patch-unetched", C_GREEN),
        ("16.4 – 17.55 s", "Solved Sim Time", "2 Stage-2 tiles each (~16 s wall)", C_TEAL),
        ("20.35 s", "Sandbox mems Lock", "stage (+43.18, +543.24) um @ 4200x", C_NAVY),
        ("< 0.35%", "Metrology Precision", "46.85 - 47.00 um (250x to 900x)", C_AMBER),
    ]
    for i, (big, lbl, sub, col) in enumerate(kpis):
        x = 0.55 + i * 3.12
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(1.30), Inches(2.92), Inches(1.45))
        card.adjustments[0] = 0.05
        card.fill.solid()
        card.fill.fore_color.rgb = C_CARD
        card.line.color.rgb = col
        card.line.width = Pt(1.8)
        tb = s1.shapes.add_textbox(Inches(x + 0.16), Inches(1.42), Inches(2.6), Inches(1.2))
        tf = tb.text_frame
        tf.word_wrap = True
        p0 = tf.paragraphs[0]
        p0.text = big
        p0.font.size = Pt(24)
        p0.font.bold = True
        p0.font.color.rgb = col
        p1 = tf.add_paragraph()
        p1.text = lbl
        p1.font.size = Pt(13)
        p1.font.bold = True
        p1.font.color.rgb = C_DARK
        p2 = tf.add_paragraph()
        p2.text = sub
        p2.font.size = Pt(10)
        p2.font.color.rgb = C_MUTED

    _add_card(
        s1,
        0.55,
        2.95,
        6.0,
        3.95,
        "Core Pipeline (CenterOutAgent / Option B Modular Layout)",
        [
            "Stage 0 Geometry Reset: anchor focus=stage.wd, zero srot/rot/tilt/bs/stig, set fastMove=False.",
            "Raster Buffer Sync: RetryingSession waits min(60, 2*frameTime + 0.35) after set() before image().",
            "Stage 2 Search Routing: 120x ROI overview (metalens/pads/ASIC/MEMS) OR 100x 2-frame wide loose-particle screen, with outward center-out spiral fallback.",
            "Stage 3/4 Verify & Measure: Top-K candidate ranker -> 630x/mid-mag center -> high-mag (900x-15kx) verification -> sub-pixel 1D metrology & guarded submit.",
        ],
        font_pt=12,
    )
    _add_card(
        s1,
        6.78,
        2.95,
        6.0,
        3.95,
        "Why Sandbox-First + Guarded Practice Matters",
        [
            "Team safety rule: each operator gets only 1 attempt per scored task (hunt-*).",
            "scripts/run_center_out_pipeline.py defaults to --mode sandbox (client.session(...)).",
            "SafeSubmitSession permits submit() ONLY when challenge_id starts with try- AND --allow-submit is explicitly passed.",
            "Clean Option B branch (feat/center-out-pipeline): 20 strictly new files (0 shared baseline files modified), 31/31 unit tests passing.",
        ],
        title_color=C_TEAL,
        font_pt=12,
    )

    # --- Slide 2: Search Strategy & Exploration Geometry ---
    s2 = prs.slides.add_slide(blank)
    _add_header(
        s2,
        "Search Strategy: Moving from Blind Grids to Center-Out & ROI Discovery",
        "Eliminating blank-corner sweeps via 120x chip overviews, 100x stage-wide screening, and rotation-compensated steps",
        2,
    )
    s2.shapes.add_picture(str(figs["arch"]), Inches(0.55), Inches(1.22), width=Inches(12.23))
    _add_card(
        s2,
        0.55,
        5.32,
        4.0,
        1.70,
        "1. Overview ROI (discover_roi_waypoints)",
        [
            "Captures 120x frame (1058 x 794 um FOV) at stage (0, 0).",
            "Local-std mask isolates active metalens disk, MEMS comb banks, ASIC stepped window, or test area in 1 frame.",
        ],
        font_pt=10.5,
    )
    _add_card(
        s2,
        4.68,
        5.32,
        4.0,
        1.70,
        "2. Loose-Particle Screening (100x)",
        [
            "Acquires 2 frames at stageY = +180 and -180 um (1024x768, 1.5 us).",
            "5x5 median suppresses crosshairs/streaks; structural mask ignores large circuit pads to catch peripheral particles.",
        ],
        title_color=C_TEAL,
        font_pt=10.5,
    )
    _add_card(
        s2,
        8.81,
        5.32,
        3.97,
        1.70,
        "3. Spiral + Rotation Compensation",
        [
            "CenterOutExplorer (overlap=0.25) sweeps outward from (0, 0) within +/-520 um.",
            "pixel_to_stage_delta_rotated applies R(-(srot + rot)) when controls cannot be zeroed.",
        ],
        font_pt=10.5,
    )

    # --- Slide 3: Exact Microscope Settings & Profiles ---
    s3 = prs.slides.add_slide(blank)
    _add_header(
        s3,
        "Instrument Settings & Task-Adaptive Search Profiles",
        "Exact magnification, resolution, dwell time, and calibrator parameters wired in CenterOutAgent & run_center_out_pipeline.py",
        3,
    )
    rows = [
        ["Pipeline Stage / Task Profile", "Mag [x]", "Resolution", "Dwell [us]", "Detector / Key Controls"],
        ["Stage 0 Geometry Reset", "Initial", "Any", "Initial", "focus=stage.wd, fastMove=False, srot=rot=tilt=bs=stig=0"],
        ["Overview ROI Discovery", "120x", "512x384", "1.0", "stage=(0, 0), HFW=1058 um, active chip component mask"],
        ["Loose-Particle Wide Screen", "100x", "1024x768", "1.5", "stageY=+/-180 um, ETD/BSE, 5x5 median streak filter"],
        ["Metalens Profile (Coarse -> Verify)", "250 -> 630 -> 900", "1024x768", "1.5", "ETD, hv=6000-7500 V, post-move re-center if jump > 4 um"],
        ["Large Loose Particle Profile", "450 -> 2000 -> 2400", "512x384", "1.0 -> 1.5", "ETD/BSE, size-weighted Top-K=3 ranking"],
        ["Crack / M3-M4 / Wire Profile", "750 -> 2000 -> 6000", "512x384", "1.0 -> 1.5", "ETD (pad-interior crack uses BSE/ETD + line bank)"],
        ["Nanocube (<100 nm) Profile", "1200 -> 2000 -> 12000", "512x384", "1.0 -> 1.5", "BSE Z-contrast + CenterROICalibrator focus/stig refinement"],
        ["CenterROICalibrator Sweep", "Target mag", "256x192 -> 512x384", "1.0 -> 1.5", "focus_span=0.12 mm (5 pts), stig_span=0.08 (3 pts), center ROI"],
    ]
    _add_table(s3, 0.55, 1.25, 12.23, 4.15, rows, [2.75, 1.65, 1.35, 1.15, 5.33], font_pt=10.5)
    _add_card(
        s3,
        0.55,
        5.55,
        12.23,
        1.42,
        "Why Resolution & Dwell Matter at Low vs. High Magnification",
        [
            "At Stage 4 (mag <= 3000x, e.g. metalens 630x & 900x), overriding 512x384 @ 0.5 us to 1024x768 @ 1.5 us costs ~0.7 s extra simulation time (out of a 1,200 s budget) while cutting Poisson shot-noise std from 15.7k to 8.7k DN.",
            "On live sessions where Stage 0 anchors focus=stage.wd and stig=0, skipping blind 25-frame Stage 1 pre-alignment saves ~20-24 s sim time per run.",
        ],
        title_color=C_TEAL,
        font_pt=11,
    )

    # --- Slide 4: Multi-Scale Capture Progression (Both Metalens Solves) ---
    s4 = prs.slides.add_slide(blank)
    _add_header(
        s4,
        "Multi-Scale Search Progression on Live Practice Tasks (2/9 Solved)",
        "Actual simulator captures showing 120x -> 250x -> 630x/900x localization on etched void & bright unetched film",
        4,
    )
    s4.shapes.add_picture(str(figs["prog"]), Inches(0.55), Inches(1.16), height=Inches(4.65))
    _add_card(
        s4,
        0.55,
        5.92,
        5.95,
        1.12,
        "try-hunt-patch-etched: Missing Pillars (locate)",
        [
            "Solved 2x back-to-back on fresh seeds: sim_t=16.4 s, wall=16.03 s, stage=(+28.54, -49.23) um, mag=900x, tiles_scanned=2.",
        ],
        title_color=C_GREEN,
        font_pt=10.5,
    )
    _add_card(
        s4,
        6.83,
        5.92,
        5.95,
        1.12,
        "try-hunt-patch-unetched: Unetched Film (measure)",
        [
            "Solved on Attempt 1: sim_t=17.55 s, wall=16.21 s, measured_value=50.08 um, stage=(+14.25, -18.84) um, mag=900x, tiles_scanned=2.",
        ],
        title_color=C_TEAL,
        font_pt=10.5,
    )

    # --- Slide 5: Root-Cause Simulator & CV Fixes ---
    s5 = prs.slides.add_slide(blank)
    _add_header(
        s5,
        "Key Simulator Sync & Computer-Vision Bugs Uncovered in Probes",
        "Hardware/twin artifacts diagnosed directly from saved sandbox captures",
        5,
    )
    s5.shapes.add_picture(str(figs["diag"]), Inches(0.55), Inches(1.25), width=Inches(12.23))
    _add_card(
        s5,
        0.55,
        4.60,
        6.0,
        2.40,
        "Simulator Sync & Scan Quality Fixes (session_utils.py)",
        [
            "fastMove=True kept 512x384 captures downsampled at 128x96 (8x8 pixel blocks). Fix: enforce fastMove=False in Stage 0.",
            "Immediate acquire() after set(stageX/stageY/mag) returned the 1-frame stale raster buffer (flush_im1.png remained at 250x after setting 800x). Fix: wait min(60, 2*frameTime + 0.35) + image().",
            "Server deletes solved sessions immediately upon submit(), causing post-submit readouts()/state() to return HTTP 404. Fix: cache last_readouts & last_controls on RetryingSession.",
        ],
        font_pt=11,
    )
    _add_card(
        s5,
        6.78,
        4.60,
        6.0,
        2.40,
        "Detector & Metrology Fixes (detection_void.py, metrology.py)",
        [
            "Etched bare-Si void (patch-etched): lvar broke up on low-dwell noise (fill=0.52 < 0.55). _detect_dark_void_patch segments dark interior (>=10% drop) inside the filled metalens mask.",
            "Unetched flat film (patch-unetched): ~3x brighter (61k vs 21k DN) with identical lvar (2.01M). _detect_bright_unetched_patch + 1D sub-pixel half-max edges gave 46.85-47.00 um across 250x-900x (<0.35% spread).",
        ],
        title_color=C_TEAL,
        font_pt=11,
    )

    # --- Slide 6: Sandbox Results Explained ---
    s6 = prs.slides.add_slide(blank)
    _add_header(
        s6,
        "Live Sandbox Results Explained (--mode sandbox, seed=7)",
        "Validating search behavior, wall/sim speed, and safety dry-run guards without touching scored or practice attempts",
        6,
    )
    s6.shapes.add_picture(str(figs["sandbox"]), Inches(0.68), Inches(1.16), height=Inches(3.70))
    sb_rows = [
        ["Specimen (seed=7)", "Wall / Sim Time", "Tiles", "Final Stage [um]", "Mag / Det", "Candidate SNR", "Sandbox Interpretation"],
        ["mems", "28.67 s / 20.35 s", "8", "(+43.18, +543.24)", "4200x / ETD", "9.33 (252 px)", "100x wide screen spotted outer particle at +543 um & centered at 4200x"],
        ["metalens", "20.52 s / 22.20 s", "2", "(-27.51, +22.31)", "900x / ETD", "2.21 (clean)", "Centered on lens interior (no practice defect in seed=7); shows high-kV charging stripes"],
    ]
    _add_table(s6, 0.55, 4.96, 12.23, 1.12, sb_rows, [1.55, 1.55, 0.6, 1.65, 1.25, 1.35, 4.28], font_pt=9.8)
    _add_card(
        s6,
        0.55,
        6.16,
        12.23,
        0.88,
        "Sandbox Submission Guard (SafeSubmitSession)",
        [
            "In --mode sandbox (s.challenge is None), server submit() rejects calls with 409: not a challenge session; wrapping sandbox sessions with allow_submit=False dry-runs cleanly while blocking scored hunt-* attempts.",
        ],
        title_color=C_AMBER,
        font_pt=10,
    )

    # --- Slide 7: Practice Scoreboard & Remaining Roadmap ---
    s7 = prs.slides.add_slide(blank)
    _add_header(
        s7,
        "Practice Scoreboard (2/9 Solved) & Roadmap for Remaining Tasks",
        "Current server status (c.scores()) and targeted upgrades for the remaining 7 practice challenges",
        7,
    )
    s7.shapes.add_picture(str(figs["score"]), Inches(0.55), Inches(1.25), width=Inches(6.55))
    _add_card(
        s7,
        7.30,
        1.25,
        5.48,
        2.65,
        "Current Live Tally (2/9 Solved)",
        [
            "try-hunt-patch-etched: SOLVED (1 attempt, 16.4 s sim, 2 tiles).",
            "try-hunt-patch-unetched: SOLVED (1 attempt, 17.55 s sim, 2 tiles, 50.08 um).",
            "7/9 remaining (particle-find, particle-size, pad-crack, cone-angle, track-crack, track-short, gap-particle) await one-by-one live tuning.",
        ],
        title_color=C_GREEN,
        font_pt=11.5,
    )
    _add_card(
        s7,
        7.30,
        4.05,
        5.48,
        2.95,
        "Next Search Strategy Upgrades (7/9 Roadmap)",
        [
            "Multi-tile early stopping: exit Stage 2 loop immediately when snr >= threshold to avoid scanning all 28 ROI tiles on mems, soimems, and asic.",
            "Verify try-hunt-cone-angle (500x -> 2500x -> 15kx tilted pillar taper with hv=1500 V charging guard).",
            "Live-verify 100x screening + MAD diameter metrology on particle tasks and 6000x crack localization on pad-crack / track-crack / track-short.",
        ],
        title_color=C_NAVY,
        font_pt=11.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pptx_path = OUT_DIR / "SEM_Search_Strategy_Slides.pptx"
    prs.save(pptx_path)
    print(f"Saved slide deck: {pptx_path} ({len(prs.slides)} slides)", flush=True)
    return pptx_path


if __name__ == "__main__":
    build_deck()
