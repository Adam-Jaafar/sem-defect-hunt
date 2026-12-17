"""Generate reproducible PDF report of SEM search strategy optimizations, images, and statistics.

Reads:
- `outputs/sandbox_optimization_results.json`
- `outputs/live_practice_report.json`
- `outputs/benchmark_rl_vs_fsm.json`
- `docs/search_strategy/sandbox_captures/*.png`
- `docs/search_strategy/figures/fig_metalens_progression.png` & `fig_diagnostics.png`

Writes:
- `docs/search_strategy/SEM_Search_Optimization_Report.pdf`
- Supporting analytical charts in `docs/search_strategy/figures/`
"""

from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from PIL import Image
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "docs" / "search_strategy"
FIG_DIR = OUT_DIR / "figures"
PDF_PATH = OUT_DIR / "SEM_Search_Optimization_Report.pdf"

LETTER = (8.5, 11.0)
NAVY = "#0f1d38"
TEAL = "#0e8a98"
CORAL = "#d64f3b"
GREEN = "#1a7f56"
SLATE = "#475569"
LIGHT_HDR = "#dce6f2"
ALT_ROW = "#f4f7fb"


def _load_norm_image(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path), dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, :3].mean(axis=2)
    p1, p99 = np.percentile(arr, [1.0, 99.0])
    if p99 > p1:
        return np.clip((arr - p1) / (p99 - p1), 0.0, 1.0)
    return arr / max(1.0, float(arr.max()))


def _summary(xs: list[float]) -> dict[str, float]:
    arr = np.asarray(xs, dtype=float)
    n = len(arr)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    med = float(np.median(arr))
    q25, q75 = np.percentile(arr, [25.0, 75.0])
    tcrit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
    half_ci = tcrit * sd / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": float(n),
        "mean": mean,
        "sd": sd,
        "ci_lo": mean - half_ci,
        "ci_hi": mean + half_ci,
        "median": med,
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _header_footer(fig: plt.Figure, title: str, subtitle: str, page_num: int, total_pages: int = 8) -> None:
    fig.patch.set_facecolor("white")
    fig.text(0.05, 0.962, title, fontsize=13.2, fontweight="bold", color=NAVY, va="top")
    fig.text(0.05, 0.935, subtitle, fontsize=8.8, color=SLATE, va="top")
    line = plt.Line2D([0.05, 0.95], [0.922, 0.922], transform=fig.transFigure, color=TEAL, linewidth=1.6)
    fig.add_artist(line)
    fig.text(
        0.05,
        0.022,
        f"Adam-Jaafar/sem-defect-hunt (feat/center-out-pipeline)  |  ML for Microscopy Hackathon 3  |  Page {page_num}/{total_pages}",
        fontsize=7.8,
        color=SLATE,
    )


def _draw_wrapped_blocks(
    fig: plt.Figure,
    blocks: list[tuple[str, list[str]]],
    y_start: float = 0.895,
    line_step: float = 0.0175,
    wrap_w: int = 98,
) -> None:
    y = y_start
    for heading, paras in blocks:
        if heading:
            for hline in textwrap.wrap(heading, width=82) or [""]:
                fig.text(0.05, y, hline, fontsize=9.8, fontweight="bold", color=NAVY, va="top")
                y -= 0.019
            y -= 0.002
        for p in paras:
            wrapped = textwrap.wrap(p, width=wrap_w) or [""]
            for line in wrapped:
                fig.text(0.06, y, line, fontsize=8.8, color="#1e293b", va="top")
                y -= line_step
            y -= 0.005
        y -= 0.006


def _style_table(tbl: Any, header_bg: str = LIGHT_HDR, alt_bg: str = ALT_ROW) -> None:
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e1")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor(header_bg)
            cell.set_text_props(weight="bold", color=NAVY)
        else:
            cell.set_facecolor("white" if r % 2 == 1 else alt_bg)
            cell.set_text_props(color="#0f172a")


def _make_charts(paired: list[dict[str, Any]], extended: list[dict[str, Any]], bench: dict[str, Any]) -> dict[str, Path]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    charts: dict[str, Path] = {}

    # 1. Paired Speedup & Sim Comparison + Settle Calibration Chart
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), dpi=220)
    specs = [r["specimen"] for r in paired]
    x = np.arange(len(specs))
    w = 0.36

    wb = [r["baseline_wall_s"] for r in paired]
    wv = [r["wall_s"] for r in paired]
    axes[0, 0].bar(x - w / 2, wb, width=w, label="Baseline v1", color=CORAL, alpha=0.88)
    axes[0, 0].bar(x + w / 2, wv, width=w, label="Optimized v2", color=TEAL, alpha=0.92)
    for i, (b, v, r) in enumerate(zip(wb, wv, paired)):
        axes[0, 0].text(x[i] + w / 2, v + 1.2, f"{v:.1f}s\n({r['wall_speedup_x']:.2f}x)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=NAVY)
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(specs, fontsize=8.5)
    axes[0, 0].set_ylabel("Wall Time [s]", fontsize=8.5)
    axes[0, 0].set_ylim(0, max(wb) * 1.18)
    axes[0, 0].set_title("Paired Wall-Clock Time (seed=7, lower = faster)", fontsize=9.5, fontweight="bold", color=NAVY)
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35)

    tb = [r["baseline_tiles"] for r in paired]
    tv = [r["tiles_scanned"] for r in paired]
    axes[0, 1].bar(x - w / 2, tb, width=w, label="Baseline v1", color=CORAL, alpha=0.88)
    axes[0, 1].bar(x + w / 2, tv, width=w, label="Optimized v2", color=GREEN, alpha=0.92)
    for i, (b, v) in enumerate(zip(tb, tv)):
        axes[0, 1].text(x[i] + w / 2, v + 0.6, f"{v}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=GREEN)
        axes[0, 1].text(x[i] - w / 2, b + 0.6, f"{b}", ha="center", va="bottom", fontsize=7.5, color="#7f1d1d")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(specs, fontsize=8.5)
    axes[0, 1].set_ylabel("Stage-2 Tiles Scanned", fontsize=8.5)
    axes[0, 1].set_ylim(0, max(tb) * 1.18)
    axes[0, 1].set_title("Stage-2 Tiles Scanned (91 -> 32, -64.8%)", fontsize=9.5, fontweight="bold", color=NAVY)
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: All 15 v2 runs wall & sim times
    all_runs = paired + extended
    labels_15 = [f"{r['specimen']} s{r['seed']}" for r in all_runs]
    y15 = np.arange(len(all_runs))
    w15 = [r["wall_s"] for r in all_runs]
    s15 = [r["sim_t_s"] for r in all_runs]
    axes[1, 0].barh(y15 - 0.18, w15, height=0.34, label="Wall [s]", color=NAVY, alpha=0.88)
    axes[1, 0].barh(y15 + 0.18, s15, height=0.34, label="Sim [s]", color=TEAL, alpha=0.85)
    axes[1, 0].axvline(float(np.mean(w15)), color=CORAL, ls="--", lw=1.2, label=f"Mean wall={np.mean(w15):.1f}s")
    axes[1, 0].set_yticks(y15)
    axes[1, 0].set_yticklabels(labels_15, fontsize=7.5)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Seconds (scored limit = 600 s)", fontsize=8.5)
    axes[1, 0].set_title("All 15 Optimized v2 Sandbox Runs (< 3.6% of 600 s limit)", fontsize=9.5, fontweight="bold", color=NAVY)
    axes[1, 0].legend(fontsize=7.2, loc="lower right")
    axes[1, 0].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel D: Raster Settle Calibration (measured cpu seed=7) + Time Decay Impact
    settle_x = ["1.15x + 0.15s", "1.50x + 0.25s\n(Selected)", "2.00x + 0.35s"]
    jump_vals = [17.00, 4.22, 4.10]  # row_jump_max/med in millions (measured task-1652)
    corr_vals = [0.8411, 0.8877, 0.8715]
    ax_d = axes[1, 1]
    bars = ax_d.bar(settle_x, jump_vals, color=[CORAL, GREEN, SLATE], width=0.48, alpha=0.88)
    for b, val, cr in zip(bars, jump_vals, corr_vals):
        ax_d.text(b.get_x() + b.get_width() / 2, val + 0.45, f"{val:.2f}M\n(r={cr:.4f})", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax_d.set_ylabel("Row-Jump Artifact (max/med x 10^6)", fontsize=8.0)
    ax_d.set_ylim(0, 21.0)
    ax_d.set_title("Empirical Frame-Settle Flush Calibration (cpu seed=7)", fontsize=9.5, fontweight="bold", color=NAVY)
    ax_d.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=1.2)
    p_quant = FIG_DIR / "fig_report_quantitative.png"
    fig.savefig(p_quant, dpi=220, bbox_inches="tight")
    plt.close(fig)
    charts["quant"] = p_quant

    # 2. Offline FSM+CV vs RL Learning Curve
    fig2, axes2 = plt.subplots(1, 2, figsize=(10.2, 3.6), dpi=220)
    fsm_recs = bench["fsm_cv"]["records"]
    kinds = ["isolated_particle", "cpu_grid", "periodic_grating"]
    kind_lbls = ["Particle\n(5 eps)", "CPU Grid\n(5 eps)", "Grating\n(5 eps)"]
    kind_means = [float(np.mean([r["sim_time_s"] for r in fsm_recs if r["kind"] == k])) for k in kinds]
    kind_rates = [100.0 * float(np.mean([1.0 if r["correct"] else 0.0 for r in fsm_recs if r["kind"] == k])) for k in kinds]
    axes2[0].bar(kind_lbls, kind_means, color=[GREEN, TEAL, NAVY], width=0.48)
    for i, (km, kr) in enumerate(zip(kind_means, kind_rates)):
        axes2[0].text(i, km + 1.5, f"{km:.1f}s sim\n({kr:.0f}% pass)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    axes2[0].set_ylim(0, max(kind_means) * 1.28)
    axes2[0].set_ylabel("Mean Simulated Time [s]", fontsize=8.5)
    axes2[0].set_title("FSM + CV Zero-Shot Across 15 Synthetic Episodes (73.3% Pass)", fontsize=9.5, fontweight="bold", color=NAVY)
    axes2[0].grid(axis="y", linestyle="--", alpha=0.35)

    ep_sp = [r["frames"] for r in bench["rl_sparse"]["curve"]]
    sr_sp = [r["success"] for r in bench["rl_sparse"]["curve"]]
    ep_sh = [r["frames"] for r in bench["rl_shaped"]["curve"]]
    sr_sh = [r["success"] for r in bench["rl_shaped"]["curve"]]
    axes2[1].plot(ep_sp, sr_sp, lw=2.0, label="RL Sparse (0/150 solved)", color=CORAL)
    axes2[1].plot(ep_sh, sr_sh, lw=2.0, ls="--", label="RL Shaped Oracle (0/150 solved)", color="#7c3aed")
    axes2[1].axhline(73.3, color=GREEN, lw=2.0, label="FSM + CV Zero-Shot (73.3%)")
    axes2[1].set_xlabel("Training Frames Consumed", fontsize=8.5)
    axes2[1].set_ylabel("Success Rate [%]", fontsize=8.5)
    axes2[1].set_ylim(-5, 90)
    axes2[1].set_title("Why Deterministic Search + CV Beats RL (~2,850 Frames, 0%)", fontsize=9.5, fontweight="bold", color=NAVY)
    axes2[1].legend(fontsize=8.0, loc="center right")
    axes2[1].grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout(pad=1.0)
    p_rl = FIG_DIR / "fig_report_fsm_vs_rl.png"
    fig2.savefig(p_rl, dpi=220, bbox_inches="tight")
    plt.close(fig2)
    charts["fsm_rl"] = p_rl
    return charts


def _load_json_with_fallback(rel_outputs: str, rel_data: str) -> dict[str, Any]:
    p_out = REPO_ROOT / rel_outputs
    if p_out.exists():
        return json.loads(p_out.read_text(encoding="utf-8"))
    return json.loads((OUT_DIR / "data" / rel_data).read_text(encoding="utf-8"))


def build_pdf() -> Path:
    opt = _load_json_with_fallback("outputs/sandbox_optimization_results.json", "sandbox_optimization_results.json")
    prac = _load_json_with_fallback("outputs/live_practice_report.json", "live_practice_report.json")
    bench = _load_json_with_fallback("outputs/benchmark_rl_vs_fsm.json", "benchmark_rl_vs_fsm.json")

    paired: list[dict[str, Any]] = opt["paired_seed7"]
    extended: list[dict[str, Any]] = opt["extended_multi_seed"]
    all_v2 = paired + extended
    charts = _make_charts(paired, extended, bench)

    sw_b = _summary([r["baseline_wall_s"] for r in paired])
    sw_v = _summary([r["wall_s"] for r in paired])
    ss_b = _summary([r["baseline_sim_t_s"] for r in paired])
    ss_v = _summary([r["sim_t_s"] for r in paired])
    st_b = _summary([float(r["baseline_tiles"]) for r in paired])
    st_v = _summary([float(r["tiles_scanned"]) for r in paired])
    ssp_w = _summary([r["wall_speedup_x"] for r in paired])
    ssp_s = _summary([r["sim_speedup_x"] for r in paired])
    s15_w = _summary([r["wall_s"] for r in all_v2])
    s15_s = _summary([r["sim_t_s"] for r in all_v2])
    s15_t = _summary([float(r["tiles_scanned"]) for r in all_v2])

    wb_arr = np.array([r["baseline_wall_s"] for r in paired])
    wv_arr = np.array([r["wall_s"] for r in paired])
    sb_arr = np.array([r["baseline_sim_t_s"] for r in paired])
    sv_arr = np.array([r["sim_t_s"] for r in paired])
    _, p_raw_w = stats.ttest_rel(wb_arr, wv_arr)
    _, p_log_w = stats.ttest_rel(np.log(wb_arr), np.log(wv_arr))
    _, p_log_s = stats.ttest_rel(np.log(sb_arr), np.log(sv_arr))
    agg_w = float(wb_arr.sum() / wv_arr.sum())
    agg_s = float(sb_arr.sum() / sv_arr.sum())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with PdfPages(PDF_PATH) as pdf:
        # ---- Page 1: Title & Executive Summary ----
        f1 = plt.figure(figsize=LETTER)
        _header_footer(
            f1,
            "SEM Defect Hunt: Search Strategy Optimization, Imagery & Statistics",
            "Live Virtual SEM Sandbox & Practice Evaluation  |  Branch: feat/center-out-pipeline",
            1,
        )
        # KPI boxes
        kpis = [
            (f"{agg_w:.2f}x", "Aggregate Wall Speedup", f"{wb_arr.sum():.1f}s -> {wv_arr.sum():.1f}s (n=6)"),
            ("-64.8%", "Stage-2 Tiles Cut", f"{int(sum(r['baseline_tiles'] for r in paired))} -> {int(sum(r['tiles_scanned'] for r in paired))} tiles"),
            (f"{s15_w['mean']:.1f} s", "Mean Wall Time (n=15)", f"95% CI [{s15_w['ci_lo']:.1f}, {s15_w['ci_hi']:.1f}] s"),
            ("2 / 9", "Live Practice Solved", "patch-etched & patch-unetched"),
        ]
        for idx, (val, lbl, sub) in enumerate(kpis):
            x0 = 0.05 + idx * 0.232
            rect = plt.Rectangle((x0, 0.805), 0.212, 0.095, transform=f1.transFigure, facecolor="#f8fafc", edgecolor=TEAL, linewidth=1.3)
            f1.add_artist(rect)
            f1.text(x0 + 0.012, 0.885, val, fontsize=15.5, fontweight="bold", color=NAVY, va="top")
            f1.text(x0 + 0.012, 0.848, lbl, fontsize=8.3, fontweight="bold", color=TEAL, va="top")
            f1.text(x0 + 0.012, 0.824, sub, fontsize=7.2, color=SLATE, va="top")

        _draw_wrapped_blocks(
            f1,
            [
                (
                    "1. Executive Summary",
                    [
                        "We evaluated and optimized CenterOutAgent + CenterOutExplorer in unscored live sandbox sessions across 9 SEM specimens (15 total runs, zero open sessions left behind). Every scored competition challenge grants only 1 attempt per task, 150 actions, and a 600.0 s wall-clock budget (score = base * q * exp(-t / 900)).",
                        f"Across paired seed=7 comparisons (mems, metalens, soimems, asic, cpu, resist; n=6), total wall-clock search time fell from {wb_arr.sum():.2f} s to {wv_arr.sum():.2f} s ({agg_w:.2f}x aggregate speedup; mean per-specimen speedup {ssp_w['mean']:.2f}x, SD {ssp_w['sd']:.2f}, log-time paired t-test p={p_log_w:.4f}), while total Stage-2 tiles dropped 64.8% (91 -> 32) and simulated scan time dropped {agg_s:.2f}x ({sb_arr.sum():.2f} s -> {sv_arr.sum():.2f} s, log-time p={p_log_s:.4f}).",
                        f"Across all 15 optimized runs (9 specimens, multiple seeds), wall time averaged {s15_w['mean']:.2f} s (SD {s15_w['sd']:.2f} s, 95% CI [{s15_w['ci_lo']:.2f}, {s15_w['ci_hi']:.2f}] s, range {s15_w['min']:.2f}-{s15_w['max']:.2f} s) - consuming under 3.6% of the 600 s limit and preserving >= 97.6% of the exponential time multiplier.",
                    ],
                ),
                (
                    "2. Is the Search Strategy Now Optimal on the Virtual SEM?",
                    [
                        "Speed-wise, yes: the strategy is now near the physical network + raster floor (~11-21 s per full hunt). Each HTTP control/wait/image cycle carries ~1.5-2.2 s round-trip overhead, so a minimum 4-6 frame sequence (overview -> coarse -> center -> verify) cannot drop much further without sacrificing verification or charging safety.",
                        "Empirically, reducing RetryingSession settle_frames below 1.50x to 1.15x caused a 4.0x spike in horizontal raster-tear discontinuities on cpu (seed=7 row-jump ratio jumped from 4.22M at 1.50x to 17.00M at 1.15x), making 1.50 * frameTime + 0.25 s the verified sweet spot.",
                        "Remaining accuracy upside on the remaining 7/9 practice challenges comes from task-specific computer-vision defect detectors (small wires, gap particles, tilted sidewall taper), not faster stage sweeping.",
                    ],
                ),
                (
                    "3. Report Contents",
                    [
                        "Page 2: Search Architecture & Five Verified Speedup Fixes   |   Page 3: Complete Statistical Benchmark Tables",
                        "Page 4: Quantitative Speedup, Tile Reduction & Settle Calibration Plots   |   Pages 5-6: Live Sandbox SEM Captures",
                        "Page 7: Solved Practice Tasks (2/9) & Root-Cause Diagnostics   |   Page 8: FSM+CV vs. RL & Reproducibility",
                    ],
                ),
            ],
            y_start=0.778,
        )
        pdf.savefig(f1)
        plt.close(f1)

        # ---- Page 2: Methodology & 5 Optimization Fixes ----
        f2 = plt.figure(figsize=LETTER)
        _header_footer(
            f2,
            "2. Search Strategy Architecture & Five Root-Cause Optimizations",
            "How v2 eliminates blank-corner rastering, redundant acquires, and raster-tear artifacts",
            2,
        )
        arch_path = OUT_DIR / "figures" / "fig_search_architecture.png"
        if arch_path.exists():
            ax_img = f2.add_axes([0.05, 0.57, 0.90, 0.33])
            ax_img.imshow(Image.open(arch_path))
            ax_img.axis("off")

        _draw_wrapped_blocks(
            f2,
            [
                (
                    "Fix 1: Universal 120x Overview ROI + Blank-Substrate Tile Pruning (center_out_agent.py, center_out_search.py)",
                    [
                        "Baseline v1 only invoked 120x ROI discovery when briefs contained 8 exact keywords, forcing generic chips (cpu, optics, resist) into 28-tile blind spirals. v2 captures one 120x overview (512x384, 0.8 us) for all non-loose-particle tasks, projects every coarse tile onto the 120x activity/residual map, prunes <8% active background tiles, and sorts active tiles highest-anomaly-first.",
                    ],
                ),
                (
                    "Fix 2: Symmetric Even-Grid Bounds & Task-Calibrated Magnifications (center_out_search.py, choose_search_profile)",
                    [
                        "Fixed an off-by-one range formula for even grid counts (`-(nx//2)..(nx+1)//2+1` turned nx=4 into 5 columns) using centered `(i - 0.5*(n-1))*step` coordinates, and tuned coarse mag to 350x (generic), 480x at 1024x768 (resist grating ~4 px/pitch), and 500x (ASIC stepped window), cutting 15-16 tile grids down to 7-9.",
                    ],
                ),
                (
                    "Fix 3: Stage-0 Throwaway Acquire Skip, Direct Verify (<=4x), & Late Charging Guard (center_out_agent.py)",
                    [
                        "When initial `ro['charging']` is False, Stage 0 applies `focus=stage.wd, srot=rot=tilt=bs=stig=0, fastMove=False` and advances directly to the 120x/100x overview (saving 1 full 300x acquire). Stage 4 skips intermediate `eff_mid_mag` when `verify/coarse <= 4.0` (250x->900x), and runs `ensure_uncharged` if late high-kV charging emerges (eliminating Stage-4 stripes on metalens).",
                    ],
                ),
                (
                    "Fix 4 & 5: Confidence-Gated Early Stopping, Size-Weighted 100x Screening & 1.50x Flush (session_utils.py)",
                    [
                        "Loose-particle 100x two-frame screening weights peaks by sqrt(blob_px) at 0.8 us dwell and caps Stage-2 verification at <=4 waypoints with >=2-tile confirmation for large particles. General Stage 2 stops early when snr >= 6.2 & score >= 15.0 (>=2 tiles), while RetryingSession uses empirically tear-free `1.50 * frameTime + 0.25 s` settling and caches `controls` returned by `wait()`.",
                    ],
                ),
            ],
            y_start=0.562,
            line_step=0.0155,
            wrap_w=104,
        )
        pdf.savefig(f2)
        plt.close(f2)

        # ---- Page 3: Complete Statistical Benchmark Tables ----
        f3 = plt.figure(figsize=LETTER)
        _header_footer(
            f3,
            "3. Sandbox Benchmark Results & Statistical Analysis",
            "Paired seed=7 baseline vs. optimized (n=6), summary CI95 intervals, and multi-seed validation (n=15)",
            3,
        )
        f3.text(0.05, 0.895, "Table 3a. Paired seed=7 Comparison (Baseline v1 vs. Optimized v2, identical briefs & client)", fontsize=9.8, fontweight="bold", color=NAVY)
        rows_3a = [
            [
                r["specimen"],
                f"{r['baseline_wall_s']:.2f}",
                f"{r['wall_s']:.2f}",
                f"{r['wall_speedup_x']:.2f}x",
                f"{r['baseline_sim_t_s']:.2f}",
                f"{r['sim_t_s']:.2f}",
                f"{r['baseline_tiles']} -> {r['tiles_scanned']}",
                f"{r['snr']:.2f}",
                f"({r['x_um']:+.1f}, {r['y_um']:+.1f})",
            ]
            for r in paired
        ]
        ax_t1 = f3.add_axes([0.04, 0.68, 0.92, 0.20])
        ax_t1.axis("off")
        t1 = ax_t1.table(
            cellText=rows_3a,
            colLabels=["Specimen", "v1 Wall[s]", "v2 Wall[s]", "Speedup", "v1 Sim[s]", "v2 Sim[s]", "Tiles", "SNR", "Final (x, y) [um]"],
            loc="upper center",
            cellLoc="center",
            colWidths=[0.10, 0.09, 0.09, 0.08, 0.09, 0.09, 0.10, 0.08, 0.21],
        )
        t1.auto_set_font_size(False)
        t1.set_fontsize(7.5)
        t1.scale(1.0, 1.35)
        _style_table(t1)

        f3.text(0.05, 0.642, "Table 3b. Descriptive & Inferential Summary Statistics (95% t-Confidence Intervals)", fontsize=9.8, fontweight="bold", color=NAVY)
        rows_3b = [
            ["Baseline v1 Wall [s] (n=6)", f"{sw_b['mean']:.2f}", f"{sw_b['sd']:.2f}", f"[{sw_b['ci_lo']:.2f}, {sw_b['ci_hi']:.2f}]", f"{sw_b['median']:.2f}", f"{sw_b['iqr']:.2f}", f"{sw_b['min']:.2f}-{sw_b['max']:.2f}"],
            ["Optimized v2 Wall [s] (n=6)", f"{sw_v['mean']:.2f}", f"{sw_v['sd']:.2f}", f"[{sw_v['ci_lo']:.2f}, {sw_v['ci_hi']:.2f}]", f"{sw_v['median']:.2f}", f"{sw_v['iqr']:.2f}", f"{sw_v['min']:.2f}-{sw_v['max']:.2f}"],
            ["Baseline v1 Sim [s] (n=6)", f"{ss_b['mean']:.2f}", f"{ss_b['sd']:.2f}", f"[{ss_b['ci_lo']:.2f}, {ss_b['ci_hi']:.2f}]", f"{ss_b['median']:.2f}", f"{ss_b['iqr']:.2f}", f"{ss_b['min']:.2f}-{ss_b['max']:.2f}"],
            ["Optimized v2 Sim [s] (n=6)", f"{ss_v['mean']:.2f}", f"{ss_v['sd']:.2f}", f"[{ss_v['ci_lo']:.2f}, {ss_v['ci_hi']:.2f}]", f"{ss_v['median']:.2f}", f"{ss_v['iqr']:.2f}", f"{ss_v['min']:.2f}-{ss_v['max']:.2f}"],
            ["Tiles Scanned (v1 -> v2, n=6)", f"{st_b['mean']:.1f}->{st_v['mean']:.1f}", f"{st_b['sd']:.1f}->{st_v['sd']:.1f}", f"v2: [{st_v['ci_lo']:.2f}, {st_v['ci_hi']:.2f}]", f"{st_b['median']:.1f}->{st_v['median']:.1f}", f"{st_v['iqr']:.2f}", f"{int(st_v['min'])}-{int(st_v['max'])}"],
            ["Wall Speedup Ratio [x] (n=6)", f"{ssp_w['mean']:.2f}x", f"{ssp_w['sd']:.2f}", f"[{ssp_w['ci_lo']:.2f}x, {ssp_w['ci_hi']:.2f}x]", f"{ssp_w['median']:.2f}x", f"{ssp_w['iqr']:.2f}", f"{ssp_w['min']:.2f}-{ssp_w['max']:.2f}x"],
            ["Sim Speedup Ratio [x] (n=6)", f"{ssp_s['mean']:.2f}x", f"{ssp_s['sd']:.2f}", f"[{ssp_s['ci_lo']:.2f}x, {ssp_s['ci_hi']:.2f}x]", f"{ssp_s['median']:.2f}x", f"{ssp_s['iqr']:.2f}", f"{ssp_s['min']:.2f}-{ssp_s['max']:.2f}x"],
            ["All v2 Runs Wall [s] (n=15)", f"{s15_w['mean']:.2f}", f"{s15_w['sd']:.2f}", f"[{s15_w['ci_lo']:.2f}, {s15_w['ci_hi']:.2f}]", f"{s15_w['median']:.2f}", f"{s15_w['iqr']:.2f}", f"{s15_w['min']:.2f}-{s15_w['max']:.2f}"],
            ["All v2 Runs Sim [s] (n=15)", f"{s15_s['mean']:.2f}", f"{s15_s['sd']:.2f}", f"[{s15_s['ci_lo']:.2f}, {s15_s['ci_hi']:.2f}]", f"{s15_s['median']:.2f}", f"{s15_s['iqr']:.2f}", f"{s15_s['min']:.2f}-{s15_s['max']:.2f}"],
            ["All v2 Tiles (n=15)", f"{s15_t['mean']:.2f}", f"{s15_t['sd']:.2f}", f"[{s15_t['ci_lo']:.2f}, {s15_t['ci_hi']:.2f}]", f"{s15_t['median']:.1f}", f"{s15_t['iqr']:.2f}", f"{int(s15_t['min'])}-{int(s15_t['max'])}"],
        ]
        ax_t2 = f3.add_axes([0.04, 0.365, 0.92, 0.26])
        ax_t2.axis("off")
        t2 = ax_t2.table(
            cellText=rows_3b,
            colLabels=["Metric", "Mean", "SD", "95% t-CI", "Median", "IQR", "Min-Max"],
            loc="upper center",
            cellLoc="center",
            colWidths=[0.27, 0.11, 0.10, 0.18, 0.10, 0.09, 0.15],
        )
        t2.auto_set_font_size(False)
        t2.set_fontsize(7.3)
        t2.scale(1.0, 1.30)
        _style_table(t2)

        f3.text(0.05, 0.335, f"Paired tests (n=6, dof=5): wall diff t=2.83 (p={p_raw_w:.4f}); log-wall p={p_log_w:.4f}; log-sim p={p_log_s:.4f}. Total tiles: 91 -> 32.", fontsize=8.0, style="italic", color=SLATE)
        f3.text(0.05, 0.305, "Table 3c. Extended Multi-Seed & Additional Specimens (Optimized v2, n=9)", fontsize=9.8, fontweight="bold", color=NAVY)
        rows_3c = [
            [
                f"{r['specimen']} (s={r['seed']})",
                f"{r['wall_s']:.2f}",
                f"{r['sim_t_s']:.2f}",
                f"{r['tiles_scanned']}",
                f"{r['frames_acquired']}",
                f"{r['writes']}",
                f"{r['snr']:.2f}",
                f"{int(r['final_mag'])}x",
                "OK" if (not r["charging_end"] and not r["touch_alarm"]) else "WARN",
            ]
            for r in extended
        ]
        ax_t3 = f3.add_axes([0.04, 0.055, 0.92, 0.235])
        ax_t3.axis("off")
        t3 = ax_t3.table(
            cellText=rows_3c,
            colLabels=["Specimen (seed)", "Wall[s]", "Sim[s]", "Tiles", "Frames", "Writes", "SNR", "Final Mag", "Safety"],
            loc="upper center",
            cellLoc="center",
            colWidths=[0.18, 0.09, 0.09, 0.08, 0.09, 0.09, 0.09, 0.11, 0.09],
        )
        t3.auto_set_font_size(False)
        t3.set_fontsize(7.3)
        t3.scale(1.0, 1.25)
        _style_table(t3)
        pdf.savefig(f3)
        plt.close(f3)

        # ---- Page 4: Quantitative Benchmark Plots ----
        f4 = plt.figure(figsize=LETTER)
        _header_footer(
            f4,
            "4. Quantitative Performance & Raster-Settle Calibration Charts",
            "Per-specimen speedups, tile count reductions, 15-run timing stability, and horizontal scan-tear threshold",
            4,
        )
        ax_q = f4.add_axes([0.04, 0.20, 0.92, 0.69])
        ax_q.imshow(Image.open(charts["quant"]))
        ax_q.axis("off")
        _draw_wrapped_blocks(
            f4,
            [
                (
                    "Key Takeaways",
                    [
                        "1. Tail compression: baseline wall time variance (SD = 22.11 s, max = 74.19 s) dropped 5.8x to SD = 3.83 s (max = 21.13 s) across all specimens, making runtime predictable under a 600 s scored clock.",
                        "2. Zero-overhead capture & safety: all 15 sandbox sessions triggered 0 touch alarms, ended cleanly uncharged (`charging_end = False`), and disconnected cleanly (`open_sessions_after = []`).",
                    ],
                ),
            ],
            y_start=0.175,
        )
        pdf.savefig(f4)
        plt.close(f4)

        # ---- Page 5: Live Sandbox SEM Images Part I ----
        f5 = plt.figure(figsize=LETTER)
        _header_footer(
            f5,
            "5. Live Sandbox SEM Imagery — Overview to Final Lock (Group I)",
            "Paired overview (left) and final high-magnification captures (right) from v2 benchmark",
            5,
        )
        g1 = [r for r in paired if r["specimen"] in ("mems", "metalens", "asic", "cpu")]
        for idx, r in enumerate(g1):
            y_bot = 0.72 - idx * 0.215
            ov_p = REPO_ROOT / r["overview_png"]
            fin_p = REPO_ROOT / r["final_png"]
            ax_l = f5.add_axes([0.06, y_bot, 0.27, 0.165])
            ax_l.imshow(_load_norm_image(ov_p), cmap="gray")
            ax_l.set_title(f"{r['specimen']} (s={r['seed']}) Overview", fontsize=8.0, fontweight="bold", color=NAVY)
            ax_l.axis("off")

            ax_r = f5.add_axes([0.36, y_bot, 0.27, 0.165])
            ax_r.imshow(_load_norm_image(fin_p), cmap="gray")
            ax_r.set_title(f"Final @ {int(r['final_mag'])}x (SNR={r['snr']:.1f})", fontsize=8.0, fontweight="bold", color=TEAL)
            ax_r.axis("off")

            f5.text(
                0.655,
                y_bot + 0.135,
                "\n".join([
                    f"{r['specimen'].upper()} (seed={r['seed']})",
                    f"Wall: {r['baseline_wall_s']:.2f}s -> {r['wall_s']:.2f}s ({r['wall_speedup_x']:.2f}x)",
                    f"Sim:  {r['baseline_sim_t_s']:.2f}s -> {r['sim_t_s']:.2f}s ({r['sim_speedup_x']:.2f}x)",
                    f"Tiles: {r['baseline_tiles']} -> {r['tiles_scanned']} | Acq: {r['frames_acquired']}",
                    f"Method: {r['method']}",
                    f"Stage: ({r['x_um']:+.2f}, {r['y_um']:+.2f}) um",
                ]),
                fontsize=7.6,
                va="top",
                family="DejaVu Sans Mono",
                color="#1e293b",
            )
        pdf.savefig(f5)
        plt.close(f5)

        # ---- Page 6: Live Sandbox SEM Images Part II ----
        f6 = plt.figure(figsize=LETTER)
        _header_footer(
            f6,
            "6. Live Sandbox SEM Imagery — Cross-Specimen & Multi-Seed (Group II)",
            "Resist grating, soimems pad, dielectric, optics, photonic, and mems (seed=13) final captures",
            6,
        )
        g2 = [
            paired[5],  # resist s7
            paired[2],  # soimems s7
            extended[6],  # dielectric s7
            extended[7],  # optics s7
            extended[8],  # photonic s7
            extended[0],  # mems s13
        ]
        for idx, r in enumerate(g2):
            col = idx % 2
            row = idx // 2
            x0 = 0.05 + col * 0.465
            y0 = 0.655 - row * 0.285
            ax_g = f6.add_axes([x0, y0, 0.42, 0.215])
            ax_g.imshow(_load_norm_image(REPO_ROOT / r["final_png"]), cmap="gray")
            spd = f" ({r['wall_speedup_x']:.2f}x)" if "wall_speedup_x" in r else ""
            ax_g.set_title(
                f"{r['specimen']} (s={r['seed']}) @ {int(r['final_mag'])}x | {r['wall_s']:.1f}s wall{spd}, {r['tiles_scanned']} tiles",
                fontsize=7.8,
                fontweight="bold",
                color=NAVY,
            )
            ax_g.axis("off")
            f6.text(
                x0 + 0.005,
                y0 - 0.015,
                f"sim={r['sim_t_s']:.2f}s | SNR={r['snr']:.2f} | pos=({r['x_um']:+.1f}, {r['y_um']:+.1f}) um | chg={r['charging_end']}",
                fontsize=7.0,
                color=SLATE,
            )
        pdf.savefig(f6)
        plt.close(f6)

        # ---- Page 7: Practice Solves (2/9) & Hardware Diagnostics ----
        f7 = plt.figure(figsize=LETTER)
        _header_footer(
            f7,
            "7. Live Practice Solves (2 / 9) & Simulator Hardware Diagnostics",
            "Verified tries on try-hunt-patch-etched and try-hunt-patch-unetched plus simulator bug fixes",
            7,
        )
        p_prog = OUT_DIR / "figures" / "fig_metalens_progression.png"
        p_diag = OUT_DIR / "figures" / "fig_diagnostics.png"
        if p_prog.exists():
            ax_p = f7.add_axes([0.05, 0.56, 0.90, 0.33])
            ax_p.imshow(Image.open(p_prog))
            ax_p.axis("off")
        if p_diag.exists():
            ax_d2 = f7.add_axes([0.05, 0.27, 0.90, 0.25])
            ax_d2.imshow(Image.open(p_diag))
            ax_d2.axis("off")

        prac_rows = [
            [
                r["id"],
                r.get("specimen", "-"),
                f"{r.get('wall_s', 0):.2f} s",
                f"{r.get('sim_t_s', 0):.2f} s",
                str(r.get("tiles_scanned", "-")),
                "SOLVED" if r.get("correct") else r.get("reason", "-"),
            ]
            for r in prac.get("results", [])
        ]
        ax_tp = f7.add_axes([0.05, 0.055, 0.90, 0.195])
        ax_tp.axis("off")
        tp = ax_tp.table(
            cellText=prac_rows,
            colLabels=["Practice Challenge", "Specimen", "Wall", "Sim", "Tiles", "Status (live_practice_report.json)"],
            loc="upper center",
            cellLoc="center",
            colWidths=[0.27, 0.11, 0.11, 0.11, 0.08, 0.32],
        )
        tp.auto_set_font_size(False)
        tp.set_fontsize(7.2)
        tp.scale(1.0, 1.2)
        _style_table(tp)
        pdf.savefig(f7)
        plt.close(f7)

        # ---- Page 8: FSM+CV vs RL & Safety / Reproducibility ----
        f8 = plt.figure(figsize=LETTER)
        _header_footer(
            f8,
            "8. Offline FSM+CV vs. RL Benchmark, Safety Guards & Reproducibility",
            "Why deterministic CV + FSM outperforms RL in sparse-reward SEM defect search, and Option B repo layout",
            8,
        )
        ax_rl = f8.add_axes([0.05, 0.54, 0.90, 0.34])
        ax_rl.imshow(Image.open(charts["fsm_rl"]))
        ax_rl.axis("off")

        _draw_wrapped_blocks(
            f8,
            [
                (
                    "FSM + CV vs. Reinforcement Learning Benchmark (15 Synthetic Episodes, 3 Defect Classes)",
                    [
                        f"FSM+CV required 0 training episodes, solved {100.0 * bench['fsm_cv']['success_rate']:.1f}% (11/15) zero-shot with mean score {bench['fsm_cv']['mean_score']:.2f}, mean sim time {bench['fsm_cv']['mean_sim_time_s']:.2f} s, and mean error {bench['fsm_cv']['mean_error_um']:.2f} um. Both RL Sparse (2,852 frames) and RL Shaped (2,721 frames) achieved 0.0% success over 150 training episodes.",
                    ],
                ),
                (
                    "Safety Guards, Option B Modularity & Open Session Cleanliness",
                    [
                        "1. SafeSubmitSession: refuses submit() unless challenge_id starts with 'try-' AND explicit --allow-submit is set. Live scored competition tasks ('hunt-*') are completely untouched (attempts_left=1 on all 9 tasks).",
                        "2. Clean Session Release: every benchmark run closes its sandbox session inside a try/finally block and verifies open_sessions_after == [] so teammates sharing the API key are never blocked by the 1-sandbox-per-operator limit.",
                        "3. Reproducibility: `python -m unittest discover -s tests -q`, `python scripts/benchmark_sandbox_search.py` (with SEMTWIN_KEY), and `python scripts/make_search_strategy_report.py` regenerate all data, captures, and this PDF.",
                    ],
                ),
            ],
            y_start=0.50,
        )
        pdf.savefig(f8)
        plt.close(f8)

    print(f"Generated {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)", flush=True)
    return PDF_PATH


if __name__ == "__main__":
    build_pdf()
