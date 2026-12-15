"""Generate high-resolution figures for the Word technical findings report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "data" / "samples"
FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO_ROOT / "src"))

from sem_defect_hunt.line_operators import compute_line_response_map  # noqa: E402
from sem_defect_hunt.metrics import load_sem_grayscale  # noqa: E402

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})


def load_rgb(name: str) -> np.ndarray:
    return np.asarray(Image.open(SAMPLES_DIR / name))[:, :, :3]


def make_charging_figure() -> None:
    fig = plt.figure(figsize=(11.5, 5.2), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.15], wspace=0.16, hspace=0.48)

    panels = [
        (gs[0, 0], "dielectric_15kv_charging.png", "Dielectric SiO2 · 15.0 kV HiVac ETD\nCHARGING (34.4% sat, 27.4 um drift)", "#B91C1C"),
        (gs[0, 1], "dielectric_1p5kv_clean.png",   "Dielectric SiO2 · 1.50 kV HiVac ETD\nClean surface (3.4% sat, HF 34.5%)", "#047857"),
        (gs[1, 0], "optics_5kv_etd_charging.png",  "Diffractive Optics · 5.0 kV HiVac ETD\nWhiteout mid-scan (73.4% sat)", "#B91C1C"),
        (gs[1, 1], "optics_5kv_lvd_clean.png",     "Diffractive Optics · 5.0 kV LoVac LVD\nUncharged full scan (0.0% sat)", "#047857"),
    ]
    for slot, fn, title, col in panels:
        ax = fig.add_subplot(slot)
        ax.imshow(load_rgb(fn))
        ax.axis("off")
        ax.set_title(title, fontsize=8.8, fontweight="bold", color=col, pad=4)

    ax_s = fig.add_subplot(gs[0, 2])
    ax_s.spines["top"].set_visible(False)
    ax_s.spines["right"].set_visible(False)
    ax_s.grid(True, axis="y", linestyle="--", alpha=0.4)
    labels = ["Dielectric\n(15 vs 1.5 kV)", "Optics\n(HiVac vs LVD)"]
    x = np.arange(2)
    w = 0.34
    b1 = ax_s.bar(x - w / 2, [34.4, 73.4], width=w, color="#DC2626", label="Charging (HiVac ETD)")
    b2 = ax_s.bar(x + w / 2, [3.4, 0.0], width=w, color="#059669", label="Mitigated (1.5kV / LoVac)")
    ax_s.set_xticks(x)
    ax_s.set_xticklabels(labels, fontsize=8.5)
    ax_s.set_ylabel("Saturated Pixels [%]", fontsize=8.5)
    ax_s.set_ylim(0, 88)
    ax_s.set_title("Whiteout Saturation Drop", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax_s.legend(loc="upper left", fontsize=7.5)
    for b in b1:
        ax_s.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold", color="#991B1B")
    for b in b2:
        ax_s.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold", color="#065F46")

    ax_h = fig.add_subplot(gs[1, 2])
    ax_h.spines["top"].set_visible(False)
    ax_h.spines["right"].set_visible(False)
    ax_h.grid(True, axis="y", linestyle="--", alpha=0.4)
    b3 = ax_h.bar(x - w / 2, [5.48, 12.20], width=w, color="#F59E0B", label="Charging")
    b4 = ax_h.bar(x + w / 2, [34.53, 42.19], width=w, color="#0284C7", label="Mitigated")
    ax_h.set_xticks(x)
    ax_h.set_xticklabels(labels, fontsize=8.5)
    ax_h.set_ylabel("HF-FFT Spectral Fraction [%]", fontsize=8.5)
    ax_h.set_ylim(0, 52)
    ax_h.set_title("High-Frequency Structure Recovery", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax_h.legend(loc="upper left", fontsize=7.5)
    for b in b3:
        ax_h.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold", color="#92400E")
    for b in b4:
        ax_h.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.0, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold", color="#0369A1")

    plt.savefig(FIG_DIR / "fig_charging_mitigation.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_specimen_atlas() -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12.0, 5.6), dpi=300, facecolor="#FFFFFF")
    items = [
        ("mems_overview.png", "MEMS Device (200x ETD)\n3 Defect Hunt tasks"),
        ("cpu_aligned.png", "CPU Interconnect (10 kx ETD)\n3 Defect Hunt tasks"),
        ("resist_bridge.png", "Photoresist on Si (20 kx ETD)\n3 Defect Hunt tasks"),
        ("pic_soi_lvd.png", "Photonic IC SOI (1 kx LVD)\n1 Defect Hunt task (100nm)"),
        ("metalens_inlens_25kx.png", "TiO2 Metalens (25 kx In-lens)\nSeeded · Metrology pillars"),
        ("photonic_sin_2kv.png", "Photonic IC SiN (1.5 kx ETD)\nSeeded · Waveguides"),
        ("soimems_5kv.png", "SOI MEMS Sensor (1.5 kx ETD)\nSeeded · Etch electrodes"),
        ("tpp_5kv_lvd.png", "TPP 3D Prints (1.2 kx LVD)\nPolymer micro-boat (LoVac)"),
    ]
    for ax, (fn, title) in zip(axes.flat, items):
        ax.imshow(load_rgb(fn))
        ax.axis("off")
        ax.set_title(title, fontsize=8.4, fontweight="bold", color="#0F172A", pad=4)
    plt.tight_layout(pad=0.8)
    plt.savefig(FIG_DIR / "fig_specimen_atlas.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


def make_benchmark_figure() -> None:
    bench_path = REPO_ROOT / "outputs" / "benchmark_rl_vs_fsm.json"
    data = json.loads(bench_path.read_text(encoding="utf-8"))
    fsm = data["fsm_cv"]
    rl_sp = data["rl_sparse"]
    rl_sh = data["rl_shaped"]

    # Compute per-archetype FSM metrics + line operator demo
    recs = fsm["records"]
    kinds = ["periodic_grating", "isolated_particle", "cpu_grid"]
    k_labels = ["Periodic Grating\n(Resist Break)", "Isolated Particle\n(Au Nanocube)", "2D CPU Grid\n(Cu Short)"]
    k_succ = [100.0 * np.mean([r["correct"] for r in recs if r["kind"] == k]) for k in kinds]
    k_score = [np.mean([r["score"] for r in recs if r["kind"] == k]) for k in kinds]

    fig = plt.figure(figsize=(11.8, 4.4), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.25], wspace=0.32)

    # Panel A: Method Comparison (FSM+CV vs RL Sparse vs RL Shaped)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    methods = ["Physics-FSM\n+ CV (0 train)", "PyTorch RL\nSparse (150 ep)", "PyTorch RL\nShaped (150 ep)"]
    succ_vals = [fsm["success_rate"] * 100.0, rl_sp["final_50ep_success_rate"] * 100.0, rl_sh["final_50ep_success_rate"] * 100.0]
    bars = ax1.bar(methods, succ_vals, color=["#0284C7", "#94A3B8", "#CBD5E1"], width=0.55)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Success Rate [%]", fontsize=8.8)
    ax1.set_title("Zero-Shot FSM+CV vs. RL (Offline Sim)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax1.tick_params(axis="x", labelsize=8.0)
    ax1.text(0, succ_vals[0] + 2.5, f"{succ_vals[0]:.1f}%\n(score {fsm['mean_score']:.0f})", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0369A1")
    ax1.text(1, 3.0, "0.0%\n(2,852 frames)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#475569")
    ax1.text(2, 3.0, "0.0%\n(2,721 frames)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#475569")

    # Panel B: FSM+CV Breakdown by Defect Archetype
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    x = np.arange(len(kinds))
    b_k = ax2.bar(x, k_succ, color=["#059669", "#0D9488", "#F59E0B"], width=0.52)
    ax2.set_xticks(x)
    ax2.set_xticklabels(k_labels, fontsize=7.8)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("FSM+CV Pass Rate [%]", fontsize=8.8)
    ax2.set_title("FSM+CV Performance by Archetype", fontsize=9.5, fontweight="bold", color="#0F172A")
    for idx, (b, sc) in enumerate(zip(b_k, k_score)):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.5, f"{b.get_height():.0f}%\n(mean {sc:.0f})", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")

    # Panel C: AnalyticLineBank (ATHENA Day 25 inspired) response on real CPU M1/Cu grain image
    ax3 = fig.add_subplot(gs[0, 2])
    cpu_half = load_sem_grayscale(SAMPLES_DIR / "cpu_aligned.png")[::2, ::2]
    line_map = compute_line_response_map(cpu_half)
    ax3.imshow(line_map, cmap="magma")
    ax3.axis("off")
    ax3.set_title("AnalyticLineBank (32 Steerable Kernels)\non Real CPU Cu Short Image", fontsize=9.0, fontweight="bold", color="#0F172A")

    plt.savefig(FIG_DIR / "fig_fsm_vs_rl_benchmark.png", dpi=300, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)


if __name__ == "__main__":
    make_charging_figure()
    make_specimen_atlas()
    make_benchmark_figure()
    print("Generated all 3 report figures successfully in:", FIG_DIR)
