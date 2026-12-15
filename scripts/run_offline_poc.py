"""Run offline verification & anomaly localization on real Virtual SEM captures."""

from __future__ import annotations

import json
from pathlib import Path

from sem_defect_hunt import (
    DefectDetector,
    analyze_image_quality,
    compute_fft_anisotropy,
    load_sem_grayscale,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = REPO_ROOT / "data" / "samples"

SAMPLE_META = {
    "mems_overview.png": {"mag": 200.0, "desc": "MEMS Device Overview (ETD)"},
    "mems_cantilever.png": {"mag": 2000.0, "desc": "MEMS Collapsed Cantilever (ETD)"},
    "mems_smiley_etd.png": {"mag": 25000.0, "desc": "MEMS 1 um Au Smiley (ETD)"},
    "mems_smiley_bsd.png": {"mag": 25000.0, "desc": "MEMS 1 um Au Smiley (BSD)"},
    "cpu_misaligned.png": {"mag": 10000.0, "desc": "CPU Cu Bridge Misaligned (ETD)"},
    "cpu_aligned.png": {"mag": 10000.0, "desc": "CPU Cu Bridge Aligned (ETD)"},
    "resist_bridge.png": {"mag": 20000.0, "desc": "Photoresist Grating Bridge (ETD)"},
}


def main() -> None:
    detector = DefectDetector()
    summary: dict[str, dict[str, object]] = {}

    print("=== SEM Image Quality & Alignment Metrics ===")
    for fname, meta in SAMPLE_META.items():
        path = SAMPLES_DIR / fname
        gray = load_sem_grayscale(path)
        rep = analyze_image_quality(gray, crop_hud=False)
        aniso, sectors = compute_fft_anisotropy(gray)
        summary[fname] = {
            "description": meta["desc"],
            "mag": meta["mag"],
            "mean": round(rep.mean, 2),
            "std": round(rep.std, 2),
            "saturated_pct": round(rep.saturated_pct, 2),
            "tenengrad": round(rep.tenengrad, 1),
            "laplacian_var": round(rep.laplacian_var, 2),
            "hf_fft_pct": round(rep.hf_fft_fraction * 100.0, 2),
            "grad_p95": round(rep.grad_p95, 1),
            "fft_anisotropy": round(aniso, 3),
            "fft_deg45": round(sectors["deg45"], 2),
        }
        print(
            f"{fname:20s} | Tenengrad={rep.tenengrad:8.1f} | "
            f"HF-FFT={rep.hf_fft_fraction*100:5.2f}% | "
            f"GradP95={rep.grad_p95:6.1f} | LapVar={rep.laplacian_var:7.1f}"
        )

    print("\n=== Defect Localization PoC (Periodic & Local Residual) ===")
    for fname in ("resist_bridge.png", "mems_smiley_etd.png"):
        gray = load_sem_grayscale(SAMPLES_DIR / fname)
        mag = float(SAMPLE_META[fname]["mag"])
        cand, _ = detector.detect(gray, mag=mag)
        summary[fname]["detected"] = {
            "method": cand.method,
            "u": round(cand.u, 1),
            "v": round(cand.v, 1),
            "snr": round(cand.snr, 2),
            "pitch_px": cand.pitch_px,
            "delta_stage_x_um": round(cand.delta_stage_x_m * 1e6, 3),
            "delta_stage_y_um": round(cand.delta_stage_y_m * 1e6, 3),
        }
        print(
            f"{fname:20s} -> method={cand.method:25s} "
            f"(u={cand.u:5.1f}, v={cand.v:5.1f}) SNR={cand.snr:5.2f}x "
            f"dX={cand.delta_stage_x_m*1e6:+.3f} um dY={cand.delta_stage_y_m*1e6:+.3f} um"
        )

    out_dir = REPO_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / "offline_poc_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nWrote metrics summary to {out_json}")


if __name__ == "__main__":
    main()
