"""Paired live-sandbox search benchmark & image capture for baseline vs. optimized CenterOutAgent.

SAFETY: Strictly uses unscored sandbox sessions (`client.session(...)`) and closes every session cleanly.
Never commits or stores API keys; pass `SEMTWIN_KEY` in environment or `--key`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from sem_defect_hunt.center_out_agent import CenterOutAgent, CenterOutConfig  # noqa: E402
from sem_defect_hunt.center_out_search import CenterOutExplorer  # noqa: E402
from sem_defect_hunt.center_roi_alignment import CenterROICalibrator  # noqa: E402
from sem_defect_hunt.detection_void import VoidAndDefectDetector  # noqa: E402
from sem_defect_hunt.session_utils import RetryingSession, call_with_503_retry  # noqa: E402
from sem_defect_hunt.vlm_gemini import GeminiSEMVerifier  # noqa: E402

BASELINE_SEED7_CASES: list[tuple[str, int, str]] = [
    ("mems", 7, "Find the large loose particle on the sample."),
    ("metalens", 7, "Find the centre of a square on the metalens where both the film and the pillars are missing."),
    ("soimems", 7, "Find the middle of a narrow crack in a gold contact pad on the MEMS sensor."),
    ("asic", 7, "Find the centre of a complete break in a wire on the fourth metal layer (M4). Look in the stepped window on the chip."),
    ("cpu", 7, "Find the defect"),
    ("resist", 7, "Find the defect in the grating"),
]

# Pre-optimization v1 baseline measurements recorded before v2 edits on identical seed=7 sandbox runs.
BASELINE_V1_SEED7: dict[str, dict[str, Any]] = {
    "mems": {"wall_s": 27.77, "sim_t_s": 20.50, "tiles": 8, "snr": 23.48, "x_um": 42.66, "y_um": 541.29},
    "metalens": {"wall_s": 16.69, "sim_t_s": 12.15, "tiles": 2, "snr": 2.21, "x_um": -27.51, "y_um": 22.31},
    "soimems": {"wall_s": 23.72, "sim_t_s": 14.45, "tiles": 9, "snr": 17.87, "x_um": 509.46, "y_um": 262.32},
    "asic": {"wall_s": 34.98, "sim_t_s": 21.45, "tiles": 16, "snr": 21.44, "x_um": -301.71, "y_um": 277.97},
    "cpu": {"wall_s": 57.25, "sim_t_s": 33.45, "tiles": 28, "snr": 7.56, "x_um": -546.09, "y_um": 159.17},
    "resist": {"wall_s": 74.19, "sim_t_s": 88.05, "tiles": 28, "snr": 6.55, "x_um": -274.87, "y_um": -58.48},
}

EXTENDED_MULTI_SEED_CASES: list[tuple[str, int, str]] = [
    ("mems", 13, "Find the large loose particle on the sample."),
    ("mems", 21, "Find the large loose particle on the sample."),
    ("soimems", 13, "Find the middle of a narrow crack in a gold contact pad on the MEMS sensor."),
    ("asic", 13, "Find the centre of a complete break in a wire on the fourth metal layer (M4). Look in the stepped window on the chip."),
    ("cpu", 13, "Find the defect"),
    ("resist", 13, "Find the defect in the grating"),
    ("dielectric", 7, "Find the loose particle on the sample."),
    ("optics", 7, "Find the defect"),
    ("photonic", 7, "Find the defect"),
]


class _RawCaptureAdapter:
    """Transparent proxy around raw semtwin Session capturing every rendered frame without extra calls."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.frames: list[tuple[float, dict[str, Any], np.ndarray]] = []
        self.write_count = 0
        self._last_ro: dict[str, Any] = {}

    @property
    def clock(self) -> Any:
        return getattr(self._raw, "clock", None)

    @property
    def id(self) -> Any:
        return getattr(self._raw, "id", None)

    @property
    def challenge(self) -> Any:
        return getattr(self._raw, "challenge", None)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)

    def set(self, **values: Any) -> Any:
        self.write_count += 1
        return self._raw.set(**values)

    def act(self, name: str) -> Any:
        self.write_count += 1
        return self._raw.act(name)

    def wait(self, seconds: float) -> Any:
        resp = self._raw.wait(seconds)
        if isinstance(resp, dict) and isinstance(resp.get("readouts"), dict):
            self._last_ro = dict(resp["readouts"])
        return resp

    def readouts(self) -> Any:
        ro = self._raw.readouts()
        if isinstance(ro, dict):
            self._last_ro = dict(ro)
        return ro

    def state(self) -> Any:
        st = self._raw.state()
        if isinstance(st, dict) and isinstance(st.get("readouts"), dict):
            self._last_ro = dict(st["readouts"])
        return st

    def image(self) -> Any:
        img = np.asarray(self._raw.image())
        mag = float(self._last_ro.get("mag", 0.0)) if self._last_ro else 0.0
        self.frames.append((mag, dict(self._last_ro), img.copy()))
        return img

    def acquire(self, *args: Any, **kwargs: Any) -> Any:
        frame, ro = self._raw.acquire(*args, **kwargs)
        if isinstance(ro, dict):
            self._last_ro = dict(ro)
        mag = float(ro.get("mag", 0.0)) if isinstance(ro, dict) else 0.0
        self.frames.append((mag, dict(ro) if isinstance(ro, dict) else {}, np.asarray(frame).copy()))
        return frame, ro

    def submit(self, **kwargs: Any) -> dict[str, Any]:
        return {"dry_run": True, "submitted": False, **kwargs}


def _save_preview_png(arr: np.ndarray, out_path: Path) -> None:
    a = np.asarray(arr, dtype=np.float64)
    p1, p99 = np.percentile(a, [1.0, 99.0])
    if p99 > p1:
        norm = np.clip((a - p1) / (p99 - p1), 0.0, 1.0)
    else:
        norm = a / max(1.0, float(a.max()))
    Image.fromarray((norm * 255.0).round().astype(np.uint8)).save(out_path)


def _build_optimized_agent() -> CenterOutAgent:
    return CenterOutAgent(
        config=CenterOutConfig(
            coarse_mag=350.0,
            mid_mag=2000.0,
            coarse_res="512x384",
            coarse_dwell_s=0.6e-6,
            verify_mag=4200.0,
            verify_res="512x384",
            verify_dwell_s=1.2e-6,
            top_k_candidates=3,
            max_search_tiles=28,
            high_mag_focus=True,
            use_overview_roi=True,
            pre_align=False,
            early_stop=True,
            early_stop_snr=6.2,
            early_stop_min_score=15.0,
            early_stop_min_tiles=2,
            settle_frames=1.50,
            settle_margin_s=0.25,
        ),
        calibrator=CenterROICalibrator(focus_span_m=0.12e-3, stig_span=0.08, focus_points=5, stig_points=3),
        explorer=CenterOutExplorer(overlap=0.25),
        detector=VoidAndDefectDetector(),
        vlm_verifier=GeminiSEMVerifier(api_key=None),
    )


def _run_case(client: Any, specimen: str, seed: int, brief: str, cap_dir: Path) -> dict[str, Any]:
    agent = _build_optimized_agent()
    raw = call_with_503_retry(lambda: client.session(specimen, seed=seed))
    cap_raw = _RawCaptureAdapter(raw)
    retrying = RetryingSession(
        cap_raw,
        settle_frames=agent.config.settle_frames,
        settle_margin_s=agent.config.settle_margin_s,
    )
    t0 = time.perf_counter()
    try:
        res = agent.run_locate_task(retrying, brief=brief)  # type: ignore[arg-type]
        wall_s = time.perf_counter() - t0
        ro = retrying.last_readouts
        cand = res.candidate
        sim_t = float(ro.get("t", 0.0)) if isinstance(ro, dict) else 0.0
        n_acq = len(cap_raw.frames)

        ov_path = cap_dir / f"{specimen}_s{seed}_overview.png"
        fin_path = cap_dir / f"{specimen}_s{seed}_final.png"
        if cap_raw.frames:
            _save_preview_png(cap_raw.frames[0][2], ov_path)
            _save_preview_png(cap_raw.frames[-1][2], fin_path)

        return {
            "specimen": specimen,
            "seed": seed,
            "brief": brief,
            "wall_s": round(wall_s, 2),
            "sim_t_s": round(sim_t, 2),
            "tiles_scanned": res.tiles_scanned,
            "frames_acquired": n_acq,
            "writes": cap_raw.write_count,
            "snr": round(float(cand.snr), 2) if cand else 0.0,
            "score": round(float(cand.score), 2) if cand else 0.0,
            "method": cand.method if cand else "none",
            "x_um": round(res.stage_x_m * 1e6, 2),
            "y_um": round(res.stage_y_m * 1e6, 2),
            "final_mag": float(cap_raw.frames[-1][0]) if cap_raw.frames else 0.0,
            "charging_end": bool(ro.get("charging", False)) if isinstance(ro, dict) else False,
            "touch_alarm": bool(ro.get("touchAlarm", False)) if isinstance(ro, dict) else False,
            "overview_png": str(ov_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "final_png": str(fin_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        }
    finally:
        try:
            raw.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark v2 CenterOutAgent vs v1 baseline on Virtual SEM sandbox.")
    parser.add_argument("--url", default=os.environ.get("SEMTWIN_URL", "https://virtual-sem-hackathon.bracara-photonics.com"))
    parser.add_argument("--key", default=os.environ.get("SEMTWIN_KEY", ""))
    parser.add_argument("--skip-extended", action="store_true", help="Only run the 6 paired seed=7 cases.")
    args = parser.parse_args()
    if not args.key:
        raise SystemExit("SEMTWIN_KEY is required (env var or --key).")

    from semtwin import Client

    client = Client(args.url, args.key)
    for open_s in call_with_503_retry(client.sessions):
        if open_s.challenge is None:
            open_s.close()

    cap_dir = REPO_ROOT / "docs" / "search_strategy" / "sandbox_captures"
    cap_dir.mkdir(parents=True, exist_ok=True)
    out_file = REPO_ROOT / "outputs" / "sandbox_optimization_results.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    paired_v2: list[dict[str, Any]] = []
    for specimen, seed, brief in BASELINE_SEED7_CASES:
        rec = _run_case(client, specimen, seed, brief, cap_dir)
        base = BASELINE_V1_SEED7[specimen]
        rec["baseline_wall_s"] = base["wall_s"]
        rec["baseline_sim_t_s"] = base["sim_t_s"]
        rec["baseline_tiles"] = base["tiles"]
        rec["wall_speedup_x"] = round(base["wall_s"] / max(0.01, rec["wall_s"]), 2)
        rec["sim_speedup_x"] = round(base["sim_t_s"] / max(0.01, rec["sim_t_s"]), 2)
        paired_v2.append(rec)
        print(
            f"[PAIRED {specimen:10s}] wall {base['wall_s']:5.2f}s -> {rec['wall_s']:5.2f}s ({rec['wall_speedup_x']:.2f}x) | "
            f"sim {base['sim_t_s']:5.2f}s -> {rec['sim_t_s']:5.2f}s | tiles {base['tiles']:2d} -> {rec['tiles_scanned']:2d} | snr={rec['snr']}",
            flush=True,
        )

    extended: list[dict[str, Any]] = []
    if not args.skip_extended:
        for specimen, seed, brief in EXTENDED_MULTI_SEED_CASES:
            rec = _run_case(client, specimen, seed, brief, cap_dir)
            extended.append(rec)
            print(
                f"[EXT {specimen:10s} s={seed:2d}] wall={rec['wall_s']:5.2f}s sim={rec['sim_t_s']:5.2f}s "
                f"tiles={rec['tiles_scanned']:2d} acq={rec['frames_acquired']:2d} snr={rec['snr']}",
                flush=True,
            )

    payload = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "paired_seed7": paired_v2,
        "extended_multi_seed": extended,
        "open_sessions_after": [(s.id, s.challenge) for s in client.sessions()],
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved results to {out_file} | open_sessions_after={payload['open_sessions_after']}", flush=True)


if __name__ == "__main__":
    main()
