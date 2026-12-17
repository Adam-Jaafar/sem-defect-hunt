"""Sandbox check: is the first frame after a magnification (or scan) change stale or mixed?

    PYTHONPATH=src python scripts/sandbox_mag_freshness.py

At the autoFocus reference, alternates 10,000x and 2,000x and records the provider metric
and median of consecutive frames after each change, for different waits (in frame times).
Read-only use of SandboxClient; writes outputs/sandbox/probe/mag_freshness.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import optics, run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.provider_baseline import sharpness_objective  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402


def main() -> None:
    out = ROOT / "outputs" / "sandbox" / "probe"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        s = client.session("cpu", 11)
        try:
            for settle in (0.0, 1.0, 2.0):
                live = LiveAlignmentSession(s, settle_frames=settle, margin_s=0.05)
                if settle == 0.0:
                    live.set(mag=10000, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
                    live.acquire()
                    for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                        run_auto(live, a)
                    live.set(res="256x192", dwell=3e-6, contrast=optics(live)["contrast"] * 0.8)
                    for _ in range(2):
                        live.acquire()
                for mag in (2000, 10000, 2000, 10000):
                    live.set(mag=mag)
                    for k in range(4):
                        img, rd = live.acquire()
                        rows.append({"settle_frames": settle, "mag": mag, "frame_after_change": k,
                                     "score": sharpness_objective(img), "median": float(np.median(img)),
                                     "readout_mag": rd.get("mag"), "frameTime": rd.get("frameTime")})
                        print(rows[-1], flush=True)
                # A focus jump for comparison (no settle): +300 um and back.
                f0 = optics(live)["focus"]
                for df in (300e-6, 0.0):
                    live.set(focus=f0 + df)
                    for k in range(3):
                        img, rd = live.acquire()
                        rows.append({"settle_frames": settle, "mag": 10000, "focus_jump_um": df * 1e6,
                                     "frame_after_change": k, "score": sharpness_objective(img),
                                     "median": float(np.median(img))})
                        print(rows[-1], flush=True)
                live.set(focus=f0)
        finally:
            s.close()
    (out / "mag_freshness.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("wrote", out / "mag_freshness.json", time.strftime("%H:%M"))


if __name__ == "__main__":
    main()
