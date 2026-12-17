"""Sandbox: probe current and charging vs spot (and hv) on an uncoated specimen. Read-only use.

    PYTHONPATH=src python scripts/sandbox_spot_test.py [specimen]

Fresh session per setting at 10,000x, 1024 x 768, 1 us: autoCB, autoFocus, autoCB, one frame.
Writes outputs/sandbox/probe/look/spot_test.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

SETTINGS = [{"spot": v} for v in (1, 2, 3, 5, 8, 10)] + [{"hv": 5000}, {"hv": 2000}, {"hv": 5000, "spot": 2}]


def main() -> None:
    spec = sys.argv[1] if len(sys.argv) > 1 else "insect"
    rows = []
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        for extra in SETTINGS:
            s = client.session(spec, 11)
            live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
            try:
                r0 = s.readouts()
                live.set(mag=10000, res="1024x768", dwell=1e-6, fastMove=False, detector="etd", **extra)
                live.acquire()
                for a in ("autoCB", "autoFocus", "autoCB"):
                    run_auto(live, a)
                img, rd = live.acquire()
                row = {**extra, "default_spot": r0.get("spot"), "probeCurrent_A": rd.get("probeCurrent"),
                       "charging": rd.get("charging"), "saturated_frac": round(float(np.mean(img >= 65535)), 4),
                       "p1_p50_p99": [int(v) for v in np.percentile(img, [1, 50, 99])]}
                rows.append(row)
                print(row, flush=True)
            finally:
                s.close()
    out = ROOT / "outputs" / "sandbox" / "probe" / "look" / "spot_test.json"
    out.write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
