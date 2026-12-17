"""Sandbox: which settings stop the insect specimen charging at 10,000x? (read-only use)

    PYTHONPATH=src python scripts/sandbox_charging_test.py

Each variant in a fresh sandbox session at 10,000x, 1024 x 768, 1 us: autoCB, autoFocus,
autoCB, then one frame. Records read-out `charging` and the grey-level spread.
Writes outputs/sandbox/probe/look/insect_charging.png and .json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from sandbox_validate_alignment import optics, run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "probe" / "look"
VARIANTS = {
    "default (15 kV)": {},
    "coat au": {"coat": "au"},
    "coat c": {"coat": "c"},
    "low vacuum 60 Pa": {"lowVac": True, "pres": 60.0},
    "hv 2 kV": {"hv": 2000},
    "dwell 0.1 us": {"dwell": 1e-7},
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rec, imgs = {}, {}
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        for name, extra in VARIANTS.items():
            s = client.session("insect", 11)
            live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
            try:
                base = {"mag": 10000, "res": "1024x768", "dwell": 1e-6, "fastMove": False, "detector": "etd"}
                try:
                    live.set(**{**base, **extra})
                except Exception as exc:  # a refused control is a result too
                    rec[name] = {"error": f"{type(exc).__name__}: {exc}"}
                    print(name, rec[name], flush=True)
                    continue
                live.acquire()
                for a in ("autoCB", "autoFocus", "autoCB"):
                    run_auto(live, a)
                img, rd = live.acquire()
                p = [float(v) for v in np.percentile(img, [1, 50, 99])]
                rec[name] = {"charging": rd.get("charging"), "p1_p50_p99": p,
                             "saturated_frac": float(np.mean(img >= 65535)), **optics(live)}
                imgs[name] = img
                print(name, rec[name], flush=True)
            finally:
                s.close()
    fig, axes = plt.subplots(1, len(imgs), figsize=(3.8 * len(imgs), 3.4))
    for ax, (name, img) in zip(np.atleast_1d(axes), imgs.items()):
        a = ndi.median_filter(img.astype(float), 3)
        lo, hi = np.percentile(a, [0.5, 99.5])
        ax.imshow(np.clip((a - lo) / max(hi - lo, 1), 0, 1) if hi > lo else np.ones_like(a), cmap="gray",
                  vmin=0, vmax=1)
        r = rec[name]
        ax.set_title(f"{name}\ncharging={r['charging']}, saturated {100 * r['saturated_frac']:.0f} %",
                     fontsize=8.5, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "insect_charging.png", dpi=90)
    (OUT / "insect_charging.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
