"""Sandbox survey: are there persistent particle-like features near the stage centre?

    PYTHONPATH=src python scripts/sandbox_particle_survey.py

At the autoFocus/autoStig reference, two 1024 x 768 frames per magnification (autoCB at each);
features present in both frames are real (single-frame specks are detector noise spikes).
Writes outputs/sandbox/probe/survey/<specimen>_<mag>.npy, survey.png and survey.json.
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

from sandbox_validate_alignment import run_auto  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "probe" / "survey"
MAGS = (10000, 2000, 500)


def blobs(img: np.ndarray) -> list[tuple[int, int, float]]:
    """Compact bright or dark features after spike removal (3 x 3 median)."""
    a = ndi.gaussian_filter(ndi.median_filter(img.astype(float), 3), 1.2)
    out = []
    for th in (a - ndi.grey_opening(a, size=(21, 21)), ndi.grey_closing(a, size=(21, 21)) - a):
        lab, n = ndi.label(th > np.percentile(th, 99.8))
        for i, sl in enumerate(ndi.find_objects(lab), start=1):
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if 3 <= h <= 30 and 3 <= w <= 30 and 0.4 <= h / w <= 2.5:
                cy, cx = ndi.center_of_mass(th, lab, i)
                out.append((int(cy), int(cx), float(th[sl].max())))
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report, panels = {}, []
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        for spec in ("mems", "cpu"):
            s = client.session(spec, 11)
            live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
            try:
                live.set(mag=10000, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
                live.acquire()
                for a in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                    run_auto(live, a)
                live.set(dwell=2e-6)
                for mag in MAGS:
                    live.set(mag=mag)
                    live.acquire()
                    run_auto(live, "autoCB")
                    f1, _ = live.acquire()
                    f2, rd = live.acquire()
                    np.save(OUT / f"{spec}_{mag}.npy", np.stack([f1, f2]))
                    b1, b2 = blobs(f1), blobs(f2)
                    real = [p for p in b1 if any(abs(p[0] - q[0]) < 5 and abs(p[1] - q[1]) < 5 for q in b2)]
                    report[f"{spec}_{mag}"] = {"hfw_um": float(rd["hfw"]) * 1e6, "frame1": len(b1),
                                               "frame2": len(b2), "persistent": real[:40]}
                    panels.append((f"{spec}, {mag:,}x (field {float(rd['hfw']) * 1e6:.0f} um): "
                                   f"{len(real)} persistent features", f1, real))
                    print(spec, mag, report[f"{spec}_{mag}"]["hfw_um"], len(b1), len(b2), len(real), flush=True)
            finally:
                s.close()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (title, img, real) in zip(axes.ravel(), panels):
        a = ndi.median_filter(img.astype(float), 3)
        lo, hi = np.percentile(a, [1, 99.5])
        ax.imshow(np.clip((a - lo) / (hi - lo), 0, 1), cmap="gray")
        for y, x, _ in real:
            ax.add_patch(plt.Circle((x, y), 14, fill=False, ec="#ec4647", lw=1.2))
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(OUT / "survey.png", dpi=90)
    (OUT / "survey.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
