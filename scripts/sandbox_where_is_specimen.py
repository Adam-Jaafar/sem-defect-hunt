"""Sandbox look-around: what is under the beam at the stage centre, from 100x to 10,000x?

    PYTHONPATH=src python scripts/sandbox_where_is_specimen.py insect [more specimens]

autoCB and autoFocus at each magnification, one 1024 x 768 frame each, plus read-outs
(stage, charging). Writes outputs/sandbox/probe/look/<specimen>.png and .json. Read-only.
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
MAGS = (100, 500, 2000, 10000)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with SandboxClient() as client:
        if client.sandbox_sessions():
            sys.exit("A sandbox session is open; not touching it.")
        for spec in sys.argv[1:] or ["insect"]:
            s = client.session(spec, 11)
            live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
            rec, imgs = [], []
            try:
                live.set(res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
                for mag in MAGS:
                    live.set(mag=mag)
                    live.acquire()
                    for a in ("autoCB", "autoFocus", "autoCB"):
                        run_auto(live, a)
                    img, rd = live.acquire()
                    o = optics(live)
                    r = {"mag": mag, "hfw_um": float(rd["hfw"]) * 1e6, **o,
                         "p1_med_p99": [float(v) for v in np.percentile(img, [1, 50, 99])],
                         "charging": rd.get("charging"), "stage": rd.get("stage")}
                    rec.append(r)
                    imgs.append(img)
                    print(spec, r, flush=True)
            finally:
                s.close()
            fig, axes = plt.subplots(1, len(MAGS), figsize=(4.2 * len(MAGS), 3.6))
            for ax, img, r in zip(axes, imgs, rec):
                a = ndi.median_filter(img.astype(float), 3)
                lo, hi = np.percentile(a, [0.5, 99.5])
                ax.imshow(np.clip((a - lo) / max(hi - lo, 1), 0, 1), cmap="gray")
                ax.set_title(f"{spec} {r['mag']:,}x, field {r['hfw_um']:.0f} um\n"
                             f"autoCB C {r['contrast']:.0f} / B {r['brightness']:.0f}, "
                             f"raw p1/p50/p99 {r['p1_med_p99'][0]:.0f}/{r['p1_med_p99'][1]:.0f}/{r['p1_med_p99'][2]:.0f}",
                             fontsize=8.5, loc="left")
                ax.set_xticks([]); ax.set_yticks([])
            fig.tight_layout()
            fig.savefig(OUT / f"{spec}.png", dpi=90)
            (OUT / f"{spec}.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
