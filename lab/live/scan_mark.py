"""Sandbox test: does repeated scanning at high magnification leave a dark square (Jie, practice track-crack)?

asic, hunt-track-crack start controls, levelled, backscattered electron detector at the hunt contrast and
brightness, on the track array (X -462 um, Y +51.2 um):
  A0, A1 at 2350x (same state twice: identical frames = no change per frame);
  20 frames at 4x (9400x), then B at 2350x;  20 frames at 16x (37600x), then C at 2350x.
A dark square of the high-magnification field in B or C (against A0) means scanning marks the specimen.
Sandbox only; no challenge is started; the sandbox is closed in a finally.

    python -m lab.live.scan_mark
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .calibrate import ROOT, Calibrator
from .safe_client import SandboxBusy, SandboxClient, ServerDown, SessionLost

SKIP = {"gtX", "gtY", "gsX", "gsY", "apX", "apY", "scX", "scY"}
BASE_MAG, XY = 2350.0, (-462e-6, 51.2e-6)


def box_stats(a: np.ndarray, ref: np.ndarray, ratio: float) -> dict:
    h, w = a.shape
    y0, y1 = int(h / 2 * (1 - ratio)), int(h / 2 * (1 + ratio))
    x0, x1 = int(w / 2 * (1 - ratio)), int(w / 2 * (1 + ratio))
    d = a.astype(np.float64) - ref.astype(np.float64)
    m = np.ones_like(d, bool)
    m[y0:y1, x0:x1] = False
    return {"inner_diff": float(d[y0:y1, x0:x1].mean()), "outer_diff": float(d[m].mean()),
            "inner_ratio": float(a[y0:y1, x0:x1].mean() / max(ref[y0:y1, x0:x1].mean(), 1e-9)),
            "max_abs_diff": float(np.abs(d).max())}


def run(cal: Calibrator, start: dict) -> dict:
    out: dict = {}
    cal.set(op="set_start", **{k: v for k, v in start.items() if k not in SKIP})
    wd = float(cal.s.readouts()["stage"]["wd"])
    cal.set(op="set_hunt", srot=math.atan2(math.sin(-start.get("rot", 0.0)), math.cos(-start.get("rot", 0.0))),
            tilt=0.0, bsX=0.0, bsY=0.0, detector="bse", contrast=60.0, brightness=11.0, mag=BASE_MAG,
            res="1024x768", dwell=1e-6, stageX=XY[0], stageY=XY[1], focus=wd - 85e-6)
    a0, _ = cal.acquire("A0_m2350", "reference")
    a1, _ = cal.acquire("A1_m2350", "reference again, same state")
    out["A1_vs_A0"] = box_stats(a1, a0, 0.25)
    for tag, k in (("B", 4.0), ("C", 16.0)):
        cal.set(op=f"set_x{k:g}", mag=BASE_MAG * k)
        means = []
        for i in range(20):
            img, _ = cal.acquire(f"{tag}_hi{i:02d}" if i in (0, 19) else None, f"{k:g}x scan {i}")
            means.append(float(img.mean()))
        cal.set(op="set_base", mag=BASE_MAG)
        b, _ = cal.acquire(f"{tag}_m2350", f"after 20 frames at {k:g}x")
        out[tag] = {"hi_means": means, "vs_A0": box_stats(b, a0, 0.5 / k)}
        print(f"  {tag}: hi mean {means[0]:.0f} -> {means[-1]:.0f}; inner ratio {out[tag]["vs_A0"]["inner_ratio"]:.4f}",
              flush=True)
    return out


def main() -> int:
    out = ROOT / "results" / "scan_mark"
    out.mkdir(parents=True, exist_ok=True)
    start = json.loads((ROOT / "materials/api/challenges.json").read_text())["hunt-track-crack"]["start"]["controls"]
    client = SandboxClient(log_path=out / "requests.jsonl", max_rps=8.0)
    res: dict = {"specimen": "asic", "seed": 731, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    try:
        with client.sandbox("asic", 731) as box:
            cal = Calibrator(client, box, "asic", out, out / "frames")
            cal.ctx(block="scan_mark")
            cal.controls.update(box.get())
            res.update(run(cal, start))
            cal.finish()
    except (SandboxBusy, SessionLost, ServerDown) as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"
        print("stopped:", res["error"], flush=True)
        (out / "partial.json").write_text(json.dumps(res, indent=1, default=float))
        return 2 if isinstance(exc, SessionLost) else 1
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "scan_mark.json").write_text(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
