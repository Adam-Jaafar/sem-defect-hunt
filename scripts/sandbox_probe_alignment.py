"""Probe the sandbox before the alignment validation (unscored sandbox only).

Measures what the live adapter has to handle:
  1. image format at reduced scan resolutions (block expansion),
  2. frame freshness after a focus change (how long until the frame reflects it),
  3. how autoFocus / autoStig / autoCB complete on the simulated clock,
  4. how the autoFocus result relates to the stage working distance.

    python scripts/sandbox_probe_alignment.py [--specimen cpu] [--seed 11]

Writes outputs/sandbox/probe/probe.json and a few PNGs. Uses SandboxClient, which
blocks challenges, submit and give-up. Closes its sandbox session at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sem_defect_hunt.image_control import quality  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OUT = ROOT / "outputs" / "sandbox" / "probe"


def native(img: np.ndarray, res: str) -> np.ndarray:
    w, h = (int(v) for v in res.split("x"))
    k = img.shape[1] // w
    return img[: h * k, : w * k].reshape(h, k, w, k).mean((1, 3)).round().astype(np.uint16)


def sharp(img: np.ndarray) -> float:
    return float(quality(img).tenengrad)


def save(img: np.ndarray, name: str) -> None:
    a = img.astype(float)
    lo, hi = np.percentile(a, (0.5, 99.5))
    Image.fromarray(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)).save(OUT / name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specimen", default="cpu")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rec: dict = {"specimen": args.specimen, "seed": args.seed}

    with SandboxClient() as c:
        if c.sandbox_sessions():
            sys.exit("A sandbox session is already open for this operator; not touching it.")
        s = c.session(args.specimen, args.seed)
        try:
            st = s.state()
            rec["start_controls"] = {k: st["controls"][k] for k in
                                     ("focus", "wd", "mag", "hv", "spot", "dwell", "res", "detector",
                                      "stigX", "stigY", "brightness", "contrast", "fastMove")}
            rec["start_readouts"] = {k: st["readouts"].get(k) for k in ("focus", "frameTime", "stage", "wdMin",
                                                                        "hfw", "pixel", "message")}

            # 1) frame time and image format per resolution
            rec["res"] = {}
            for res in ("1024x768", "256x192"):
                s.set(res=res, dwell=1e-6, fastMove=False)
                img, ro = s.acquire(margin=0.5)
                blocks = img.shape[1] // int(res.split("x")[0])
                uniform = bool(blocks == 1 or np.all(img[:blocks, :blocks] == img[0, 0]))
                rec["res"][res] = {"frameTime": ro["frameTime"], "shape": list(img.shape),
                                   "dtype": str(img.dtype), "block": blocks, "block_uniform": uniform,
                                   "p01_p50_p99": [float(v) for v in np.percentile(img, (1, 50, 99))]}
                save(img, f"res_{res}.png")

            # 2) freshness: big focus step, then successive acquires with the default margin
            s.set(res="256x192", dwell=1e-6)
            for _ in range(2):
                s.acquire(margin=0.5)
            f0 = s.get()["focus"]
            ref = native(s.acquire(margin=0.5)[0], "256x192")
            fresh = {"focus0": f0, "sharp_at_f0": sharp(ref), "after_step": []}
            s.set(focus=f0 + 400e-6)
            for i in range(4):
                img, ro = s.acquire()  # default margin 0.05
                n = native(img, "256x192")
                rows = [sharp(n[r:r + 48]) for r in range(0, 192, 48)]
                fresh["after_step"].append({"i": i, "t": ro["t"], "sharp": sharp(n), "row_bands": rows})
            s.set(focus=f0)
            img, ro = s.acquire()
            fresh["back_first"] = sharp(native(img, "256x192"))
            img, ro = s.acquire()
            fresh["back_second"] = sharp(native(img, "256x192"))
            rec["freshness"] = fresh

            # 3) auto procedures from a defocused, astigmatic start
            s.set(focus=f0 + 300e-6, stigX=0.25, stigY=-0.2)
            s.acquire(margin=0.5)
            autos = {}
            for name in ("autoCB", "autoFocus", "autoStig", "autoFocus"):
                t0 = s.state()["readouts"]["t"]
                w0 = time.time()
                res_act = s.act(name)
                trace = []
                for _ in range(40):
                    w = s.wait(0.5)
                    ct, ro = w["controls"], w["readouts"]
                    trace.append((round(ro["t"], 2), ct["focus"], ct["stigX"], ct["stigY"],
                                  ct["brightness"], ct["contrast"], str(ro.get("message"))[:60]))
                    if len(trace) >= 4 and trace[-1][1:6] == trace[-4][1:6]:
                        break
                autos.setdefault(name, []).append({"act": res_act, "t0": t0, "wall_s": round(time.time() - w0, 2),
                                                   "trace": trace})
            rec["autos"] = autos
            st = s.state()
            rec["after_autos"] = {"controls": {k: st["controls"][k] for k in ("focus", "wd", "stigX", "stigY",
                                                                              "brightness", "contrast")},
                                  "stage": st["readouts"].get("stage"), "wdMin": st["readouts"].get("wdMin")}
            img, _ = s.acquire(margin=0.5)
            save(img, "after_autos.png")
            rec["after_autos"]["sharp"] = sharp(native(img, "256x192"))
        finally:
            s.close()
            rec["closed"] = True

    (OUT / "probe.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(json.dumps(rec, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
