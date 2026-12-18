"""Closed-loop sandbox check of the scan-rotation (srot) handling used to centre a feature.

For a feature at a known pixel offset, move the stage with three rules and see where the
feature lands (it should land at the image centre):

* ``original``  : ``pixel_to_stage_delta`` as on the feature branch and mengkun-hackathon,
                  given the true srot.
* ``as_live``   : the same function given srot = 0, which is what the agent does on the
                  real server, where readouts() has no srot.
* ``fixed``     : the corrected rotation, given the true srot.

Then, with srot = 0, check whether the stage rotation ``rot`` changes the direction in
which stage X / Y steps move the image. All values come from a real challenge start
(srot -0.665, rot 0.612). Sandbox only; the sandbox is closed in ``finally``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

from .calibrate import ROOT, Calibrator
from .safe_client import SandboxClient

W, H = 1024, 768
SROT = -0.665020312583  # start state of a scored challenge (materials/api/challenges.json)
ROT = 0.611518718088


def pixel_size(mag: float) -> float:
    return 0.127 / mag / W


def rule_original(du: float, dv: float, mag: float, srot: float) -> tuple[float, float]:
    """Verbatim rotation of the original kinematics.pixel_to_stage_delta."""
    px = pixel_size(mag)
    dx, dy = -du * px, -dv * px
    if srot == 0.0:
        return dx, dy
    c, s = math.cos(srot), math.sin(srot)
    return dx * c - dy * s, dx * s + dy * c


def rule_fixed(du: float, dv: float, mag: float, srot: float) -> tuple[float, float]:
    px = pixel_size(mag)
    dx, dy = -du * px, -dv * px
    c, s = math.cos(srot), math.sin(srot)
    return dx * c + dy * s, -dx * s + dy * c


def ncc_map(img: np.ndarray, tpl: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation, valid region; entry (r, c) is the top-left corner."""
    img = img.astype(np.float64)
    t = tpl.astype(np.float64)
    t = t - t.mean()
    n = t.size
    num = fftconvolve(img, t[::-1, ::-1], mode="valid")
    ones = np.ones(t.shape)
    s1 = fftconvolve(img, ones, mode="valid")
    s2 = fftconvolve(img * img, ones, mode="valid")
    var = np.maximum(s2 - s1 * s1 / n, 1e-9)
    return num / (np.sqrt(var) * np.sqrt((t * t).sum()) + 1e-12)


def locate(img: np.ndarray, tpl: np.ndarray, excl: int = 30) -> dict:
    m = ncc_map(img, tpl)
    r, c = np.unravel_index(np.argmax(m), m.shape)
    best = float(m[r, c])
    m2 = m.copy()
    m2[max(0, r - excl): r + excl + 1, max(0, c - excl): c + excl + 1] = -1
    second = float(m2.max())
    h, w = tpl.shape
    return {"u": float(c + w / 2), "v": float(r + h / 2), "ncc": best, "second": second}


def pick_feature(ref: np.ndarray, size: int = 128) -> dict:
    """Most unique textured patch about 150-260 px from the centre (inside the frame)."""
    a = ndimage.gaussian_filter(ref.astype(np.float64), 1.0)
    best = None
    for du in (-240, -200, -160, 160, 200, 240):
        for dv in (-120, -60, 60, 120):
            u, v = W / 2 + du, H / 2 + dv
            r0, c0 = int(v - size / 2), int(u - size / 2)
            tpl = a[r0:r0 + size, c0:c0 + size]
            if tpl.std() / (tpl.mean() + 1e-9) < 0.05:
                continue
            loc = locate(a, tpl)
            if abs(loc["u"] - u) > 2 or abs(loc["v"] - v) > 2:
                continue
            cand = {"u": u, "v": v, "du": du, "dv": dv, "second": loc["second"], "r0": r0, "c0": c0}
            if best is None or cand["second"] < best["second"]:
                best = cand
    if best is None:
        raise RuntimeError("no unique textured patch found")
    return best


def predicted_landing(du: float, dv: float, D: tuple[float, float], mag: float, srot: float) -> tuple[float, float]:
    """Landing pixel under the measured model: image shift = R(+srot) D / pixel."""
    px = pixel_size(mag)
    c, s = math.cos(srot), math.sin(srot)
    su, sv = (c * D[0] - s * D[1]) / px, (s * D[0] + c * D[1]) / px
    return W / 2 + du + su, H / 2 + dv + sv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--specimen", default="mems")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--mag", type=float, default=1000.0)
    ap.add_argument("--out", default=str(ROOT / "results" / "verify_srot"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = SandboxClient(log_path=out / "requests.jsonl", max_rps=8.0)
    survey = json.loads((ROOT / "results/calibration" / f"{args.specimen}_survey.json").read_text())["chosen"]
    x0, y0, mag = survey["x"], survey["y"], args.mag
    res: dict = {"specimen": args.specimen, "mag": mag, "pixel_m": pixel_size(mag), "srot": SROT, "rot": ROT,
                 "base": [x0, y0], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with client.sandbox(args.specimen, args.seed) as box:
        cal = Calibrator(client, box, args.specimen, out, out / "frames")
        cal.ctx(block="verify_srot")
        cal.set(op="set_multi", stageX=x0, stageY=y0, mag=mag, res="1024x768", dwell=1e-6,
                srot=SROT, tilt=0.0, rot=0.0)
        box.act("autoFocus")
        cal.settle("focus")
        ref, _ = cal.acquire("srot_ref", purpose="reference at srot -0.665")
        a = ndimage.gaussian_filter(ref.astype(np.float64), 1.0)
        f = pick_feature(ref)
        tpl = a[f["r0"]:f["r0"] + 128, f["c0"]:f["c0"] + 128]
        res["feature"] = {k: f[k] for k in ("u", "v", "du", "dv", "second")}
        closed = {}
        rules = {"original": (rule_original, SROT), "as_live": (rule_original, 0.0), "fixed": (rule_fixed, SROT)}
        for name, (rule, srot_in) in rules.items():
            D = rule(f["du"], f["dv"], mag, srot_in)
            cal.set(op="set_stage", stageX=x0 + D[0], stageY=y0 + D[1])
            img, _ = cal.acquire(f"srot_{name}", purpose=f"centre with rule {name}")
            loc = locate(ndimage.gaussian_filter(img.astype(np.float64), 1.0), tpl)
            pu, pv = predicted_landing(f["du"], f["dv"], D, mag, SROT)
            closed[name] = {"stage_delta_m": D, "landed": [loc["u"], loc["v"]], "ncc": loc["ncc"],
                            "second": loc["second"],
                            "miss_px": math.hypot(loc["u"] - W / 2, loc["v"] - H / 2),
                            "miss_um": math.hypot(loc["u"] - W / 2, loc["v"] - H / 2) * pixel_size(mag) * 1e6,
                            "predicted_by_measured_model": [pu, pv]}
            print(name, json.dumps(closed[name], default=float), flush=True)
        res["closed_loop_srot"] = closed
        res["offset_px"] = math.hypot(f["du"], f["dv"])

        # Stage rotation: do stage X / Y steps move the image in other directions when rot != 0?
        step = 60 * pixel_size(mag)
        rot_res = {}
        for label, rot in (("rot0", 0.0), ("rot0.612", ROT)):
            cal.set(op="set_multi", stageX=x0, stageY=y0, srot=0.0, rot=rot)
            r0img, _ = cal.acquire(f"rot_{label}_ref", purpose=f"stage rotation {label} reference")
            ra = ndimage.gaussian_filter(r0img.astype(np.float64), 1.0)
            ctpl = ra[H // 2 - 96:H // 2 + 96, W // 2 - 96:W // 2 + 96]
            rot_res[label] = {}
            for axis, (dx, dy) in (("x", (step, 0.0)), ("y", (0.0, step))):
                cal.set(op="set_stage_small", stageX=x0 + dx, stageY=y0 + dy)
                img, _ = cal.acquire(f"rot_{label}_d{axis}", purpose=f"stage rotation {label} step +{axis}")
                loc = locate(ndimage.gaussian_filter(img.astype(np.float64), 1.0), ctpl)
                rot_res[label][axis] = {"du_px": loc["u"] - W / 2, "dv_px": loc["v"] - H / 2,
                                        "ncc": loc["ncc"], "second": loc["second"]}
                print(label, axis, rot_res[label][axis], flush=True)
        res["stage_rotation_steps_60px"] = rot_res

        # The real challenge combination: srot and rot both set, fixed rule.
        cal.set(op="set_multi", stageX=x0, stageY=y0, srot=SROT, rot=ROT)
        ref2, _ = cal.acquire("combo_ref", purpose="srot -0.665 and rot 0.612 reference")
        a2 = ndimage.gaussian_filter(ref2.astype(np.float64), 1.0)
        f2 = pick_feature(ref2)
        tpl2 = a2[f2["r0"]:f2["r0"] + 128, f2["c0"]:f2["c0"] + 128]
        combo = {"feature": {k: f2[k] for k in ("u", "v", "du", "dv", "second")}}
        for name, (rule, srot_in) in rules.items():
            D = rule(f2["du"], f2["dv"], mag, srot_in)
            cal.set(op="set_stage", stageX=x0 + D[0], stageY=y0 + D[1])
            img, _ = cal.acquire(f"combo_{name}", purpose=f"srot+rot, centre with rule {name}")
            loc = locate(ndimage.gaussian_filter(img.astype(np.float64), 1.0), tpl2)
            combo[name] = {"landed": [loc["u"], loc["v"]], "ncc": loc["ncc"], "second": loc["second"],
                           "miss_px": math.hypot(loc["u"] - W / 2, loc["v"] - H / 2),
                           "miss_um": math.hypot(loc["u"] - W / 2, loc["v"] - H / 2) * pixel_size(mag) * 1e6}
            print("combo", name, json.dumps(combo[name], default=float), flush=True)
        res["closed_loop_srot_and_rot"] = combo

        # Beam shift: challenge starts have bsX / bsY of about +-15e-6. Does it move the image
        # without moving the stage (which would offset a reported stage position)?
        cal.set(op="set_multi", stageX=x0, stageY=y0, srot=0.0, rot=0.0, bsX=0.0, bsY=0.0)
        b0, rep0 = cal.acquire("bs_ref", purpose="beam shift reference")
        ba = ndimage.gaussian_filter(b0.astype(np.float64), 1.0)
        btpl = ba[H // 2 - 96:H // 2 + 96, W // 2 - 96:W // 2 + 96]
        bs_res = {"stage_readout_ref": (rep0.get("readouts") or {}).get("stage")}
        for label, vals in (("bsX", {"bsX": 1.37e-5, "bsY": 0.0}), ("bsY", {"bsX": 0.0, "bsY": 1.37e-5})):
            r = cal.set(op="set_beam_shift", **vals)
            img, rep = cal.acquire(f"bs_{label}", purpose=f"beam shift {label} 13.7e-6")
            loc = locate(ndimage.gaussian_filter(img.astype(np.float64), 1.0), btpl)
            bs_res[label] = {"set": vals, "applied": r.get("applied"), "errors": r.get("errors"),
                             "du_px": loc["u"] - W / 2, "dv_px": loc["v"] - H / 2,
                             "shift_um": [(loc["u"] - W / 2) * pixel_size(mag) * 1e6,
                                          (loc["v"] - H / 2) * pixel_size(mag) * 1e6],
                             "ncc": loc["ncc"], "second": loc["second"],
                             "stage_readout": (rep.get("readouts") or {}).get("stage")}
            print("beam shift", label, json.dumps(bs_res[label], default=float), flush=True)
        cal.set(op="set_beam_shift", bsX=0.0, bsY=0.0)
        res["beam_shift"] = bs_res
        cal.finish()
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "verify_srot.json").write_text(json.dumps(res, indent=1, default=float))
    print("saved", out / "verify_srot.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
