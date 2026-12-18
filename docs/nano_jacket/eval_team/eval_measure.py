"""Offline evidence: the measurement methods of every team branch on the SAME final frames of our live practice runs.

Reference = server verdicts. A correct answer v means the truth T is in [v/(1+tol), v/(1-tol)]; a wrong one means T is
outside it. All verdicts on the same sample (md5 of frame 001) are intersected. A method's value m is
  RIGHT  if every T still possible is within tol of m,
  WRONG  if no T still possible is within tol of m,
  ?      otherwise (the verdicts do not decide).
Read only: reads results/practice and the exported branches; writes JSON to gpu_test/eval_team/.
"""
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

HOME = Path.home() / "nano_jacket"
EB = HOME / "eval_branches"
OUT = HOME / "gpu_test/eval_team"
OUT.mkdir(parents=True, exist_ok=True)
TOL = {"particle-size": 0.04, "patch-unetched": 0.03}


def load(f):
    a = np.asarray(Image.open(f)).astype(np.float64)
    return a / 257.0 if a.max() > 255 else a                     # 0..255 float


# ---------------------------------------------------------------- methods
def ours_particle(im, px):
    sys.path.insert(0, str(HOME / "wt-dev"))
    from lab.recog.particle import particle_size
    m = particle_size(im.astype(np.uint8), px, "bse")
    return float(m.value) if m is not None and getattr(m, "value", None) else float("nan")


_OL = {}


def olivia_algs():
    """Her modules by file path (a plain 'import metrology' can resolve to another branch's module)."""
    if not _OL:
        import importlib.util
        sys.path.insert(0, str(EB / "olivia/metrology/method_eval"))
        sys.path.insert(0, str(EB / "olivia/metrology"))
        spec = importlib.util.spec_from_file_location("metrology", EB / "olivia/metrology/metrology.py")
        M = importlib.util.module_from_spec(spec)
        sys.modules["metrology"] = M
        spec.loader.exec_module(M)
        spec = importlib.util.spec_from_file_location("psize_benchmark", EB / "olivia/metrology/method_eval/psize_benchmark.py")
        PB = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(PB)
        _OL.update(PB=PB, M=M)
    return _OL["PB"], _OL["M"]


def olivia_particle(im, px):
    PB, M = olivia_algs()
    c = PB.crop_particle(im / 255.0)
    out = {}
    for k, f in PB.ALGS.items():
        try:
            out[f"olivia_{k}"] = float(f(c)) * px
        except Exception:  # noqa: BLE001
            out[f"olivia_{k}"] = float("nan")
    try:
        r = M.auto_measure(im / 255.0, px)
        out["olivia_AUTO"] = float(r["size"])
    except Exception as exc:  # noqa: BLE001
        out["olivia_AUTO"] = float("nan")
        out["olivia_AUTO_error"] = repr(exc)[:200]
    return out


def olivia_square(im, px):
    PB, M = olivia_algs()
    out = {}
    try:
        out["olivia_square_side"] = float(M.square_side(im / 255.0, px)["side"])
    except Exception as exc:  # noqa: BLE001
        out["olivia_square_side"] = float("nan")
        out["olivia_square_side_error"] = repr(exc)[:200]
    try:
        r = M.auto_measure(im / 255.0, px)
        out["olivia_AUTO"] = float(r["size"])
        out["olivia_AUTO_raw"] = {k: (float(v) if isinstance(v, (int, float)) else str(v)[:40]) for k, v in r.items()} if isinstance(r, dict) else str(r)[:200]
    except Exception as exc:  # noqa: BLE001
        out["olivia_AUTO"] = float("nan")
        out["olivia_AUTO_raw"] = repr(exc)[:200]
    return out


def adam(im, mag, brief):
    sys.path.insert(0, str(EB / "adam/src"))
    from sem_defect_hunt.metrology import measure_feature
    r = measure_feature(im.astype(np.uint8), mag, brief)
    return float(r.value_m), r.kind


def yichen(im, px, kind):
    sys.path.insert(0, str(EB / "yichen/benchmarks/nine_tasks"))
    import readout as RD                                           # noqa: E402
    from scenes import SCALE                                       # noqa: E402
    k = 0 if kind == "particle" else 5
    z = px * 1e6 / float(SCALE[k])                                 # our pixel -> his scene pixel
    small = nd.zoom(im, z, order=1)
    cy, cx = (np.array(small.shape) - 1) / 2.0
    crop = small[int(cy) - 48:int(cy) + 48, int(cx) - 48:int(cx) + 48]
    if crop.shape != (96, 96):
        return float("nan")
    if kind == "particle":
        _, _, val = RD.circle(crop, (47.5, 47.5))
        return float(val) / 0.9421 * 1e-6
    return float(RD.square(crop, (47.5, 47.5))) / 1.0246 * 1e-6


# ---------------------------------------------------------------- runs and verdicts
def runs(task):
    out = []
    for d in sorted((HOME / "results/practice").glob(f"*try-hunt-{task}_*")):
        f1 = sorted((d / "frames").glob("001_*"))
        if not f1 or not (d / "rehearsal.json").exists():
            continue
        r = json.loads((d / "rehearsal.json").read_text())
        sub = r.get("submission") or {}
        frames = [x for x in r["log"] if x.get("kind") == "frame"]
        meas = [x for x in frames if x["phase"] == "measure"] or sorted(frames, key=lambda x: float(x.get("mag") or 0))[-1:]
        out.append({"run": d.name, "dir": d, "sample": hashlib.md5(f1[0].read_bytes()).hexdigest()[:8],
                    "value": (sub.get("answer") or {}).get("value"),
                    "correct": bool((sub.get("response") or {}).get("correct")), "frame": meas[-1]})
    return out


def feasible(rs, tol):
    """Truth intervals still possible for a sample: list of (lo, hi)."""
    lo, hi = 0.0, math.inf
    bands = []
    for r in rs:
        v = r["value"]
        if v is None:
            continue
        b = (v / (1 + tol), v / (1 - tol))
        if r["correct"]:
            lo, hi = max(lo, b[0]), min(hi, b[1])
        else:
            bands.append(b)
    segs = [(lo, hi)] if lo < hi else []
    for b in bands:
        nxt = []
        for s in segs:
            if b[1] <= s[0] or b[0] >= s[1]:
                nxt.append(s)
                continue
            if s[0] < b[0]:
                nxt.append((s[0], b[0]))
            if b[1] < s[1]:
                nxt.append((b[1], s[1]))
        segs = nxt
    return segs


def judge(m, segs, tol):
    if m is None or not math.isfinite(m) or m <= 0:
        return "no value"
    a, b = m / (1 + tol), m / (1 - tol)                           # truths for which m would be accepted
    inside = all(a <= s[0] and s[1] <= b for s in segs if math.isfinite(s[1]))
    if segs and all(math.isfinite(s[1]) for s in segs) and inside:
        return "RIGHT"
    if all(s[1] <= a or s[0] >= b for s in segs):
        return "WRONG"
    return "?"


def main():
    res = {}
    for task, kind, brief in (("particle-size", "particle", "particle diameter"), ("patch-unetched", "square", "square side length")):
        tol = TOL[task]
        rs = runs(task)
        by = {}
        for r in rs:
            by.setdefault(r["sample"], []).append(r)
        rows = []
        for r in rs:
            fr = r["frame"]
            im = load(r["dir"] / "frames" / fr["file"])
            mag = float(fr["mag"])
            px = 0.127 / mag / im.shape[1]
            vals = {"ours_submitted": r["value"]}
            try:
                if kind == "particle":
                    vals["ours_replay"] = ours_particle(im, px)
                    vals.update(olivia_particle(im, px))
                else:
                    vals.update(olivia_square(im, px))
            except Exception:  # noqa: BLE001
                vals["error_olivia_or_ours"] = traceback.format_exc()[-300:]
            try:
                vals["adam"], vals["adam_kind"] = adam(im, mag, brief)
            except Exception:  # noqa: BLE001
                vals["adam"] = float("nan")
                vals["adam_error"] = traceback.format_exc()[-200:]
            try:
                vals["yichen"] = yichen(im, px, kind)
            except Exception:  # noqa: BLE001
                vals["yichen"] = float("nan")
                vals["yichen_error"] = traceback.format_exc()[-200:]
            segs = feasible(by[r["sample"]], tol)
            verdicts = {k: judge(v, segs, tol) for k, v in vals.items() if isinstance(v, (int, float)) and k != "adam_kind"}
            rows.append({"run": r["run"], "sample": r["sample"], "phase": fr["phase"], "mag": round(mag), "correct": r["correct"],
                         "truth_um": [[round(a * 1e6, 3), round(b * 1e6, 3) if math.isfinite(b) else None] for a, b in segs],
                         "values_um": {k: (round(v * 1e6, 3) if isinstance(v, float) and math.isfinite(v) else v)
                                       for k, v in vals.items() if not k.endswith("error") and k != "olivia_AUTO_raw"},
                         "verdict": verdicts, "olivia_AUTO_raw": vals.get("olivia_AUTO_raw"),
                         "errors": {k: v for k, v in vals.items() if k.endswith("error")}})
        res[task] = rows
    (OUT / "measure_eval.json").write_text(json.dumps(res, indent=1, default=str))
    for task, rows in res.items():
        print(f"== {task}")
        for x in rows:
            print(f"  {x['run'][:15]} {x['sample']} {'ok ' if x['correct'] else 'BAD'} mag {x['mag']} truth {x['truth_um']}")
            print("     " + " | ".join(f"{k} {x['values_um'].get(k)} {x['verdict'].get(k, '')}" for k in x["values_um"] if k != "adam_kind"))
            if x["errors"]:
                print("     errors:", {k: v[-120:] for k, v in x["errors"].items()})


if __name__ == "__main__":
    main()
