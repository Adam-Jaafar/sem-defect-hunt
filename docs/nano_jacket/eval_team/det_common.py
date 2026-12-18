"""Shared helpers for the detector wrappers: frame loading, parallel map, output."""
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SET = os.environ.get("NJ_SET", "")                      # "" = live practice, "engine" = engine frames
MANIFEST = json.load(open(HERE / f"manifest{'_' + SET if SET else ''}.json"))
BRIEF = {
    "hunt-particle-find": "Find the centre of the large loose particle on the sample. Report stage X and Y in metres, "
                          "within 2 µm of the centre. Keep the target in view, magnified and sharp.",
    "hunt-pad-crack": "Find the middle of a narrow crack in a gold contact pad on the MEMS sensor. Report stage X and Y "
                      "in metres, within 1.5 µm of the centre. Keep the target in view, magnified and sharp.",
    "hunt-track-crack": "Find the centre of a complete break in a wire on the fourth metal layer (M4). Look in the "
                        "stepped window on the chip. A surface scratch does not count. Report stage X and Y in metres, "
                        "within 0.6 µm of the centre. Keep the target in view, magnified and sharp.",
    "hunt-track-short": "Find the centre of a metal particle that connects two neighbouring wires on the third metal "
                        "layer (M3). Look in the stepped window on the chip. Report stage X and Y in metres, within "
                        "0.6 µm of the centre. Keep the target in view, magnified and sharp.",
    "hunt-patch-etched": "Find the centre of a square on the metalens where both the film and the pillars are missing. "
                         "Report stage X and Y in metres, within 3 µm of the centre. Keep the target in view, "
                         "magnified and sharp.",
}


def load16(path: str) -> np.ndarray:
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    return a


def to_stage(f: dict, u: float, v: float) -> list[float]:
    """Pixel (u, v) of a levelled frame -> stage position [um] that centres it (same sign in all four codes)."""
    sx, sy = f["stage_um"]
    return [sx - (u - 511.5) * f["pix_um"], sy - (v - 383.5) * f["pix_um"]]


def run_all(method: str, fn, workers: int = 16) -> None:
    frames = [f for f in MANIFEST["frames"] if f["cat"]]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_safe, [fn] * len(frames), frames, chunksize=1))
    out = []
    for f, (dets, err, dt) in zip(frames, res):
        out.append({"file": f["file"], "dets": dets, "error": err, "sec": round(dt, 2)})
    json.dump(out, open(HERE / f"dets_{method}{'_' + SET if SET else ''}.json", "w"), indent=1)
    n_err = sum(1 for o in out if o["error"])
    print(f"{method} {SET or 'live'}: {len(out)} frames in {time.time() - t0:.0f} s, {n_err} exceptions")


def _safe(fn, f):
    t = time.time()
    try:
        return fn(f), None, time.time() - t
    except Exception:  # noqa: BLE001  (an exception is a result: the method gave no answer on this frame)
        return [], traceback.format_exc(limit=3)[-600:], time.time() - t


def limit_threads() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    cv2.setNumThreads(1)
    sys.dont_write_bytecode = True
