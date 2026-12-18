"""YICHEN: V8 classical per-task detect(gray, pixel_um, task) of yyang3025/jepa-unet dd6f694
(eval_branches/yichen/benchmarks/nine_tasks/V8/src, read only), with the module V8's Agent.modules routes each task
to. gray = the 8-bit frame (cv2.imread flag 0 of the saved 16-bit PNG, as V8's lab reader does). Found = accepted;
'refine' proposals (closer-scan requests) are kept as unaccepted detections. V8's focus-offset pixel calibration and its
repeated-exposure confirmation are not reproduced (single frames)."""
import importlib
import sys

import numpy as np

from det_common import HERE, limit_threads, load16, run_all, to_stage

sys.path.insert(0, str(HERE.parent.parent / "eval_branches/yichen/benchmarks/nine_tasks/V8/src"))
ROUTE = {"hunt-particle-find": ("v7.particles", "loose_particle"), "hunt-pad-crack": ("v7.soi", "cracked_pad"),
         "hunt-track-crack": ("v8.track", "open_track"), "hunt-track-short": ("v8.short_retry", "short_circuit"),
         "hunt-patch-etched": ("v8.patches", "missing_pillars")}


def yichen(f):
    mod, name = ROUTE[f["task"]]
    m = importlib.import_module("sem_defect_hunt." + mod)
    gray = (load16(f["file"]) >> 8).astype(np.uint8)
    r = m.detect(gray, f["pix_um"], name)
    if "x" not in r or not (r.get("accepted") or r.get("refine")):
        return []
    return [dict(xy=to_stage(f, float(r["x"]), float(r["y"])), score=float(r.get("score", 1.0) or 1.0),
                 found=bool(r.get("accepted")), kind="accepted" if r.get("accepted") else "refine",
                 reason=str(r.get("reason", ""))[:120])]


if __name__ == "__main__":
    limit_threads()
    run_all("yichen", yichen, int(sys.argv[1]) if len(sys.argv) > 1 else 16)
