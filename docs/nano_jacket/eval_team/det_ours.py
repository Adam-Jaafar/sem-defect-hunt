"""OURS: the shipped detectors (nj/integration-v1 9939998, exported read-only to code_ours) with the final
lab/data/live_params.json of each hunt.
nj_fsm hunts: _Run._detect_reffree (lab.recog find_target + blob_k_sigma blobs, box scoring), accepted when the
scored SNR >= golden_min_snr.  particle-find (nj_particle): survey = find_particles over the survey diameter range,
whole particles first, largest first; zoom = the particle nearest the centre (within 0.3 w), accepted when its shape
score >= find_min_score (the specimen mask atlas of the survey is not applied here)."""
import json
import sys
from types import SimpleNamespace

import numpy as np

from det_common import HERE, MANIFEST, load16, limit_threads, run_all, to_stage

sys.path.insert(0, str(HERE / "code_ours"))
from lab.policies import nj_fsm, nj_particle  # noqa: E402
from lab.recog.particle import find_particles  # noqa: E402

LIVE = json.load(open(HERE / "code_ours/lab/data/live_params.json"))


def params(task):
    q = LIVE[task]
    q = q.get("params", q)
    base = nj_particle.DEFAULTS if task == "hunt-particle-find" else nj_fsm.DEFAULTS
    return {**base, **{k: v for k, v in q.items() if not k.startswith("_")}}


def ours(f):
    task, a = f["task"], load16(f["file"])
    p, px = params(task), f["pix_um"] * 1e-6
    if task == "hunt-particle-find":
        img = (a / 65535.0).astype(np.float32)
        if f["phase"] == "survey":
            cs = find_particles(img, px, d_range_m=(p["survey_d_min_um"] * 1e-6, p["survey_d_max_um"] * 1e-6))
            cs = sorted(cs, key=lambda c: (c.kind != "particle", -c.size_m))
            return [dict(xy=to_stage(f, c.u, c.v), score=round(c.size_m * 1e6, 2), found=c.kind == "particle",
                         kind=c.kind) for c in cs[:8]]
        cs = find_particles(img, px, d_range_m=(p["d_min_um"] * 1e-6, p["d_max_um"] * 1e-6))
        cs = [c for c in cs if np.hypot(c.u - 511.5, c.v - 383.5) < 0.3 * 1024]
        cs.sort(key=lambda c: np.hypot(c.u - 511.5, c.v - 383.5))
        return [dict(xy=to_stage(f, c.u, c.v), score=round(float(c.score), 3), found=c.score >= p["find_min_score"],
                     kind=c.kind) for c in cs[:3]]
    r = nj_fsm._Run.__new__(nj_fsm._Run)
    r.p, r.task, r.log = p, SimpleNamespace(id=task), []
    sx, sy = (v * 1e-6 for v in f["stage_um"])
    h = r._detect_reffree(nj_fsm._to8(a), px, sx, sy)
    thr = float(p["golden_min_snr"])
    if h.snr <= 0:
        return []
    out = [dict(xy=[(sx + h.delta_stage_x_m) * 1e6, (sy + h.delta_stage_y_m) * 1e6], score=round(float(h.snr), 2),
                found=h.snr >= thr, kind="top")]
    for o in h.others[:7]:
        out.append(dict(xy=to_stage(f, o["u"], o["v"]), score=round(o["peak"], 2), found=o["peak"] >= thr,
                        kind="other"))
    return out


if __name__ == "__main__":
    limit_threads()
    run_all("ours", ours, int(sys.argv[1]) if len(sys.argv) > 1 else 16)
