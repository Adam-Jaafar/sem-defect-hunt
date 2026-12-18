"""One entry point per question: where is the target in this frame, and what is its size.

    find_target(frame, pixel_m, task_id, atlas=None, stage_xy=None) -> list[Candidate]   (best first)
    measure(frame, pixel_m, task_id, centre=None, tilt=0.0)        -> Measurement
    identify_specimen(frame, pixel_m)                              -> (name, confidence, info)   (specimen.py)

``task_id`` is the challenge id ("hunt-particle-find", ...). The particle tasks need no reference. Four
locate tasks have a detector that uses the regularity of their own region and needs no reference either
(backscattered electron frames, levelled scan): the two asic wire tasks (grating.py), the comb gaps
(gap.py) and the gold pads (pad.py). With an ``Atlas`` of defect-free frames of the same place and settings
and the stage position, the frame is compared with the atlas instead. The two metalens patch tasks search
the lens disc for a square of another grey level (lens.py); that needs a frame which holds the whole lens.
"""

from __future__ import annotations

import math

import numpy as np

from .core import Candidate, Measurement, stage_delta
from .golden import GoldenDetector
from .particle import find_particles, measure_particle
from .reference import Atlas, exclude_from_atlas  # noqa: F401  (exclude_from_atlas: layout mask for find_particles)
from .specimen import identify_specimen  # noqa: F401  (which specimen is in view; the particle hunts do not say)

# What the target looks like against the defect-free layout, per task.
#   sign: "pos" brighter, "neg" darker; size_m: expected extent; detector: where the contrast is expected.
#   Values for the tasks without real frames are first choices, to be confirmed on sandbox data.
TASKS: dict[str, dict] = {
    "hunt-particle-find":  {"kind": "particle", "detector": "bse"},
    "hunt-particle-size":  {"kind": "particle", "detector": "bse"},
    "hunt-gap-particle":   {"kind": "golden", "sign": "pos", "shape": "compact", "size_m": 0.6e-6, "detector": "bse",
                            "own": "gap"},
    # asic wires: without an atlas the frame is compared with itself along the wires (grating.py); measured
    # on backscattered electron frames, where the wires are smooth and nothing saturates at hunt settings
    "hunt-track-short":    {"kind": "golden", "sign": "pos", "shape": "compact", "size_m": 1.0e-6, "detector": "bse",
                            "grating": "bridge"},
    "hunt-track-crack":    {"kind": "golden", "sign": "neg", "shape": "compact", "size_m": 1.0e-6, "detector": "bse",
                            "grating": "break"},
    "hunt-pad-crack":      {"kind": "golden", "sign": "neg", "shape": "line", "size_m": 0.5e-6, "detector": "bse",
                            "own": "pad"},
    # metalens: a square of another grey level inside the lens disc, found against the median of its radius
    "hunt-patch-etched":   {"kind": "golden", "sign": "both", "shape": "compact", "size_m": 6.0e-6, "detector": "etd",
                            "own": "lens"},
    "hunt-patch-unetched": {"kind": "golden", "sign": "both", "shape": "compact", "size_m": 6.0e-6, "detector": "etd",
                            "own": "lens"},
    "hunt-cone-angle":     {"kind": "none", "detector": "etd"},
}


def find_target(frame: np.ndarray, pixel_m: float, task_id: str, atlas: Atlas | None = None,
                stage_xy: tuple[float, float] | None = None, **kw) -> list[Candidate]:
    cfg = TASKS[task_id]
    if cfg["kind"] == "particle":
        c = find_particles(frame, pixel_m, **kw)
        # largest good sphere first: the brief asks for "the large loose particle"
        return sorted((q for q in c if q.kind == "particle"), key=lambda q: -(q.size_m * (q.score > 0.5)))
    if cfg.get("grating") and (atlas is None or stage_xy is None):
        from .grating import grating_candidates

        kw.setdefault("k_sigma", 8.0)
        return grating_candidates(frame, pixel_m, cfg["grating"], **kw)
    if cfg.get("own") == "gap" and (atlas is None or stage_xy is None):
        from .gap import gap_candidates

        return gap_candidates(frame, pixel_m, **kw)
    if cfg.get("own") == "pad" and (atlas is None or stage_xy is None):
        from .pad import find_pad_crack

        return find_pad_crack(frame, pixel_m, **kw)
    if cfg.get("own") == "lens" and (atlas is None or stage_xy is None):
        from .lens import lens_patch_candidates

        return lens_patch_candidates(frame, pixel_m, **kw)
    if cfg["kind"] != "golden" or atlas is None or stage_xy is None:
        return []
    det = GoldenDetector(atlas, sign=cfg["sign"], shape=cfg["shape"], size_m=cfg["size_m"], **kw)
    hit, _ = det.detect(frame, mag=0.127 / pixel_m / 1024, stage_x=stage_xy[0], stage_y=stage_xy[1], pixel_m=pixel_m)
    if hit.method != "golden_diff":
        return []
    out = [Candidate(hit.u, hit.v, hit.delta_stage_x_m, hit.delta_stage_y_m, hit.approx_span_px * pixel_m,
                     1.0 - math.exp(-hit.snr / 8.0), hit.sign, {"snr": hit.snr, "corr": hit.corr, "n_refs": hit.n_refs})]
    for o in hit.others:
        dx, dy = stage_delta(o["u"], o["v"], pixel_m)
        out.append(Candidate(o["u"], o["v"], dx, dy, math.sqrt(o["n"]) * pixel_m, 1.0 - math.exp(-o["peak"] / 8.0),
                             o.get("sign", ""), {"snr": o["peak"], "by": o.get("by", "")}))
    return out


def measure(frame: np.ndarray, pixel_m: float, task_id: str, centre: tuple[float, float] | None = None,
            tilt: float = 0.0, height_m: float = 0.6e-6, **kw) -> Measurement:
    """particle tasks: diameter [m] (hunt-particle-size: particle_size, pass detector=) (info has the centre and the stage step); hunt-patch-unetched: side [m];
    hunt-cone-angle: sidewall angle [rad] of the pillar at ``centre`` (default image centre), from the tilted
    outline when ``tilt`` > 0.1 rad and from the top-down sidewall ring otherwise."""
    if task_id == "hunt-particle-size":
        from .particle import particle_size

        return particle_size(frame, pixel_m, kw.pop("detector", "bse"), centre, **kw)
    if task_id == "hunt-particle-find":
        return measure_particle(frame, pixel_m, centre, **kw)
    if task_id in ("hunt-patch-unetched", "hunt-patch-etched"):
        from .square import measure_square

        return measure_square(frame, pixel_m, centre, **kw)
    if task_id == "hunt-cone-angle":
        from .cone import halfwidth_fit, radial_profile, ring_width, row_halfwidths

        a = np.asarray(frame)
        cu, cv = centre or (a.shape[1] / 2.0, a.shape[0] / 2.0)
        half = int(kw.pop("half_window", min(a.shape) // 2 - 4))
        if abs(tilt) > 0.1:
            y0, x0 = int(max(0, cv - half)), int(max(0, cu - half))
            crop = a[y0: int(cv + half), x0: int(cu + half)]
            rows, hw, _ = row_halfwidths(crop, cu - x0, cv - y0, min(crop.shape) // 2 - 2)
            return halfwidth_fit(rows, hw, pixel_m, abs(tilt), height_m)
        m = measure_particle(frame, pixel_m, (cu, cv), search_px=20, min_diam_px=5, min_sharp=0.0, max_disagreement=1.0)
        u0, v0 = m.info.get("u", cu), m.info.get("v", cv)
        r, p = radial_profile(a, u0, v0, min(half, 0.9 * m.info.get("diam_px", half)) + 6)
        return ring_width(r, p, pixel_m, height_m)
    return Measurement(float("nan"), 1.0, False, "no_measurement_for_task")
