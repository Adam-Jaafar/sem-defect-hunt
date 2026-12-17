"""Gold-particle hunts (particle-find, particle-size), after the organisers' public example
(github.com/daguiam/semtwin-hackathon, examples/04_solve_find_particle.py) plus what we measured:

* the first write levels the scan (srot = -rot, tilt = 0), zeroes the beam shift, sets focus from
  the prior "optimum focus = wd + focus_offset" (sandbox: -82 to -93 um), and goes to the survey;
* survey at 100x with the backscattered-electron detector: three frames (stageX 0, stageY -2/3,
  0, +2/3 of the range) cover the stage; gold is saturated, debris is bright but not round;
* candidates are checked at a verify magnification (diameter range, roundness), then zoomed in
  steps with re-centring; a short focus sweep (and optional stigmator sweep) ends at the particle;
* submit only if the particle is at least ``min_px`` across and its edge is sharp
  (diameter at 75 % / diameter at 25 % of the bright level >= ``min_edge_ratio``; the public
  example uses 0.7: 0.8-0.9 in focus, 0.55 at 0.2 mm defocus);
* particle-size reports the diameter of the 50 % level component, 2 sqrt(n / pi) pixel, as in
  the public example (the likely definition of the true value).
"""

from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from scipy import ndimage

from ..session import LabSession, RunOver
from ..tasks import TaskInfo
from . import PolicyUnsupported

FULL = 65535.0

DEFAULTS: dict[str, Any] = {
    "focus_offset_um": -87.0,
    "use_focus_prior": True,
    "survey_mag": 100.0,
    "survey_dwell": 1.0e-6,
    "survey_rows": 3,             # stageY rows at -2/3, 0, +2/3 of the range (1 row: only 0)
    "bright_frac": 0.6,           # survey threshold: bg + frac (full scale - bg)
    "d_min_um": 3.5,              # verify diameter range (public example: 4-9 um; sandbox particles 12-29 um)
    "d_max_um": 40.0,
    "survey_d_min_um": 2.5,       # survey: a 4 um sphere is only a few pixels at 100x
    "survey_d_max_um": 40.0,
    "order": "largest",           # largest first ("the large loose particle") | expect (closest to d_expect_um)
    "d_expect_um": 6.0,           # candidates closest to this size are visited first
    "min_fill": 0.5,              # survey: area / bounding box (public example)
    "max_aspect": 1.8,
    "verify_min_fill": 0.68,      # at 400x and above a sphere gives pi / 4 = 0.785 (sandbox: 0.75-0.77)
    "verify_max_fill": 0.86,      # square gold pads give 0.88-0.90
    "verify_max_aspect": 1.25,
    "max_round": 1.15,            # largest centre distance / equivalent radius: disc 1.0, square 1.25 at any angle
    "verify_mag": 400.0,
    "zoom_steps": 2,              # extra magnification steps between verify and final
    "final_px": 120.0,            # wanted particle diameter in pixels at the final magnification
    "max_candidates": 4,
    "fine_focus_points": 5,
    "fine_focus_step_um": 30.0,
    "use_reduced": True,          # reduced-area frames for the focus sweep (live server: 1/20 of the frame time)
    "rsize": 25,
    "stig_points": 3,
    "stig_step": 0.15,
    "stig_prior": False,          # set (stig_prior_x, stig_prior_y) in the first write
    "stig_prior_x": -0.27,        # sandbox, mems hunt starts reproduced: (-0.27, 0.066)
    "stig_prior_y": 0.066,
    "min_rel_bright": 0.8,        # survey: candidate mean >= bg + rel (99.9th percentile of the survey - bg)
    "verify_rel_bright": 0.7,     # zoom and verify: 50 % component mean against the same survey levels
    "fine_focus_rounds": 2,       # repeat the focus sweep around its end point when the peak is at an end
    "min_px": 20.0,
    "min_edge_ratio": 0.7,
    "measure_frames": 2,
    "size_add_um": 0.0,           # particle-size: correction of a measured diameter d (um), above size_corr_above_mag:
    "size_k_um2": 0.0,            # d + size_add_um + size_k_um2 / d. Live practice (17 Dec, sizes bracketed by repeated
    "size_corr_above_mag": 0.0,   # verdicts): the outline reads 0.25 um small at 5.5 um, 0.4 um at 4.2 um (k ~ 1.6),
                                  # within 1 % at 7-10 um (final mag <= 1150x); the engine reads -2.5 % above 1150x.
                                  # 0 mag: every measured size. Never applied to the d_expect default.
    "hunt_hv": None, "hunt_spot": None, "remeasure": "",              # particle-size: "jie" = after the answer is found, measure it again with Jie Fan's
                                  # lab/jie/size.py (BEAM hv 5500 spot 5, particle ~170 px, contrast lowered until the rim is
                                  # not white, own focus series); its value is sent when its edge checks pass, else the
                                  # first value (with the size correction). "" = off
    "remeasure_min_actions": 30,  # actions that must be left for the second measurement
    "sweep_above_mag": 0.0,       # > 0: above this final magnification run the focus and stigmator sweeps even when
                                  # the last zoom frame is sharp (live practice: final frames above 1250x read
                                  # 3-5 % small on particles of known size); 0: skip_sweeps_if_sharp alone decides
    "skip_sweeps_if_sharp": True, # the last zoom frame passes every final gate (sharpness included): answer from it,
                                  # without focus and stigmator frames (mems s11 rehearsal: 15 reduced-area frames
                                  # charged a dark box round a particle that was sharp at 2002x, and the verify
                                  # frame could no longer be measured)          # particle-size: frames averaged for the diameter
    # recognition: "fable" = lab.recog.particle (checked on sandbox frames at the hunt start settings:
    # spheres darker than gold, rim-saturated secondary-electron images, round layout features rejected
    # by the measurement) | "own" = the segmentation above, after the organisers' example
    "recog": "fable",
    "mask_atlas": "",             # recog=fable: layout mask from sandbox frames at the hunt settings,
                                  # "dir::name part;dir::name part" ({det} = survey detector), e.g.
                                  # "<01_overview>/mems_s7::hunt_{det}_m300"; empty: no mask (proxy)
    "find_min_score": 0.8,        # recog=fable: shape score of the finder at zoom
    "survey_detector": "start",   # start: keep the hunt's detector (find: bse, size: etd; the diameter
                                  # differs by 4.5-13 % between detectors at the half level) | bse | etd
    "measure_detector": "same",   # detector from the first zoom on: same (the survey's) | start | bse | etd
    # "specimen: varies": identify the specimen on the survey frame at stage (0, 0) (lab.recog.specimen)
    # and take its mask from this map (name -> mask_atlas spec); a name not in the map, "unknown" or a
    # confidence below specimen_min_conf: no mask. Empty map: mask_atlas as given.
    "specimen_masks": {},
    "specimen_min_conf": 0.5,
    "survey_points_um": "",       # "x,y;x,y" stage points of the survey in um (first one at 0,0 for the
                                  # specimen); empty: survey_rows at stage X 0
}

TASKS = {"hunt-particle-find", "hunt-particle-size"}


def corrected_size(d_m: float, mag: float, p: dict[str, Any]) -> float:
    """A measured particle-size diameter [m] with the size correction of ``p`` (see DEFAULTS)."""
    add, k = float(p.get("size_add_um", 0.0)), float(p.get("size_k_um2", 0.0))
    if (add == 0 and k == 0) or mag <= float(p.get("size_corr_above_mag", 0.0)) or d_m <= 0:
        return d_m
    d_um = d_m * 1e6
    return (d_um + add + k / d_um) * 1e-6


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _to16(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img)
    return a.astype(np.float64) * (257.0 if a.dtype == np.uint8 else 1.0)


def blobs(img16: np.ndarray, frac: float) -> list[dict[str, float]]:
    """Bright compact components of a frame: centre [px], area, fill, aspect."""
    g = ndimage.uniform_filter(img16, 3)
    bg = float(np.median(g))
    lab, n = ndimage.label(g > bg + frac * (FULL - bg))
    sat = img16 >= 0.985 * FULL
    out = []
    if n == 0:
        return out
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == i
        area = int(m.sum())
        h, w = m.shape
        ys, xs = np.nonzero(m)
        out.append({"u": float(xs.mean() + sl[1].start), "v": float(ys.mean() + sl[0].start), "area": area,
                    "saturated": float(sat[sl][m].mean()), "mean": float(img16[sl][m].mean()), "bg": bg,
                    "fill": area / float(w * h), "aspect": max(w, h) / float(min(w, h)),
                    "edge": sl[0].start < 3 or sl[1].start < 3 or sl[0].stop > img16.shape[0] - 3
                    or sl[1].stop > img16.shape[1] - 3})
    return out


def measure(img16: np.ndarray, pixel: float, radius_px: int = 60) -> dict[str, float] | None:
    """Bright blob nearest the centre: 50 % level diameter, offset from the centre, edge ratio."""
    g = ndimage.uniform_filter(img16, 3)
    h, w = g.shape
    y0, x0 = h // 2, w // 2
    r = min(radius_px, y0 - 1, x0 - 1)
    win = g[y0 - r:y0 + r, x0 - r:x0 + r]
    bg, hi = float(np.median(g)), float(np.percentile(win, 99.5))
    if hi < bg + 0.2 * FULL:
        return None
    sy, sx = np.unravel_index(np.argmax(win), win.shape)
    seed = (y0 - r + sy, x0 - r + sx)
    sizes = {}
    for frac in (0.25, 0.5, 0.75):
        lab, _ = ndimage.label(g > bg + frac * (hi - bg))
        k = lab[seed]
        if k == 0:
            return None
        m = lab == k
        sizes[frac] = m
    m = sizes[0.5]
    ys, xs = np.nonzero(m)
    n = float(m.sum())
    # count the 25 % and 75 % levels only within 1.4 radii of the 50 % component, so that a bright
    # neighbour (a gold track touching the particle) does not join the 25 % component
    yy, xx = np.ogrid[:h, :w]
    disc = (yy - ys.mean()) ** 2 + (xx - xs.mean()) ** 2 <= (1.4 * math.sqrt(n / math.pi)) ** 2
    sizes = {k: v & disc for k, v in sizes.items()}
    bh, bw = np.ptp(ys) + 1, np.ptp(xs) + 1
    return {"diameter": 2.0 * math.sqrt(n / math.pi) * pixel, "d_px": 2.0 * math.sqrt(n / math.pi),
            "du": float(xs.mean() - (w - 1) / 2.0), "dv": float(ys.mean() - (h - 1) / 2.0),
            "edge_ratio": math.sqrt(sizes[0.75].sum() / sizes[0.25].sum()),
            "mean": float(img16[m].mean()),
            "fill": n / float(bh * bw), "aspect": max(bh, bw) / float(min(bh, bw)),
            "round": (math.sqrt(float(((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2).max())) + 0.5)
            / math.sqrt(n / math.pi),
            "touches": bool(ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1)}


def _measure_fable(img16: np.ndarray, pixel: float, detector: str | None = None) -> dict[str, Any] | None:
    """lab.recog.particle in the form of ``measure`` (gates folded into ``ok``).

    With a detector: particle_size, the outline (steepest fall) diameter / 0.979 (bse) or / 0.989 (etd),
    within 1 % of the simulator particle_d on 36 in-focus engine frames (the half-level diameter of
    measure_particle reads 2-12 % low). Without: measure_particle (position only)."""
    from ..recog.particle import measure_particle, particle_size  # noqa: PLC0415

    f = (img16 / FULL).astype(np.float32)
    m = particle_size(f, pixel, detector) if detector else measure_particle(f, pixel)
    if not np.isfinite(m.value):
        return None
    h, w = img16.shape
    i = m.info
    d_px = float(i.get("diam_px", m.value / pixel))
    return {"diameter": float(m.value), "d_px": d_px,
            "du": float(i["u"]) - (w - 1) / 2.0, "dv": float(i["v"]) - (h - 1) / 2.0,
            "edge_ratio": float(i.get("sharp", 1.0)), "fill": 0.785, "aspect": 1.0, "round": 1.0,
            "mean": float("inf"), "touches": False, "ok": bool(m.ok), "reason": m.reason}


def _centre_sharpness(img16: np.ndarray, rsize: int) -> float:
    h, w = img16.shape
    bh, bw = h * rsize // 100, w * rsize // 100
    a = ndimage.uniform_filter(img16[(h - bh) // 2:(h + bh) // 2, (w - bw) // 2:(w + bw) // 2], 5)
    return float(((a[:, 2:] - a[:, :-2]) ** 2).mean() + ((a[2:] - a[:-2]) ** 2).mean())


class _Run:
    def __init__(self, s: LabSession, task: TaskInfo, p: dict[str, Any]) -> None:
        self.s, self.task, self.p = s, task, p
        self.c = dict(s.get())
        self.start_detector = self.c.get("detector")
        self.pending: dict[str, Any] = {}
        self.specimen: tuple[str, float] | None = None
        self.log: list[dict[str, Any]] = []

    def write(self, phase: str, **controls: Any) -> None:
        controls = {**self.pending, **controls}
        self.pending = {}
        self.s.phase = phase
        r = self.s.set(**controls)
        self.c.update((r or {}).get("applied") or controls)

    def frame(self, phase: str) -> tuple[np.ndarray, dict[str, Any]]:
        self.s.phase = phase
        img, ro = self.s.acquire()
        return _to16(img), ro

    def _mask_atlas(self, det: str, spec: str | None = None):
        spec = str(self.p["mask_atlas"] if spec is None else spec).strip()
        if not spec or self.p["recog"] != "fable":
            return None
        from ..recog.reference import Atlas  # noqa: PLC0415

        parts = []
        for entry in spec.split(";"):
            d, _, sub = entry.partition("::")
            sub = sub.replace("{det}", str(det))
            a = Atlas.from_dir(os.path.expanduser(d.strip()), select=lambda f, sub=sub: sub in f["file"])
            if a.tiles:
                parts.append(a)
        return Atlas.merge(*parts) if parts else None

    def _find(self, img: np.ndarray, ro: dict[str, Any], px: float, mask) -> list:
        from ..recog.particle import find_particles  # noqa: PLC0415

        p, out = self.p, []
        for c in find_particles((img / FULL).astype(np.float32), px, exclude=mask,
                                d_range_m=(p["survey_d_min_um"] * 1e-6, p["survey_d_max_um"] * 1e-6)):
            x, y = self.to_stage(ro, img, p["survey_mag"], c.u - (img.shape[1] - 1) / 2, c.v - (img.shape[0] - 1) / 2)
            out.append(({"mean": float("inf"), "bg": 0.0, "cut": c.kind != "particle"}, c.size_m, x, y))
        return out

    def meas(self, img16: np.ndarray, pixel: float) -> dict[str, Any] | None:
        if self.p["recog"] != "fable":
            return measure(img16, pixel)
        b = _measure_fable(img16, pixel, str(self.c.get("detector") or "bse")
                           if self.task.id == "hunt-particle-size" else None)
        # The finder's shape score at this magnification decides what is a particle (Fable: >= 0.8; square
        # pads score 0 at 300x and above, while measure_particle can accept them as particles)
        from ..recog.particle import find_particles  # noqa: PLC0415

        h, w = img16.shape
        cs = find_particles((img16 / FULL).astype(np.float32), pixel,
                            d_range_m=(self.p["d_min_um"] * 1e-6, self.p["d_max_um"] * 1e-6))
        cs = [c for c in cs if math.hypot(c.u - (w - 1) / 2, c.v - (h - 1) / 2) < 0.3 * w]
        c = min(cs, key=lambda c: math.hypot(c.u - (w - 1) / 2, c.v - (h - 1) / 2)) if cs else None
        if c is None or c.score < self.p["find_min_score"]:
            return None
        if self.task.id == "hunt-particle-find":
            # backscattered spheres darken towards the rim: measure_particle's ok rejects real ones at 300x
            # (sharpness 0.62-0.76, estimates disagree), so for the position the shape score suffices
            near = b is not None and math.hypot(b["du"] - (c.u - (w - 1) / 2), b["dv"] - (c.v - (h - 1) / 2)) \
                < 0.25 * c.size_m / pixel
            if not near:
                b = {"diameter": c.size_m, "d_px": c.size_m / pixel, "du": c.u - (w - 1) / 2,
                     "dv": c.v - (h - 1) / 2, "fill": 0.785, "aspect": 1.0, "round": 1.0, "mean": float("inf")}
            b.update(ok=True, touches=c.kind == "particle-cut", score=c.score,
                     edge_ratio=b.get("edge_ratio", 1.0) if b.get("ok") else 1.0)
            return b
        if b is not None and not b["ok"]:
            if b["reason"] == "touches_border":
                b["touches"] = True
            elif b["reason"] not in ("not_sharp", "too_small"):
                return None                       # not a particle (round layout feature, line end, ...)
        return b

    def _final_ok(self, b: dict[str, Any] | None) -> bool:
        p = self.p
        return not (b is None or not b.get("ok", True) or b["d_px"] < p["min_px"] or b["edge_ratio"] < p["min_edge_ratio"]
                    or b["touches"] or not (p["verify_min_fill"] <= b["fill"] <= p["verify_max_fill"])
                    or b["aspect"] > p["verify_max_aspect"] or b["round"] > p["max_round"])

    def left(self) -> int:
        return int(self.task.action_budget - self.s.actions)

    def to_stage(self, ro: dict[str, Any], img: np.ndarray, mag: float, du: float, dv: float) -> tuple[float, float]:
        px = 0.127 / mag / img.shape[1]
        st = ro.get("stage") or {}
        x = float(st.get("x", self.c["stageX"]))
        y = float(st.get("y", self.c["stageY"]))
        return x - du * px, y - dv * px

    def _identify(self, img: np.ndarray, ctl: dict[str, float], det: str):
        """Mask atlas for the specimen in this frame (None: no mask)."""
        if math.hypot(ctl["stageX"], ctl["stageY"]) > 120e-6:
            self.specimen = ("unknown", 0.0)
            return None
        from ..recog.specimen import identify_specimen  # noqa: PLC0415

        name, conf, _ = identify_specimen((img / FULL).astype(np.float32), 0.127 / self.p["survey_mag"] / img.shape[1])
        self.specimen = (str(name), float(conf))
        spec = self.p["specimen_masks"].get(name, "") if conf >= float(self.p["specimen_min_conf"]) else ""
        return self._mask_atlas(det, spec) if spec else None

    def _survey_points(self) -> list[dict[str, float]]:
        pts = str(self.p["survey_points_um"]).strip()
        if pts:
            return [{"stageX": float(a) * 1e-6, "stageY": float(b) * 1e-6}
                    for a, b in (q.split(",") for q in pts.split(";") if q.strip())]
        rows = {1: [0.0], 2: [-1 / 3, 1 / 3], 3: [-2 / 3, 0.0, 2 / 3]}[int(self.p["survey_rows"])]
        return [{"stageX": 0.0, "stageY": fy * 600e-6} for fy in rows]

    def survey(self) -> list[tuple[float, float, float]]:
        p = self.p
        first = {"srot": _wrap(-float(self.c.get("rot", 0.0))), "tilt": 0.0, "bsX": 0.0, "bsY": 0.0,
                 "mag": p["survey_mag"], "res": "1024x768", "dwell": p["survey_dwell"], "detector": "bse"}
        if p["use_focus_prior"]:
            first["focus"] = float(self.s.readouts()["stage"]["wd"]) + p["focus_offset_um"] * 1e-6
        if p["stig_prior"]:
            first.update(stigX=p["stig_prior_x"], stigY=p["stig_prior_y"])
        if p["hunt_hv"] is not None:   # practice emulation of the scored start beam (hunt-particle-size: 5500 V, spot 5)
            first["hv"] = float(p["hunt_hv"])
        if p["hunt_spot"] is not None:
            first["spot"] = int(p["hunt_spot"])
        if p["survey_detector"] == "start":
            del first["detector"]
        else:
            first["detector"] = p["survey_detector"]
        found: list[tuple[dict, float, float, float]] = []
        hi, bgs = 0.0, []
        shots = []
        det = first.get("detector", self.c.get("detector", "bse"))
        by_specimen = bool(p["specimen_masks"]) and p["recog"] == "fable"
        atlas = None if by_specimen else self._mask_atlas(det)
        for i, ctl in enumerate(self._survey_points()):
            self.write("align" if i == 0 else "survey", **({**first, **ctl} if i == 0 else ctl))
            img, ro = self.frame("survey")
            if by_specimen and i == 0:
                atlas = self._identify(img, ctl, det)
            hi = max(hi, float(np.percentile(img, 99.9)))
            bgs.append(float(np.median(ndimage.uniform_filter(img, 3))))
            px = 0.127 / p["survey_mag"] / img.shape[1]
            if p["recog"] == "fable":
                mask = None
                if atlas is not None:
                    from ..recog.reference import exclude_from_atlas  # noqa: PLC0415

                    st = ro.get("stage") or {}
                    mask = exclude_from_atlas(atlas, (float(st.get("x", ctl["stageX"])),
                                                      float(st.get("y", ctl["stageY"]))), px)
                shots.append((img, ro, px))
                found += self._find(img, ro, px, mask)
                continue
            for b in blobs(img, p["bright_frac"]):
                d = 2 * math.sqrt(b["area"] / math.pi) * px
                if b["edge"] or b["fill"] < p["min_fill"] or b["aspect"] > p["max_aspect"]:
                    continue
                if not (p["survey_d_min_um"] * 1e-6 <= d <= p["survey_d_max_um"] * 1e-6):
                    continue
                x, y = self.to_stage(ro, img, p["survey_mag"], b["u"] - (img.shape[1] - 1) / 2,
                                     b["v"] - (img.shape[0] - 1) / 2)
                found.append((b, d, x, y))
        if p["recog"] == "fable" and not found and atlas is not None:
            # the mask may hide a hunt particle where the reference seed has debris: look once more without it
            for img, ro, px in shots:
                found += self._find(img, ro, px, None)
        self.bright_min = float(np.median(bgs)) + p["verify_rel_bright"] * (hi - float(np.median(bgs)))
        # Whole particles first: a blob cut by the frame border (finder kind particle-cut, shape score 0 on
        # layout edges, e.g. 34 um on asic s7) is re-imaged whole by an overlapping survey frame if it is real
        found.sort(key=lambda e: bool(e[0].get("cut", False)))
        cands: list[tuple[float, float, float]] = []
        cut: list[bool] = []
        for b, d, x, y in found:
            if b["mean"] < b["bg"] + p["min_rel_bright"] * (hi - b["bg"]):
                continue
            if all(math.hypot(x - cx, y - cy) > 20e-6 for _, cx, cy in cands):
                cands.append((d, x, y))
                cut.append(bool(b.get("cut", False)))
        if p["order"] == "largest":
            key = lambda i: (cut[i], -cands[i][0])  # noqa: E731
        else:
            key = lambda i: (cut[i], abs(math.log(cands[i][0] / (p["d_expect_um"] * 1e-6))))  # noqa: E731
        cands = [cands[i] for i in sorted(range(len(cands)), key=key)]
        return cands[: int(p["max_candidates"])]

    def sweep(self, key: str, centre: float, step: float, n: int, phase: str) -> tuple[float, bool]:
        p = self.p
        ks = np.arange(n) - (n - 1) / 2.0
        q = []
        for j, k in enumerate(ks):
            extra = {"reduced": True, "rsize": int(p["rsize"])} if (p["use_reduced"] and j == 0) else {}
            self.write(phase, **{key: centre + k * step}, **extra)
            img, _ = self.frame(phase)
            q.append(_centre_sharpness(img, int(p["rsize"])))
        i = int(np.argmax(q))
        best = centre + ks[i] * step
        if 0 < i < n - 1:
            den = q[i - 1] - 2 * q[i] + q[i + 1]
            if den < 0:
                best += 0.5 * step * (q[i - 1] - q[i + 1]) / den
        if p["use_reduced"]:
            self.pending["reduced"] = False
        return float(best), i in (0, n - 1)

    def _remeasure_jie(self, x: float, y: float, first: float) -> float | None:
        """Jie Fan's second measurement (lab/jie/size.py) at the particle; its value if its checks pass, else None."""
        if self.left() < int(self.p["remeasure_min_actions"]):
            self.log.append({"remeasure": "skipped", "left": self.left()})
            return None
        from ..jie import size as jsize  # noqa: PLC0415

        self.s.phase = "remeasure"
        try:
            r = jsize.measure(self.s, float(x), float(y), float(first), None)
        except RunOver:
            raise
        except Exception as exc:  # noqa: BLE001  (the first value stays)
            self.log.append({"remeasure": "error", "why": f"{type(exc).__name__}: {exc}"[:160]})
            return None
        b = r.get("bse") or {}
        self.log.append({"remeasure": "ok" if r.get("ok") else "not good", "first_um": round(first * 1e6, 3),
                         "again_um": round(float(b.get("value", float("nan"))) * 1e6, 3), "mag": round(float(r.get("mag", 0))),
                         "focused": bool(r.get("focused")), "clipped": b.get("clipped"), "contrast": b.get("contrast"),
                         "edge_rays": b.get("edge_rays"), "edge_spread": b.get("edge_spread"), "why": b.get("why")})
        return float(r["value"]) if r.get("ok") and np.isfinite(r.get("value", float("nan"))) else None

    def focus_and_verify(self, b: dict[str, Any], img: np.ndarray, ro: dict[str, Any], mag: float):
        """Centre the particle, focus and stigmator brackets, one verify frame; returns its measurement."""
        p = self.p
        x, y = self.to_stage(ro, img, mag, b["du"], b["dv"])
        self.pending.update(stageX=x, stageY=y)
        if int(p["fine_focus_points"]) >= 3:
            f = float(self.c["focus"])
            for _ in range(max(1, int(p["fine_focus_rounds"]))):
                f, at_end = self.sweep("focus", f, p["fine_focus_step_um"] * 1e-6, int(p["fine_focus_points"]),
                                       "focus")
                if not at_end or self.left() < 8 + int(p["fine_focus_points"]) + 2 * int(p["stig_points"]):
                    break
            self.pending["focus"] = f
        if int(p["stig_points"]) >= 3:
            for key in ("stigX", "stigY"):
                self.pending[key] = float(np.clip(self.sweep(key, float(self.c.get(key, 0.0)), p["stig_step"],
                                                             int(p["stig_points"]), "stig")[0], -1, 1))
        self.write("verify")
        img, ro = self.frame("verify")
        b = self.meas(img, 0.127 / mag / img.shape[1])
        self.log.append({"verify_mag": round(mag), "d_um": None if b is None else round(float(b["diameter"]) * 1e6, 2),
                         "sharp": None if b is None else round(float(b["edge_ratio"]), 3), "ok": self._final_ok(b)})
        return b, img, ro

    def run(self) -> None:
        p, s = self.p, self.s
        if self.task.id not in TASKS:
            raise PolicyUnsupported(self.task.id)
        cands = self.survey()
        self.log.append({"specimen": self.specimen, "candidates_um": [[round(d * 1e6, 2), round(x * 1e6, 1), round(y * 1e6, 1)]
                                                                      for d, x, y in cands]})
        fallback = None   # (x, y, mag, diameter) of the best view that failed a gate
        md = str(p["measure_detector"])
        if md != "same":
            want = self.start_detector if md == "start" else md
            if want and want != self.c.get("detector"):
                self.pending["detector"] = want
        for d0, x, y in cands:
            if self.left() < 6 + int(p["fine_focus_points"]) + 2 * int(p["stig_points"]):
                break
            self.write("zoom", stageX=x, stageY=y, mag=p["verify_mag"])
            img, ro = self.frame("zoom")
            b = self.meas(img, 0.127 / p["verify_mag"] / img.shape[1])
            self.log.append({"zoom_at_um": [round(x * 1e6, 1), round(y * 1e6, 1)],
                             "meas": None if b is None else {"d_um": round(float(b["diameter"]) * 1e6, 2),
                                                             **{k: (round(float(v), 4) if isinstance(v, (int, float)) else v)
                                                                for k, v in b.items() if k in ("fill", "ok", "reason", "score")}}})
            if (b is None or b["touches"] or not (p["verify_min_fill"] <= b["fill"] <= p["verify_max_fill"])
                    or b["aspect"] > p["verify_max_aspect"] or b["round"] > p["max_round"]
                    or b["mean"] < self.bright_min
                    or not (p["d_min_um"] * 1e-6 <= b["diameter"] <= p["d_max_um"] * 1e-6)):
                continue
            d = b["diameter"]
            final_mag = float(np.clip(p["final_px"] * 0.127 / (img.shape[1] * d), p["verify_mag"], 100000.0))
            mags = np.geomspace(p["verify_mag"], final_mag, int(p["zoom_steps"]) + 2)[1:]
            mag = p["verify_mag"]
            lost = False
            for m in mags:
                x, y = self.to_stage(ro, img, mag, b["du"], b["dv"])
                self.write("zoom", stageX=x, stageY=y, mag=float(m))
                mag = float(m)
                img, ro = self.frame("zoom")
                b = self.meas(img, 0.127 / mag / img.shape[1])
                if b is None:
                    lost = True
                    break
            if lost:
                continue
            mine = fallback is None and not b["touches"]     # the fallback is this candidate's best view
            if mine:
                fx, fy = self.to_stage(ro, img, mag, b["du"], b["dv"])
                fallback = (fx, fy, mag, b["diameter"])
            sharp_now = (bool(p["skip_sweeps_if_sharp"]) and self._final_ok(b)
                         and not (float(p["sweep_above_mag"]) > 0 and mag > float(p["sweep_above_mag"])))
            self.log.append({"final_mag": round(mag), "d_um": round(float(b["diameter"]) * 1e6, 2),
                             "d_px": round(float(b["d_px"]), 1), "sharp": round(float(b["edge_ratio"]), 3),
                             "ok": bool(b.get("ok", True)), "answer_here": sharp_now})
            if not sharp_now:
                b, img, ro = self.focus_and_verify(b, img, ro, mag)
                if mine and b is not None and not b["touches"] and self._final_ok(b):
                    # only a verify frame that passes the final gates replaces the zoom-frame size (ENGINE
                    # metalens 76019: a ruined verify frame, 0.63 um, replaced a right 5.27 um and was answered)
                    fx, fy = self.to_stage(ro, img, mag, b["du"], b["dv"])
                    fallback = (fx, fy, mag, b["diameter"])
                if not self._final_ok(b):
                    continue
            x, y = self.to_stage(ro, img, mag, b["du"], b["dv"])
            if self.task.id == "hunt-particle-find":
                if math.hypot(b["du"], b["dv"]) * 0.127 / mag / img.shape[1] > 0.25 * self.task.tolerance:
                    self.write("verify", stageX=x, stageY=y)
                    self.frame("verify")
                s.phase = "submit"
                s.submit(x=x, y=y)
                return
            ds = [b["diameter"]]
            for _ in range(max(0, int(p["measure_frames"]) - 1)):
                img, _ = self.frame("measure")
                bb = self.meas(img, 0.127 / mag / img.shape[1])
                if bb is not None:
                    ds.append(bb["diameter"])
            s.phase = "submit"
            d_ans = float(np.median(ds))
            if str(p["remeasure"]) == "jie" and self.task.id == "hunt-particle-size":
                d_re = self._remeasure_jie(x, y, d_ans)
                if d_re is not None:
                    s.phase = "submit"
                    s.submit(value=d_re)
                    return
            d_cor = corrected_size(d_ans, mag, p)
            if d_cor != d_ans:
                self.log.append({"size_corrected_um": [round(d_ans * 1e6, 3), round(d_cor * 1e6, 3)], "mag": round(mag)})
            s.submit(value=d_cor)
            return
        # Nothing passed the gates. A wrong answer scores 0 like no answer and the only attempt is used
        # either way, so submit the best guess: the first view that measured a blob, else the largest
        # survey candidate (for a position, it must be in view at submission: one write moves there).
        if s.status != "running":
            return
        if fallback is None and cands:
            d0, x, y = cands[0]
            # survey-only size: no zoom frame measured it, and a 150x blob size is no particle size (soimems s11:
            # 12.3 um layout feature); the middle of the expected range has a better chance (engine: 5-10 um)
            if self.task.id == "hunt-particle-size":
                d0 = p["d_expect_um"] * 1e-6
                self.log.append({"fallback": "d_expect", "d_um": p["d_expect_um"]})
            fallback = (x, y, p["verify_mag"], d0)
        if fallback is None:
            return
        fx, fy, fmag, fd = fallback
        s.phase = "submit"
        if self.task.id == "hunt-particle-find":
            if self.left() < 2:
                return
            amag = fmag
            if fd and float(fd) > 0:   # smoke test 17:03: right place at 400x, "target too small in the image"
                amag = float(np.clip(p["final_px"] * 0.127 / (1024 * float(fd)), fmag, 100000.0))
            self.write("verify", stageX=fx, stageY=fy, mag=amag)
            self.frame("verify")
            self.log.append({"fallback_answer_mag": round(amag)})
            s.phase = "submit"
            s.submit(x=fx, y=fy)
        else:
            measured = not any(isinstance(e, dict) and e.get("fallback") == "d_expect" for e in self.log)
            d_cor = corrected_size(float(fd), fmag, p) if measured else float(fd)
            if d_cor != float(fd):
                self.log.append({"size_corrected_um": [round(float(fd) * 1e6, 3), round(d_cor * 1e6, 3)], "mag": round(fmag),
                                 "path": "fallback"})
            s.submit(value=d_cor)


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown nj_particle parameters {sorted(unknown)}")
    r = _Run(session, task, {**DEFAULTS, **(params or {})})
    session.policy_log = r.log          # specimen, candidates and checks, saved by the rehearsal
    try:
        r.run()
    except RunOver:
        raise
