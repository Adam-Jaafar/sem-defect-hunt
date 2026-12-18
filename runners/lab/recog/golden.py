"""Drop-in survey detector for the state-machine policy: comparison with defect-free reference frames.

Same call shape as ``sem_defect_hunt.detector.DefectDetector.detect`` plus the stage position of the frame:

    det = GoldenDetector(Atlas.merge(Atlas.from_dir(dir_seed_a, sel), Atlas.from_dir(dir_seed_b, sel)))
    hit, residual = det.detect(img, mag=mag, stage_x=x, stage_y=y)
    hit.snr, hit.delta_stage_x_m, hit.delta_stage_y_m, hit.method

``hit.snr`` is the peak of the residual in standard deviations of the residual noise, calibrated on the
frame itself (0 when nothing is outside the reference, or when there is no usable reference: see
``hit.method``).

Conditions, all measured on real frames:
* levelled scan (srot = -rot, tilt = 0), detector and accelerating voltage of the reference; gain and offset
  (contrast, brightness) are fitted;
* same magnification as the reference: a reference 2 to 3 times coarser gives many false candidates (edge
  highlights and material contrast change with magnification). Survey at ``atlas.positions()``;
* reference and live frame must be different frames: the simulator returns the identical frame, noise
  included, for the identical state, so a sandbox frame compared with itself proves nothing;
* at 1 us dwell a bright object needs about 5 pixels and a dark one about 10 to be found.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .core import CENTRE_U, CENTRE_V, WIDTH, stage_delta
from .reference import Atlas, Diff, combine_diffs, diff_candidates, golden_diff, line_candidates, matched_candidates


@dataclass
class GoldenHit:
    u: float
    v: float
    score: float
    snr: float
    method: str                    # "golden_diff", "no_reference", "registration_failed", "nothing_found"
    pitch_px: int | None
    delta_stage_x_m: float
    delta_stage_y_m: float
    approx_span_px: float
    sign: str = ""                 # "brighter" or "darker" than the reference
    corr: float = 0.0              # registration quality (normalised edge correlation)
    shift_m: tuple[float, float] = (0.0, 0.0)   # live frame minus reference: error of the assumed stage position
    n_refs: int = 0
    # Per axis (image X, image Y): is the registration shift determined by the pattern, and uniquely? Lines
    # along Y leave Y free (the shift is then set to 0); a periodic pattern leaves it known modulo its pitch
    # (the maximum nearest to zero is taken). The shift is the displacement of the layout against the atlas;
    # the stage position that centres a candidate follows from the live frame alone (delta_stage_*), so the
    # shift is not a correction of the answer.
    shift_ok: tuple[bool, bool] = (False, False)
    shift_conf: tuple[float, float] = (0.0, 0.0)    # relative drop of the correlation 3 px off the peak
    shift_alias: tuple[float, float] = (0.0, 0.0)   # strongest other correlation maximum / peak, per axis
    others: list[dict[str, Any]] = field(default_factory=list)   # further candidates, strongest first


class GoldenDetector:
    def __init__(self, atlas: Atlas, sign: str = "both", size_m: float = 1.0e-6, thresh: float = 4.5,
                 min_corr: float = 0.25, tol_m: float = 0.0, max_ratio: float = 1.3, match_blur: bool = False,
                 max_shift_m: float = 12e-6, min_px: int = 6, shape: str = "compact",
                 line_width_m: tuple[float, float] = (0.1e-6, 1.0e-6), line_min_length_m: float = 2.0e-6,
                 k_matched: float | None = 7.0) -> None:
        """``sign``: "pos" (target brighter than the defect-free layout: particle, bridge), "neg" (darker:
        crack, break, missing material) or "both". ``size_m``: expected target extent (sets the smoothing of
        the residual). ``tol_m``: extra position tolerance of the comparison, on top of 2 live pixels and one
        reference pixel. ``max_shift_m``: largest stage position error the registration may correct."""
        self.atlas, self.sign, self.size_m, self.thresh = atlas, sign, size_m, thresh
        self.min_corr, self.tol_m, self.max_ratio, self.match_blur = min_corr, tol_m, max_ratio, match_blur
        self.max_shift_m, self.min_px = max_shift_m, min_px
        # shape "line": thin lines (crack in a pad) by a ridge filter on the residual; then ``snr`` is the ridge
        # response in standard deviations and (u, v) is the middle of the line. ``sign`` "both" is not allowed.
        self.shape, self.line_width_m, self.line_min_length_m = shape, line_width_m, line_min_length_m
        self.k_matched = k_matched     # matched-filter threshold [standard deviations of its response]; None = off
        self.last: Diff | None = None

    def _none(self, method: str, corr: float = 0.0, n: int = 0) -> GoldenHit:
        return GoldenHit(CENTRE_U, CENTRE_V, 0.0, 0.0, method, None, 0.0, 0.0, 0.0, corr=corr, n_refs=n)

    def detect(self, frame: np.ndarray, mag: float, stage_x: float, stage_y: float, srot_rad: float = 0.0,
               pixel_m: float | None = None) -> tuple[GoldenHit, np.ndarray | None]:
        px = pixel_m or 0.127 / float(mag) / WIDTH
        refs = self.atlas.render_groups(stage_x, stage_y, px, self.max_ratio)
        if not refs:
            return self._none("no_reference"), None
        diffs = []
        for ref, valid, tile in refs:
            ratio = tile.pixel / px
            tol = int(np.ceil(max(2.0, ratio) + self.tol_m / px))
            d = golden_diff(frame, ref, valid, tol_px=tol, max_shift=min(250.0, self.max_shift_m / px),
                            edge_sigma=max(1.5, 0.6 * ratio), match_blur=self.match_blur)
            if d.corr >= self.min_corr:
                diffs.append(d)
        if not diffs:
            return self._none("registration_failed", n=len(refs)), None
        d = combine_diffs(diffs)
        self.last = d
        res = np.maximum(d.pos, d.neg) if self.sign == "both" else d.pos if self.sign == "pos" else d.neg
        if self.shape == "line":
            sg = "pos" if self.sign == "pos" else "neg"
            cands = line_candidates(d, px, sg, self.line_width_m, self.line_min_length_m, k_sigma=max(self.thresh, 5.0))
            for c in cands:
                c["sign"] = "brighter" if sg == "pos" else "darker"
        else:
            cands = diff_candidates(d, px, self.sign, size_m=self.size_m, thresh=self.thresh, min_px=self.min_px)
            for c in cands:
                iv, iu = int(round(c["v"])), int(round(c["u"]))
                c["sign"] = "brighter" if d.pos[iv, iu] >= d.neg[iv, iu] else "darker"
                c["by"] = "envelope"
            # matched filter in the uniform areas: finds smaller objects; add what the envelope test missed
            near = max(4.0, self.size_m / px)
            for sg in ((("pos", "neg") if self.sign == "both" else (self.sign,)) if self.k_matched else ()):
                for c in matched_candidates(d, px, sg, self.size_m, self.k_matched):
                    if all((c["u"] - e["u"]) ** 2 + (c["v"] - e["v"]) ** 2 > near ** 2 for e in cands):
                        c["sign"], c["by"] = ("brighter" if sg == "pos" else "darker"), "matched"
                        cands.append(c)
        rg = d.reg or {}
        extra = {"shift_ok": (bool(rg.get("ok_u", False)), bool(rg.get("ok_v", False))),
                 "shift_conf": (float(rg.get("kappa_u", 0.0)), float(rg.get("kappa_v", 0.0))),
                 "shift_alias": (float(rg.get("alias_u", 0.0)), float(rg.get("alias_v", 0.0)))}
        if not cands:
            h = self._none("nothing_found", d.corr, len(diffs))
            h.shift_m = (d.shift[0] * px, d.shift[1] * px)
            h.shift_ok, h.shift_conf, h.shift_alias = extra["shift_ok"], extra["shift_conf"], extra["shift_alias"]
            return h, res
        for c in cands:
            c["dx_m"], c["dy_m"] = stage_delta(c["u"], c["v"], px)
        b = cands[0]
        return GoldenHit(b["u"], b["v"], b["sum"], b["peak"], "golden_diff", None, b["dx_m"], b["dy_m"],
                         float(np.sqrt(b["n"])), b["sign"], d.corr, (d.shift[0] * px, d.shift[1] * px), len(diffs),
                         extra["shift_ok"], extra["shift_conf"], extra["shift_alias"], cands[1:8]), res
