"""Explicit, parameterised state machine for the locate (and particle-size) hunts.

States: ALIGN -> SURVEY -> CANDIDATE -> ZOOM -> VERIFY -> (MEASURE) -> SUBMIT_READY, with
NEXT_REGION / NEXT_CANDIDATE back edges and GIVE_UP (no answer: a wrong answer scores 0 and
uses the only attempt).

Action economy (only writes are actions; frames and reads are free, but cost wall time):
* ALIGN is folded into the first write: level the scan (srot = -rot, tilt = 0), zero the beam
  shift, focus from the prior "optimum focus = wd + focus_offset", optional stigmator prior,
  survey magnification / resolution / dwell, detector, and the first survey tile.
* Each later survey tile is one write. Zooming to a candidate is one write (stage + mag + res).
* Fine focus at the verify magnification is a bracket of ``fine_focus_points`` writes; the best
  focus is folded into the next write (recentring), so it costs no extra action.

Every threshold is a parameter (``DEFAULTS``) for the Bayesian search in ``lab.tune``.
Time awareness: optional refinement steps run only while their expected gain is larger than
their time cost, expressed by thresholds the search tunes against the official score
(which discounts by exp(-t / 900)).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy import ndimage

from ..session import LabSession, RunOver
from ..tasks import TaskInfo
from . import PolicyUnsupported

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

DEFAULTS: dict[str, Any] = {
    # ALIGN
    "focus_offset_um": -85.0,      # prior: optimum focus - wd (sandbox mems: -85 um)
    "use_focus_prior": True,
    "stig_prior": False,           # set stigX/Y to (stig_prior_x, stig_prior_y) in the first write
    "stig_prior_x": 0.0,
    "stig_prior_y": 0.0,
    "detector": "auto",            # auto: bse for particles, etd otherwise
    # SURVEY
    "survey_mag": 420.0,
    "survey_res": "1024x768",
    "survey_dwell": 0.5e-6,
    "tile_overlap": 0.12,
    "search_half_um": 450.0,       # half size of the searched square around the origin
    "search_origin": "start",      # start | centre
    "region_um": None,             # "x0,x1,y0,y1": survey only this box (the region the brief names)
    "max_tiles": 40,
    # CANDIDATE
    "min_snr": 4.0,                # keep a survey candidate above this
    "fallback_top": True,          # if none passes min_snr, still try the best survey candidates
    "early_stop_snr": 9.0,         # stop surveying at once above this
    "top_k": 3,
    # ZOOM / VERIFY
    "target_px": 45.0,             # wanted target diameter in pixels at the verify magnification
    "expected_diam_um": None,      # None: from the task (see EXPECTED_DIAM_UM)
    "mid_zoom": True,              # intermediate magnification step before the verify magnification
    "min_zoom_ratio": 2.0,         # verify magnification at least this times the survey magnification
    "verify_res": "1024x768",
    "verify_dwell": 1.0e-6,
    "verify_snr": 4.0,             # the zoomed frame must show the candidate above this
    "center_iters": 2,
    "center_tol_frac": 0.15,       # recentre while the offset exceeds this fraction of the tolerance
    # focus at the verify magnification
    "fine_focus_points": 5,
    "fine_focus_step_um": 60.0,
    "fine_focus_rounds": 1,
    "second_round_shrink": 0.4,
    "sharp_measure": "mean2",      # mean2 | var (gain-independent; with charging use var and min_sharp_ratio 1.05)
    "min_sharp_ratio": 1.15,       # best / worst sharpness of the bracket; below: no clear peak
    # stigmator at the verify magnification: bracket stigX then stigY (0 points: skip)
    "stig_points": 3,
    "stig_once": False,            # scan the stigmator for the first candidate only and reuse it for the next ones:
                                   # astigmatism is a column property (Mengkun, sandbox 16 Dec: optimum within
                                   # +-0.003 over +-200 um of stage, at 2k, 5k and 10k, on cpu and mems)
    "stig_step": 0.15,
    # golden reference: compare each frame with defect-free frames of the same place (lab.recog.golden)
    "detect_mode": "adam",         # adam: DefectDetector on the frame alone | golden: difference to the atlas
    "atlas": "proxy",              # proxy: rendered from the lab environment | a directory list "dir1,dir2"
    "atlas_select": "hunt_etd",    # live atlas: frame names (after the number) starting with this
    "atlas_mags": "1,4,16",        # proxy atlas levels, as multiples of the survey magnification
    "golden_sign": "both",         # pos: brighter than the layout | neg: darker | both
    "golden_size_um": None,        # residual smoothing scale; None: from EXPECTED_DIAM_UM
    "golden_thresh": 5.0,          # residual peak in noise standard deviations
    "golden_fallback": False,      # no reference or failed registration: use DefectDetector instead
    "golden_match_blur": True,     # before the fine focus: blur the reference to the live frame
    "pre_focus_away_um": "",       # "dx,dy": run the pre_focus bracket on this field beside the first tile, then
                                   # move to the tile (asic charges on every re-exposure: request 04, 2026-12-15)
    "pre_focus": True,             # focus bracket on the first survey tile, before any detection: the atlas is
                                   # focused, and a defocused survey both blurs and displaces the frame (proxy,
                                   # focus prior spread -200..+50 um: 33-42% without, 67-75% with; with the
                                   # spread measured on mems, -93..-82 um, 92-96% either way)
    "golden_min_snr": 8.0,         # survey candidate: residual peak in noise standard deviations
    "golden_confirm": False,       # a second frame of the same tile must show it again (useless live:
                                   # the simulator returns the same frame, noise included, for the same state)
    "golden_confirm_px": 3.0,      # within this many pixels
    "golden_use_shift": False,     # keep off: the answer follows from the commanded position and the pixel
                                   # offset; the registration offset is a 0.2 % pixel/stage scale mismatch
    "golden_k_matched": "auto",    # matched-filter threshold: auto = 7, off (None) on periodic track arrays
    "golden_recentre": True,       # zoom in steps; find the survey candidate in each zoomed frame (survey frame
                                   # as reference, lab.recog.reference.locate_in_zoom) and re-centre on it
    "zoom_step_max": 3.0,          # largest magnification ratio per zoom step (tested on real frames: 3-3.3)
    "hunt_contrast": 60.0,         # golden: first write sets the contrast and brightness of the atlas
    "hunt_brightness": 11.0,
    "auto_level_steps": 0,         # first survey frame: contrast / brightness by a fixed rule, at most this many
                                   # writes (Olivia's rule; metalens, where 60 / 11 saturates the chip)
    "hunt_hv": None,               # first write: accelerating voltage [V] and spot, before the stage reaches the
    "hunt_spot": None,             # region. asic: 5500 / 5 (the track starts, 3-3.5 kV spot 7, charge the
                                   # insulator within one frame: scan_mark 2026-12-15)
    # grating mode (track arrays, no atlas): each wire or gap against its own mean along the wire
    # (lab.recog.grating); survey candidates still need golden_min_snr, weaker ones are kept as a last guess
    "grating_k_sigma": 5.0,        # reffree: candidates above this are returned (defect-free real frames:
                                   # wires 5.2-6.8, pads 5.3, gaps 6.2-7.7); golden_min_snr is the survey threshold
    "candidate_boxes_um": None,    # "x0,x1,y0,y1;...": a candidate outside every box is only a last guess
                                   # (soimems gap-particle: the two comb boxes; etch holes of the proof mass)
    "survey_points_um": None,
    "survey2_mag": None,           # second pass when the first finds nothing above golden_min_snr: this
    "survey2_points_um": None,     # magnification and these points (gap-particle: 0.45 um grains are found in
                                   # half the cases at 1650x, 0.3 um in all at 2500x; Fable)      # "x,y;x,y;...": survey exactly these stage positions, in this order
    "focus_away_fields": 0.0,
    "blob_k_sigma": 0.0,           # reffree: > 0 adds bright compact blobs of expected_diam_um above this robust z
                                   # (difference of Gaussians); z = blob_k_sigma counts as golden_min_snr
                                   # (track-short live r3: the short z 36-82, bar edges and wires at most 17)
    "strong_keep_snr": 0.0,        # confirm: a candidate this strong in the survey is answered even when the zoom does not
                                   # see it again (live gap-particle 2304: lost at 3918x by blur, then a weak one answered);
                                   # the stage goes back onto it at the verify magnification first
    "box_keep_snr": 0.0,           # a candidate this strong is boxed without box_x_margin_um (live 2330: snr 24.6 at
                                   # 0.4-0.9 um inside the margin of the overview box, demoted, a weak one answered)
    "relocate_min_ncc": 0.0,       # verify relocate: below this match the zoom position is kept (live: ncc 0.03-0.05)
    "stig_shift_probe_d": 0.0,     # confirm: > 0 probes the stigmator de-centring before the answer: one frame with
                                   # stigX+d, stigY+d against one at the present stig; the target's displacement per
                                   # stig unit extrapolates the answer to stig 0 (col_align3 leaves |stig| 0.3-0.6;
                                   # live track-crack: centred, sharp breaks judged "not at the target"); 2 writes
    "box_x_margin_um": 0.0,        # candidates this close to the x ends of a candidate box are dropped (gap-particle:
                                   # comb finger ends, s731 rehearsal false hit 12.3 at 5 um inside the box edge)
    "focus_walk_fields": 0.0,      # > 0: every frame of a focus or stigmator bracket on a fresh field, this many
                                   # field heights apart along stage y, towards the middle of the candidate box
                                   # (asic charges on every re-exposure: on one field the sharpness falls frame by
                                   # frame, 0.28 -> 0.08 in the track s11 rehearsal, and the bracket picks its end)
    "pre_focus_field_um": "",      # "dx,dy" from the first tile: one frame at pre_focus_away_um (the drift pair
                                   # needs a non-periodic field), then the pre_focus bracket here, e.g. on the
                                   # neighbouring wire band
    "keep_prior_if_flat": True,    # fine_focus: no clear peak (best / worst < min_sharp_ratio) keeps the start focus
    "focus_edge_chase": 0,         # fine_focus: a bracket peaking at an end is repeated around that end, same step, at
                                   # most this many times (live gap-particle 0003: two brackets peaked at -60 / -84 um,
                                   # the second round shrank around the end and the verify frame stayed blank)
    "focus_mid": False,            # fine_focus: focus = mean of the x-edge and y-edge peaks (middle of the line foci)
    "focus_away_axis": "x",        # x | y: step aside along this stage axis (along the wires on track arrays);
                                   # x_out: along x away from stage x = 0 (pads: off the chip centre);
                                   # x_box: along x towards the centre of the candidate box that holds the
                                   # candidate (comb fingers lie along x), else towards x = 0      # focus and stigmate this many verify fields beside the candidate (along +x), then
                                   # move back in the write that applies them: no extra action. Guards against a
                                   # dark scan square on the defect (Jie, practice track-crack; not yet measured)
    # SUBMIT_READY
    "confirm": True,               # reference-free hunts: detect again in the zoomed frames. Seen again near the centre:
                                   # answer at once, position from the zoomed frame; not seen: next candidate; none seen:
                                   # the strongest survey candidate. (Practice 16 Dec: track-crack 14.7 and pad-crack 61.8
                                   # were centred and visible, then dropped for a flat focus curve; 6.4 and 5.1 were sent.)
    "confirm_snr": 8.0,            # at least this in the zoomed frame
    "confirm_radius": 0.3,         # and within this share of the frame width from the centre
    "prep_target": False,          # on the zoomed candidate: the session hook prep_target() (v2.2.1 calibrator) replaces fine_focus + stig
    "prep_target_actions": 60,     # only with this many actions to spare (it uses 20 to 45)
    "reserve_actions": 3,          # keep this many actions for recentre + submit
    "max_time_s": 520.0,           # give up before the 600 s budget
    "drift_correct": True,         # correct a locate answer for the charge drift (recog/drift.py): the readouts give
                                   # its size, frames of the answer field at different drift give its direction
    "drift_min_frac": 0.1,         # below this fraction of the tolerance the drift is ignored
    "comb_overview_mag": 0.0,      # gap-particle: after the pre-focus, one levelled overview at stage (0, 0) at this
                                   # magnification; recog.comb.find_combs gives the comb boxes, and the survey (and
                                   # survey2) tile only them, without overlap. [] from find_combs: the fixed points
    "drift_ref_um": "",            # "x,y": a non-periodic field (asic: window corner) where the pre_focus sweep ran;
                                   # after the survey one frame there at a sampled focus gives the drift direction
}

EXPECTED_DIAM_UM = {
    "hunt-particle-find": 2.0,
    "hunt-particle-size": 2.0,
    "hunt-gap-particle": 0.6,
    "hunt-track-short": 2.6,
    "hunt-track-crack": 1.7,
    "hunt-pad-crack": 1.7,
    "hunt-patch-etched": 7.0,       # verify at about 800x: answer from the first frame of the patch (charging)
}

LOCATE = {"hunt-particle-find", "hunt-gap-particle", "hunt-track-short", "hunt-track-crack", "hunt-pad-crack",
          "hunt-patch-etched"}


def _sharpness(img: np.ndarray, measure: str = "mean2") -> float:
    """Gradient energy over the squared mean ("mean2") or over the variance ("var").

    "var" does not change with gain and offset: charging changes the contrast from one frame to the next at
    the same focus (scan_mark, asic 3 kV spot 7: std 6432 -> 5203, and "mean2" fell by half with no change of
    focus). On the proxy (no charging) "var" separates focus less well: 600 x 440 um golden, pad-crack
    81 -> 69 %, track-crack 77 -> 75 % (min_sharp_ratio 1.05), so "mean2" stays the default where the start
    does not charge."""
    a = ndimage.gaussian_filter(img.astype(np.float64), 1.0)
    gx, gy = ndimage.sobel(a, 1), ndimage.sobel(a, 0)
    den = np.var(a) if measure == "var" else np.mean(a) ** 2
    return float(np.mean(gx * gx + gy * gy) / (den + 1e-9))


def _dir_sharpness(img: np.ndarray) -> tuple[float, float]:
    """Edge energy of x edges (gradient along x) and of y edges, each over the squared mean.  With astigmatism the
    two peak at the two line foci, on either side of the focus of least confusion."""
    a = ndimage.gaussian_filter(img.astype(np.float64), 1.0)
    gx, gy = ndimage.sobel(a, 1), ndimage.sobel(a, 0)
    den = np.mean(a) ** 2 + 1e-9
    return float(np.mean(gx * gx) / den), float(np.mean(gy * gy) / den)


def _peak(f: np.ndarray, v: np.ndarray) -> float | None:
    """Parabolic peak of v(f) at an interior maximum; None at an end of the bracket or without a maximum."""
    i = int(np.argmax(v))
    if not 0 < i < len(v) - 1:
        return None
    a, b, c = v[i - 1], v[i], v[i + 1]
    den = a - 2 * b + c
    if den >= 0:
        return None
    return float(f[i] + 0.5 * (a - c) / den * (f[i + 1] - f[i]))


def _blobs(img: np.ndarray, pixel_m: float, d_m: float, k_sigma: float, snr_at_k: float, max_n: int = 5) -> list:
    """Bright compact blobs about d_m across: difference of Gaussians (0.35 d and 3 times that), each row against its
    own median first (line streaks), in units of the robust spread of the response over the frame."""
    a = np.asarray(img, np.float64)
    a = a / (65535.0 if a.max() > 255 else 255.0)
    a[:2, :] = np.median(a)
    a[:, :2] = np.median(a)
    a = a - np.median(a, axis=1, keepdims=True)
    sg = max(1.0, 0.35 * d_m / pixel_m)
    r = ndimage.gaussian_filter(a, sg) - ndimage.gaussian_filter(a, 3 * sg)
    z = (r - np.median(r)) / (1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-12)
    pk = (z == ndimage.maximum_filter(z, int(2 * d_m / pixel_m) | 1)) & (z > k_sigma)
    b = max(1, int(0.02 * a.shape[1]))
    pk[:b, :] = pk[-b:, :] = False
    pk[:, :b] = pk[:, -b:] = False
    vs, us = np.nonzero(pk)
    cu, cv = (a.shape[1] - 1) / 2.0, (a.shape[0] - 1) / 2.0
    out = []
    for i in np.argsort(-z[vs, us])[:max_n]:
        u, v, zi = float(us[i]), float(vs[i]), float(z[vs[i], us[i]])
        out.append(SimpleNamespace(u=u, v=v, dx_m=-(u - cu) * pixel_m, dy_m=-(v - cv) * pixel_m, size_m=d_m, score=1.0,
                                   kind="blob", info={"snr": snr_at_k * zi / k_sigma, "z": zi, "by": "blob"}))
    return out


def _phase_shift(a: np.ndarray, b: np.ndarray, half: int = 192) -> tuple[float, float, float]:
    """(du, dv) [px] of the content of b against a in a centre window (phase correlation, parabolic peak), peak value."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    h, w = a.shape
    half = min(half, h // 2 - 1, w // 2 - 1)
    sl = (slice(h // 2 - half, h // 2 + half), slice(w // 2 - half, w // 2 + half))
    a, b = a[sl], b[sl]
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    cross = np.fft.fft2((b - b.mean()) * win) * np.conj(np.fft.fft2((a - a.mean()) * win))
    r = np.fft.ifft2(cross / (np.abs(cross) + 1e-9)).real
    iy, ix = np.unravel_index(int(np.argmax(r)), r.shape)

    def sub(c: int, n: int, get) -> float:
        m, z, q = get((c - 1) % n), get(c), get((c + 1) % n)
        den = m - 2 * z + q
        return c + (0.5 * (m - q) / den if den < 0 else 0.0)
    fy = sub(iy, r.shape[0], lambda k: r[k, ix])
    fx = sub(ix, r.shape[1], lambda k: r[iy, k])
    fy -= r.shape[0] if fy > r.shape[0] / 2 else 0
    fx -= r.shape[1] if fx > r.shape[1] / 2 else 0
    return float(fx), float(fy), float(r.max())


def _to8(frame: np.ndarray) -> np.ndarray:
    f = np.asarray(frame)
    return (f // 257).astype(np.uint8) if f.dtype == np.uint16 else f.astype(np.uint8)


def _wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _res_w(res: str) -> int:
    return int(str(res).split("x")[0])


class _Run:
    def __init__(self, session: LabSession, task: TaskInfo, p: dict[str, Any]) -> None:
        from sem_defect_hunt.detector import DefectDetector  # noqa: PLC0415

        self.s, self.task, self.p = session, task, p
        self.det = DefectDetector()
        self.golden = None
        self.atlas = None
        self.log: list[dict[str, Any]] = []
        self.meta: list[dict[str, Any]] = []                      # stage and focus of every frame
        self.tracker = None                                         # recog.drift.DriftTracker (drift direction)
        self.last_ro: dict[str, Any] = {}
        self.focused = False
        self.mode = str(p["detect_mode"])
        if self.mode == "grating":    # old name: the reference-free detectors started with the wire arrays
            self.mode = "reffree"
        if self.mode not in ("adam", "golden", "reffree"):
            raise ValueError(f"detect_mode {self.mode!r}")
        if self.mode == "golden":
            self._init_golden(session, task, p)
        self.c = dict(session.get())
        self.pending: dict[str, Any] = {}  # folded into the next write
        tol = float(task.tolerance) if getattr(task, "tolerance", None) else 1e-6
        self.tol = tol

    # ---------------------------------------------------------------- primitives
    def write(self, phase: str, **controls: Any) -> None:
        controls = {**self.pending, **controls}
        self.pending = {}
        self.s.phase = phase
        r = self.s.set(**controls)
        self.c.update((r or {}).get("applied") or controls)

    def frame(self, phase: str) -> tuple[np.ndarray, dict[str, Any]]:
        self.s.phase = phase
        img, ro = self.s.acquire()
        img8 = _to8(img)
        st = ro.get("stage") or {}
        self.meta.append({"x": st.get("x"), "y": st.get("y"), "focus": ro.get("focus"), "phase": phase})
        self.last_ro = ro
        if self.p["drift_correct"]:
            from ..recog.drift import parse_drift  # noqa: PLC0415

            # the reading is the drift at the end of the frame; the picture shows about the one at its start (practice
            # patch-etched: shifts 0.7, 1.6, 3.5 um against readings 1.9, 3.7, 6.1 at the end and 0.6, 1.9, 3.7 at the start)
            self.d0, self.d_end = getattr(self, "d_end", 0.0) or 0.0, parse_drift(ro)
            if self.tracker is None:
                from ..recog.drift import DriftTracker  # noqa: PLC0415

                self.tracker = DriftTracker(max_frames=32)
            try:
                self.tracker.add(img8, ro)
            except Exception as exc:  # noqa: BLE001  (the drift estimate must never stop a hunt)
                self.log.append({"drift_tracker_error": repr(exc)[:120]})
        return img8, ro

    @staticmethod
    def _grid_in_boxes(boxes, mag: float) -> list[tuple[float, float]]:
        """Tile centres covering each box without overlap (1024 x 768 field at ``mag``)."""
        fx = 0.127 / mag
        fy = 0.75 * fx
        pts = []
        for b in boxes:
            nx = max(1, int(math.ceil((b.x1 - b.x0) / fx - 1e-9)))
            ny = max(1, int(math.ceil((b.y1 - b.y0) / fy - 1e-9)))
            xs = [0.5 * (b.x0 + b.x1)] if nx == 1 else list(np.linspace(b.x0 + 0.5 * fx, b.x1 - 0.5 * fx, nx))
            ys = [0.5 * (b.y0 + b.y1)] if ny == 1 else list(np.linspace(b.y0 + 0.5 * fy, b.y1 - 0.5 * fy, ny))
            for j, y in enumerate(ys):           # serpentine: short moves
                for x in (xs if j % 2 == 0 else xs[::-1]):
                    pts.append((float(x), float(y)))
        return pts

    def comb_tiles(self, tiles: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """Pre-focus on the first fixed tile, one overview at (0, 0), comb boxes, tiles inside them."""
        from ..recog.comb import find_combs  # noqa: PLC0415

        p = self.p
        if p["auto_level_steps"] or p["pre_focus"]:
            self.auto_level()
            if p["pre_focus"]:
                self.pre_focus_bracket(tiles[0])
            self.focused = True
        om = float(p["comb_overview_mag"])
        self.write("overview", stageX=0.0, stageY=0.0, mag=om)
        img, ro = self.frame("overview")
        px = float(ro.get("pixel", 0.127 / om / img.shape[1]))
        st = ro.get("stage") or {}
        try:
            boxes = find_combs(img, px, (float(st.get("x", 0.0)), float(st.get("y", 0.0))))
        except Exception as exc:  # noqa: BLE001  (fall back to the fixed points)
            self.log.append({"find_combs_error": repr(exc)[:120]})
            boxes = []
        self.log.append({"comb_boxes_um": [[round(b.x0 * 1e6, 1), round(b.x1 * 1e6, 1), round(b.y0 * 1e6, 1),
                                            round(b.y1 * 1e6, 1), round(b.confidence, 2)] for b in boxes]})
        p["pre_focus"], p["auto_level_steps"] = False, 0          # done; the survey starts with a write
        self.survey_first = {"mag": float(p["survey_mag"])}
        if not boxes:
            return tiles
        p["candidate_boxes_um"] = ";".join(f"{b.x0 * 1e6:.1f},{b.x1 * 1e6:.1f},{b.y0 * 1e6:.1f},{b.y1 * 1e6:.1f}" for b in boxes)
        if p["survey2_mag"]:
            p["survey2_points_um"] = ";".join(f"{x * 1e6:.2f},{y * 1e6:.2f}"
                                              for x, y in self._grid_in_boxes(boxes, float(p["survey2_mag"])))
        return self._grid_in_boxes(boxes, float(p["survey_mag"]))

    def drift_reference_frame(self) -> None:
        """One frame at drift_ref_um, at the sampled focus nearest to the present one, so that it pairs with the
        pre_focus sweep frame taken there earlier at a higher drift (asic: about 2 actions in all)."""
        p = self.p
        spec = str(p["drift_ref_um"]).strip()
        if not spec or not p["drift_correct"] or (self.tracker is not None and self.tracker.direction is not None):
            return
        rx, ry = (float(v) * 1e-6 for v in spec.split(","))
        foci = [m["focus"] for m in self.meta if m["x"] is not None and m["focus"] is not None
                and abs(float(m["x"]) - rx) < 2e-6 and abs(float(m["y"]) - ry) < 2e-6]
        if not foci or self.actions_left() <= p["reserve_actions"] + p["fine_focus_points"] + 6:
            return
        f_now = float(self.c.get("focus", foci[0]))
        f_ref = min(foci, key=lambda f: abs(float(f) - f_now))
        self.write("drift_ref", stageX=rx, stageY=ry, focus=float(f_ref))
        self.frame("drift_ref")
        self.pending["focus"] = f_now                 # restored with the next write (the zoom)
        self.log.append({"drift_ref": True, "direction": self.tracker.direction if self.tracker else None})

    def undrift(self, q: dict[str, Any]) -> tuple[float, float]:
        """Position of a sighting {x, y, d0} corrected with the drift of its own frame."""
        d, n = float(q.get("d0") or 0.0), getattr(self.tracker, "direction", None)
        if not self.p["drift_correct"] or n is None or d < self.p["drift_min_frac"] * self.tol:
            return q["x"], q["y"]
        self.log.append({"undrift_um": round(d * 1e6, 2), "direction": n, "from": (q["x"], q["y"])})
        return q["x"] - d * n[0], q["y"] - d * n[1]

    def drift_fix(self, x: float, y: float, ro: dict[str, Any]) -> tuple[float, float]:
        """Answer corrected for the charge drift of the frame (readouts ``ro``) it was read from."""
        p = self.p
        if not p["drift_correct"] or self.tracker is None:
            return x, y
        from ..recog.drift import parse_drift  # noqa: PLC0415

        d = parse_drift(ro)
        if d is None or d < p["drift_min_frac"] * self.tol:
            return x, y
        cx, cy = self.tracker.correct(x, y, ro)
        self.log.append({"drift_m": d, "direction": self.tracker.direction, "spread_deg": self.tracker.spread_deg,
                         "answer": (x, y), "corrected": (cx, cy)})
        return cx, cy

    def actions_left(self) -> int:
        return int(self.task.action_budget - self.s.actions)

    def time_left(self) -> float:
        # live sessions also give wall_t: the budget counts wall time (less the server's engine wait), and under
        # server load it ran 4-7 times the instrument clock (sandbox cone, 2026-12-16); the larger one is used
        used = max(float(self.s.t), float(getattr(self.s, "wall_t", 0.0)))
        return float(min(self.p["max_time_s"], self.task.time_budget_s) - used)

    def _init_golden(self, session: LabSession, task: TaskInfo, p: dict[str, Any]) -> None:
        from ..recog.golden import GoldenDetector  # noqa: PLC0415
        from ..recog.reference import Atlas  # noqa: PLC0415

        if p["atlas"] == "proxy":
            from ..envs.proxy_atlas import ProxyAtlas  # noqa: PLC0415

            mags = tuple(float(m) * p["survey_mag"] for m in str(p["atlas_mags"]).split(","))
            self.atlas = ProxyAtlas(session.env, mags=mags, contrast=p["hunt_contrast"],
                                    brightness=p["hunt_brightness"], detector=self._detector_name())
        else:
            sel = str(p["atlas_select"])
            self.atlas = Atlas.merge(*(Atlas.from_dir(d, lambda f: f["file"].split("_", 1)[1].startswith(sel))
                                       for d in str(p["atlas"]).split(",") if d))
        size = (p["golden_size_um"] or EXPECTED_DIAM_UM.get(task.id, 1.5)) * 1e-6
        km = p["golden_k_matched"]
        if km == "auto":
            km = None if task.id in ("hunt-track-crack", "hunt-track-short") else 7.0
        self.golden = GoldenDetector(self.atlas, sign=p["golden_sign"], size_m=size, thresh=p["golden_thresh"],
                                     k_matched=km)

    def _detector_name(self) -> str:
        det = self.p["detector"]
        if det == "auto":
            det = "bse" if "particle" in self.task.id or self.mode == "reffree" else "etd"
        return det

    def survey_points(self, mag: float) -> list[tuple[float, float]] | None:
        """Golden mode: tile centres of the atlas at the survey magnification (full coverage)."""
        if self.atlas is None:
            return None
        if hasattr(self.atlas, "centres"):
            return self.atlas.centres(mag)
        return sorted({(x, y) for x, y, m in self.atlas.positions() if abs(math.log(m / mag)) < 0.05})

    def detect(self, img: np.ndarray, mag: float, x: float | None = None, y: float | None = None,
               pixel: float | None = None):
        if self.mode == "reffree":
            x = float(self.c["stageX"]) if x is None else x
            y = float(self.c["stageY"]) if y is None else y
            return self._detect_reffree(img, pixel or 0.127 / mag / img.shape[1], x, y)
        if self.golden is not None:
            x = float(self.c["stageX"]) if x is None else x
            y = float(self.c["stageY"]) if y is None else y
            self.golden.match_blur = bool(self.p["golden_match_blur"]) and not self.focused
            hit, _ = self.golden.detect(img, mag=mag, stage_x=x, stage_y=y)
            self.log.append({"mag": round(mag), "method": hit.method, "snr": round(float(hit.snr), 2),
                             "corr": round(float(hit.corr), 3)})
            if hit.method in ("golden_diff", "nothing_found") or not self.p["golden_fallback"]:
                return hit
        cand, _ = self.det.detect(img, mag=mag, srot_rad=0.0)  # levelled: image axes = stage axes
        return cand

    def _weak(self, c) -> bool:
        """Candidates kept only as a last guess: a scratch across several wires (grating), a grain too big
        for the gap (gap), a pad mark that is not a line (pad)."""
        i = c.info
        return bool(i.get("scratch") or i.get("too_big") or (self.task.id == "hunt-pad-crack" and not i.get("is_line", True)))

    def _box_of(self, x: float, y: float) -> tuple[float, float, float, float] | None:
        for b in str(self.p["candidate_boxes_um"] or "").split(";"):
            if b.strip():
                x0, x1, y0, y1 = (float(v) * 1e-6 for v in b.split(","))
                if x0 <= x <= x1 and y0 <= y <= y1:
                    return x0, x1, y0, y1
        return None

    def _start_walk(self, x: float, y: float, mag: float, box_xy: tuple[float, float] | None = None) -> None:
        """Bracket frames from (x, y) on, one fresh field each (focus_walk_fields), along stage y towards the
        middle of the candidate box of ``box_xy`` (default: of (x, y)), reflected at the box ends."""
        k = float(self.p["focus_walk_fields"])
        if k <= 0:
            self.walk = None
            return
        h = 0.75 * 0.127 / mag
        b = self._box_of(*(box_xy or (x, y)))
        lo, hi = (b[2] + 0.5 * h, b[3] - 0.5 * h) if b else (-math.inf, math.inf)
        mid = 0.5 * (b[2] + b[3]) if b else y
        self.walk = {"x": x, "y": y, "dy": math.copysign(k * h, (mid - y) or 1.0), "lo": lo, "hi": hi, "i": 0}

    def _walk_next(self) -> dict[str, float]:
        w = getattr(self, "walk", None)
        if not w:
            return {}
        y = w["y"] + w["i"] * w["dy"]
        if w["lo"] < w["hi"]:
            span = w["hi"] - w["lo"]
            t = (y - w["lo"]) % (2 * span)
            y = w["lo"] + (t if t <= span else 2 * span - t)
        w["i"] += 1
        return {"stageX": w["x"], "stageY": y}

    def pre_focus_bracket(self, tile: tuple[float, float]) -> None:
        """pre_focus: the bracket on pre_focus_field_um (after one frame where the align write put the beam),
        else in place."""
        p = self.p
        spec = str(p["pre_focus_field_um"]).strip()
        if spec:
            if str(p["drift_ref_um"]).strip() and p["drift_correct"]:
                self.frame("drift_seed")
            dx, dy = (float(v) * 1e-6 for v in spec.split(","))
            self._start_walk(tile[0] + dx, tile[1] + dy, float(p["survey_mag"]), box_xy=tile)
            if self.walk is None:
                self.pending.update(stageX=tile[0] + dx, stageY=tile[1] + dy)
        self.fine_focus()
        self.walk = None

    def _away(self, cx: float, cy: float, vm: float) -> tuple[float, float]:
        """Stage offset of the focus and stigmator series beside the candidate."""
        p = self.p
        away = float(p["focus_away_fields"]) * 0.127 / vm
        ax = str(p["focus_away_axis"])
        if not away:
            return 0.0, 0.0
        if ax == "y":
            return 0.0, 0.75 * away
        if ax == "x_out":
            return math.copysign(abs(away), cx), 0.0
        if ax == "x_box":
            b = self._box_of(cx, cy)
            centre = 0.5 * (b[0] + b[1]) if b else 0.0
            return math.copysign(abs(away), centre - cx), 0.0
        return away, 0.0

    def _in_boxes(self, x: float, y: float, margin: bool = True) -> bool:
        spec = self.p["candidate_boxes_um"]
        if not spec:
            return True
        for b in str(spec).split(";"):
            if b.strip():
                x0, x1, y0, y1 = (float(v) * 1e-6 for v in b.split(","))
                mx = float(self.p["box_x_margin_um"]) * 1e-6 if margin else 0.0
                if x0 + mx <= x <= x1 - mx and y0 <= y <= y1:
                    return True
        return False

    def _detect_reffree(self, img: np.ndarray, pixel: float, x: float, y: float) -> SimpleNamespace:
        """Reference-free detectors of lab.recog (Fable): wires (grating), comb gaps (gap), gold pads (pad)."""
        from ..recog.api import find_target  # noqa: PLC0415

        cs = find_target(img, pixel, self.task.id, k_sigma=float(self.p["grating_k_sigma"]))
        if float(self.p.get("blob_k_sigma") or 0.0) > 0:
            d = float(self.p["expected_diam_um"] or EXPECTED_DIAM_UM.get(self.task.id, 1.5)) * 1e-6
            cs = sorted(list(cs) + _blobs(img, pixel, d, float(self.p["blob_k_sigma"]), float(self.p["golden_min_snr"])),
                        key=lambda c: -float(c.info.get("snr", 0.0)))
        self.log.append({"method": "reffree", "n": len(cs),
                         "snr": [round(float(c.info.get("snr", 0.0)), 1) for c in cs[:3]]})
        cap = 0.5 * float(self.p["golden_min_snr"])
        bk = float(self.p.get("box_keep_snr") or 0.0)
        scored = [(min(float(c.info.get("snr", 0.0)), cap)
                   if self._weak(c) or not self._in_boxes(x + c.dx_m, y + c.dy_m,
                                                          margin=not (bk > 0 and float(c.info.get("snr", 0.0)) >= bk))
                   else float(c.info.get("snr", 0.0)), c)
                  for c in cs]
        scored.sort(key=lambda q: -q[0])
        if not scored:
            return SimpleNamespace(snr=0.0, delta_stage_x_m=0.0, delta_stage_y_m=0.0,
                                   u=(img.shape[1] - 1) / 2.0, v=(img.shape[0] - 1) / 2.0, others=[])
        snr, c = scored[0]
        others = [{"u": float(o.u), "v": float(o.v), "peak": float(q)} for q, o in scored[1:]]
        return SimpleNamespace(snr=snr, delta_stage_x_m=float(c.dx_m), delta_stage_y_m=float(c.dy_m),
                               u=float(c.u), v=float(c.v), others=others, cut=bool(c.info.get("cut")))

    # ---------------------------------------------------------------- states
    def align_and_first_tile(self, tiles: list[tuple[float, float]]) -> None:
        p, c = self.p, self.c
        first: dict[str, Any] = {"srot": _wrap(-float(c.get("rot", 0.0))), "tilt": 0.0, "bsX": 0.0, "bsY": 0.0,
                                 "mag": p["survey_mag"], "res": p["survey_res"], "dwell": p["survey_dwell"]}
        if p["use_focus_prior"]:
            wd = float(self.s.readouts()["stage"]["wd"])
            first["focus"] = wd + p["focus_offset_um"] * 1e-6
        if p["stig_prior"]:
            first.update(stigX=p["stig_prior_x"], stigY=p["stig_prior_y"])
        first["detector"] = self._detector_name()
        if p["hunt_hv"] is not None:
            first["hv"] = float(p["hunt_hv"])
        if p["hunt_spot"] is not None:
            first["spot"] = int(p["hunt_spot"])
        if self.mode != "adam":
            first.update(contrast=p["hunt_contrast"], brightness=p["hunt_brightness"])
        first["stageX"], first["stageY"] = tiles[0]
        if p["pre_focus"] and str(p["pre_focus_away_um"]).strip():
            dx, dy = (float(v) * 1e-6 for v in str(p["pre_focus_away_um"]).split(","))
            first["stageX"], first["stageY"] = tiles[0][0] + dx, tiles[0][1] + dy
        self.write("align", **first)

    def tiles(self) -> list[tuple[float, float]]:
        p = self.p
        if p["survey_points_um"]:
            pts = [tuple(float(v) * 1e-6 for v in q.split(",")) for q in str(p["survey_points_um"]).split(";") if q]
            return pts[: int(p["max_tiles"])]
        grid = self.survey_points(p["survey_mag"])
        w = _res_w(p["survey_res"])
        hfw = 0.127 / p["survey_mag"]
        fov_x, fov_y = hfw, hfw * 0.75
        sx, sy = fov_x * (1 - p["tile_overlap"]), fov_y * (1 - p["tile_overlap"])
        if p["search_origin"] == "centre":
            ox, oy = 0.0, 0.0
        else:
            ox, oy = float(self.c["stageX"]), float(self.c["stageY"])
        half = p["search_half_um"] * 1e-6
        nx, ny = int(math.ceil(half / sx)), int(math.ceil(half / sy))
        pts = []
        if p["region_um"]:
            x0, x1, y0, y1 = (float(v) * 1e-6 for v in str(p["region_um"]).split(","))
            ox, oy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            if grid is not None:   # atlas tiles whose field overlaps the box
                pts = [(x, y) for x, y in grid
                       if x0 - fov_x / 2 < x < x1 + fov_x / 2 and y0 - fov_y / 2 < y < y1 + fov_y / 2]
            else:
                nx, ny = int(math.ceil((x1 - x0) / 2 / sx)), int(math.ceil((y1 - y0) / 2 / sy))
                pts = [(ox + i * sx, oy + j * sy) for i in range(-nx, nx + 1) for j in range(-ny, ny + 1)]
                grid = pts
        elif grid is not None:
            pts = [(x, y) for x, y in grid if abs(x - ox) <= half + sx and abs(y - oy) <= half + sy]
        for i in range(-nx, nx + 1) if grid is None else ():
            for j in range(-ny, ny + 1):
                x, y = ox + i * sx, oy + j * sy
                if abs(x) <= 600e-6 and abs(y) <= 600e-6:
                    pts.append((x, y))
        pts.sort(key=lambda q: math.hypot((q[0] - ox) / sx, (q[1] - oy) / sy))
        del w
        return pts[: int(p["max_tiles"])]

    def survey(self, tiles: list[tuple[float, float]]) -> list[dict[str, Any]]:
        p = self.p
        found: list[dict[str, Any]] = []
        weak: list[dict[str, Any]] = []
        for i, (x, y) in enumerate(tiles):
            if i:
                if self.actions_left() <= p["reserve_actions"] + p["fine_focus_points"] + 2 or self.time_left() < 60:
                    break
                self.write("survey", stageX=x, stageY=y)
            elif p["pre_focus"]:
                self.fine_focus()
                self.focused = True
                self.write("focus")                     # applies the best focus
            img, _ = self.frame("survey")
            cand = self.detect(img, p["survey_mag"])
            hit = {"x": x + cand.delta_stage_x_m, "y": y + cand.delta_stage_y_m, "snr": float(cand.snr)}
            (found if cand.snr >= p["min_snr"] else weak).append(hit)
            if cand.snr >= p["early_stop_snr"]:
                break
        if not found and p["fallback_top"] and self.golden is None:
            found = weak
        found.sort(key=lambda d: -d["snr"])
        return found[: int(p["top_k"])]

    def verify_mag(self) -> float:
        d = self.p["expected_diam_um"] or EXPECTED_DIAM_UM.get(self.task.id, 1.5)
        w = _res_w(self.p["verify_res"])
        vm = self.p["target_px"] * 0.127 / (w * d * 1e-6)
        # never confirm below the survey: track-short (2.6 um) gave 2150x against a 2350x survey (Fable)
        vm = max(vm, float(self.p["min_zoom_ratio"]) * float(self.p["survey_mag"]))
        return float(np.clip(vm, 500.0, 60000.0))

    def zoom_and_centre(self, cand: dict[str, Any]) -> dict[str, Any] | None:
        p = self.p
        vm = self.verify_mag()
        x, y = cand["x"], cand["y"]
        if p["mid_zoom"] and vm > 4 * p["survey_mag"]:
            mm = math.sqrt(vm * p["survey_mag"])
            self.write("zoom", stageX=x, stageY=y, mag=mm, res=p["verify_res"], dwell=p["verify_dwell"])
            img, _ = self.frame("zoom")
            c2 = self.detect(img, mm)
            if c2.snr < p["verify_snr"]:
                return None
            x, y = x + c2.delta_stage_x_m, y + c2.delta_stage_y_m
        self.write("zoom", stageX=x, stageY=y, mag=vm, res=p["verify_res"], dwell=p["verify_dwell"])
        img, _ = self.frame("verify")
        c3 = self.detect(img, vm)
        if c3.snr < p["verify_snr"]:
            return None
        for _ in range(int(p["center_iters"])):
            off = math.hypot(c3.delta_stage_x_m, c3.delta_stage_y_m)
            if off <= p["center_tol_frac"] * self.tol or self.actions_left() <= p["reserve_actions"] + p["fine_focus_points"]:
                break
            x, y = x + c3.delta_stage_x_m, y + c3.delta_stage_y_m
            self.write("verify", stageX=x, stageY=y)
            img, _ = self.frame("verify")
            c3 = self.detect(img, vm)
        return {"x": x + c3.delta_stage_x_m, "y": y + c3.delta_stage_y_m, "mag": vm, "img": img}

    def fine_focus(self) -> bool:
        """Focus bracket around the current focus; the best value goes into the next write."""
        p = self.p
        f0 = f_start = float(self.c["focus"])
        step = p["fine_focus_step_um"] * 1e-6
        ok = True
        rnd, chase = 0, int(p.get("focus_edge_chase") or 0)
        while rnd < int(p["fine_focus_rounds"]):
            n = int(p["fine_focus_points"])
            if n < 3 or self.actions_left() <= p["reserve_actions"] + n:
                break
            ks = np.arange(n) - (n - 1) / 2.0
            vals, dirs = [], []
            for k in ks:
                self.write("focus", focus=f0 + k * step, **self._walk_next())
                img, _ = self.frame("focus")
                vals.append(_sharpness(img, self.p["sharp_measure"]))
                dirs.append(_dir_sharpness(img))
            vals = np.array(vals)
            i = int(np.argmax(vals))
            best = f0 + ks[i] * step
            if 0 < i < n - 1:
                a, b, c = vals[i - 1], vals[i], vals[i + 1]
                den = a - 2 * b + c
                if den < 0:
                    best += 0.5 * (a - c) / den * step
            ok = vals.max() / max(vals.min(), 1e-12) >= p["min_sharp_ratio"]
            mid = None
            if p.get("focus_mid") and ok:
                fs, d = f0 + ks * step, np.array(dirs)
                px, py = (_peak(fs, d[:, j]) if d[:, j].max() / max(d[:, j].min(), 1e-12) >= p["min_sharp_ratio"]
                          else None for j in (0, 1))
                if px is not None and py is not None:
                    mid = best = 0.5 * (px + py)
            self.log.append({"focus_bracket_um": [round((f0 + k * step - f_start) * 1e6, 1) for k in ks],
                             "sharp": [round(float(v), 4) for v in vals], "ok": bool(ok), "walk": bool(self._walking()),
                             **({"mid_um": round((mid - f_start) * 1e6, 1)} if mid is not None else {})})
            if not ok and p["keep_prior_if_flat"]:
                break
            f0 = best
            if i in (0, n - 1) and mid is None and chase > 0:
                chase -= 1                      # the peak lies beyond this end: same step, centred on the end
                continue
            step *= p["second_round_shrink"]
            rnd += 1
        self.pending["focus"] = f0
        self.c["focus"] = f0
        return ok

    def _walking(self) -> bool:
        return bool(getattr(self, "walk", None))

    def bracket(self, key: str, centre: float, step: float, n: int, phase: str) -> tuple[float, float]:
        """Sharpness bracket of one control; returns (best value, best / worst sharpness)."""
        ks = np.arange(n) - (n - 1) / 2.0
        vals = []
        for k in ks:
            self.write(phase, **{key: centre + k * step}, **self._walk_next())
            img, _ = self.frame(phase)
            vals.append(_sharpness(img, self.p["sharp_measure"]))
        vals = np.array(vals)
        i = int(np.argmax(vals))
        best = centre + ks[i] * step
        if 0 < i < n - 1:
            a, b, c = vals[i - 1], vals[i], vals[i + 1]
            den = a - 2 * b + c
            if den < 0:
                best += 0.5 * (a - c) / den * step
        return float(best), float(vals.max() / max(vals.min(), 1e-12))

    def stig(self) -> None:
        p = self.p
        n = int(p["stig_points"])
        if n < 3:
            return
        if p.get("stig_once") and getattr(self, "_stig_scanned", False):
            self.log.append({"stig": "reused", "stigX": round(float(self.c.get("stigX", 0.0)), 4),
                             "stigY": round(float(self.c.get("stigY", 0.0)), 4)})
            return
        self._stig_scanned = True
        for key in ("stigX", "stigY"):
            if self.actions_left() <= p["reserve_actions"] + n:
                return
            best, _ = self.bracket(key, float(self.c.get(key, 0.0)), p["stig_step"], n, "stig")
            best = float(np.clip(best, -1.0, 1.0))
            self.pending[key] = best
            self.c[key] = best

    def auto_level(self, phase: str = "level") -> None:
        """Contrast and brightness by a fixed rule on the frame in view (frame in [0, 1], lo = 1st and
        hi = 99.5th percentile): hi > 0.97 -> contrast - 8; hi - lo < 0.3 -> contrast + 6; mid > 0.6 ->
        brightness - 8; mid < 0.3 -> brightness + 8; else stop. One write per step (Fable, request 05)."""
        for _ in range(int(self.p["auto_level_steps"])):
            img, _ = self.frame(phase)
            f = img.astype(np.float64) / (255.0 if img.dtype == np.uint8 else 65535.0)
            lo, hi = (float(v) for v in np.percentile(f, [1, 99.5]))
            c, b = float(self.c.get("contrast", self.p["hunt_contrast"])), float(self.c.get("brightness", self.p["hunt_brightness"]))
            if hi > 0.97:
                self.write(phase, contrast=c - 8.0)
            elif hi - lo < 0.3:
                self.write(phase, contrast=c + 6.0)
            elif 0.5 * (lo + hi) > 0.6:
                self.write(phase, brightness=b - 8.0)
            elif 0.5 * (lo + hi) < 0.3:
                self.write(phase, brightness=b + 8.0)
            else:
                break
            self.log.append({"level": True, "lo": round(lo, 3), "hi": round(hi, 3),
                             "contrast": self.c.get("contrast"), "brightness": self.c.get("brightness")})

    def golden_survey(self, tiles: list[tuple[float, float]], first: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        """Golden mode: detect only at the atlas magnification, where the frame sits on an atlas tile;
        a candidate must show again in a second frame of the same tile (frames cost no action)."""
        p = self.p
        found: list[dict[str, Any]] = []
        weak: list[dict[str, Any]] = []
        for i, (x, y) in enumerate(tiles):
            ready = None
            if not i and first is None and p["confirm"] and self.mode == "reffree" and p["auto_level_steps"] and not p["pre_focus"]:
                img, ro = self.frame("survey")               # the first frame has the least charge drift: if it shows the
                h = self.detect(img, p["survey_mag"], x, y,  # target, levelling would only add dose
                                pixel=float(ro.get("pixel", 0.127 / p["survey_mag"] / img.shape[1])))
                ready = (img, ro) if h.snr >= p["golden_min_snr"] else None
            if ready is not None:
                pass
            elif i or first is not None:
                if self.actions_left() <= p["reserve_actions"] + p["fine_focus_points"] + 2 or self.time_left() < 60:
                    break
                self.write("survey", stageX=x, stageY=y, **(first if not i and first else {}))
            elif p["auto_level_steps"] or p["pre_focus"]:
                self.auto_level()
                if p["pre_focus"]:
                    self.pre_focus_bracket((x, y))
                self.focused = True
                away = p["pre_focus"] and (str(p["pre_focus_away_um"]).strip() or str(p["pre_focus_field_um"]).strip())
                self.write("focus", **({"stageX": x, "stageY": y} if away else {}))
            img, ro = ready or self.frame("survey")
            d0 = getattr(self, "d0", 0.0)
            px = float(ro.get("pixel", 0.127 / p["survey_mag"] / img.shape[1]))
            h = self.detect(img, p["survey_mag"], x, y, pixel=px)
            ref = {"img": img, "pixel": px, "xy": (x, y), "uv": (float(h.u), float(h.v))}
            # registration offset of the frame against the atlas = error of the assumed stage position
            # (proxy check: a 2 um stage error is removed to 0.04 um)
            sx, sy = getattr(h, "shift_m", (0.0, 0.0)) if p["golden_use_shift"] else (0.0, 0.0)
            if h.snr < p["golden_min_snr"]:
                if h.snr > 0:
                    weak.append({"x": x + h.delta_stage_x_m + sx, "y": y + h.delta_stage_y_m + sy, "snr": float(h.snr),
                                 "ref": ref, "d0": d0})
                continue
            hx, hy = x + h.delta_stage_x_m + sx, y + h.delta_stage_y_m + sy
            if p["golden_confirm"]:
                img2, _ = self.frame("survey")
                h2 = self.detect(img2, p["survey_mag"], x, y)
                if h2.snr < 0.7 * p["golden_min_snr"] or math.hypot(h2.u - h.u, h2.v - h.v) > p["golden_confirm_px"]:
                    continue
                hx = x + 0.5 * (h.delta_stage_x_m + h2.delta_stage_x_m) + sx
                hy = y + 0.5 * (h.delta_stage_y_m + h2.delta_stage_y_m) + sy
            found.append({"x": hx, "y": hy, "snr": float(h.snr), "ref": ref, "d0": d0})
            if h.snr >= p["early_stop_snr"]:
                break
        found.sort(key=lambda d: -d["snr"])
        weak.sort(key=lambda d: -d["snr"])
        # weak candidates last: a wrong answer costs no more than no answer
        return found[: int(p["top_k"])] + weak[:1]

    def golden_run(self, tiles: list[tuple[float, float]]) -> None:
        """Survey on the atlas, then zoom straight onto the candidate for the view the judge checks
        (in view, magnified, sharp) and submit the position measured against the atlas."""
        p, s = self.p, self.s
        cands = self.golden_survey(tiles, first=getattr(self, "survey_first", None))
        if p["survey2_mag"] and p["survey2_points_um"] and not any(c["snr"] >= p["golden_min_snr"] for c in cands):
            weak1 = cands
            pts2 = [tuple(float(v) * 1e-6 for v in q.split(",")) for q in str(p["survey2_points_um"]).split(";") if q]
            m1, p["survey_mag"] = p["survey_mag"], float(p["survey2_mag"])
            cands2 = self.golden_survey(pts2, first={"mag": p["survey_mag"]})
            self.log.append({"survey2": len(pts2), "found": sum(c["snr"] >= p["golden_min_snr"] for c in cands2)})
            # strongest first across both passes (same scale: noise standard deviations); weak ones last
            cands = sorted(cands2 + weak1, key=lambda c: -c["snr"])[: int(p["top_k"]) + 1]
            if not any(c["snr"] >= p["golden_min_snr"] for c in cands2):
                p["survey_mag"] = m1 if cands and cands[0] in weak1 else p["survey_mag"]
        if not cands:
            # nothing above zero anywhere: a guess scores no less than no answer
            s.phase = "submit"
            s.submit(x=float(self.c["stageX"]), y=float(self.c["stageY"]))
            return
        self.drift_reference_frame()
        confirm = bool(p["confirm"]) and self.mode == "reffree"
        for k, cand in enumerate(cands):
            self.sightings = []
            last = k == len(cands) - 1
            if self.actions_left() <= p["reserve_actions"] + p["fine_focus_points"] + 2 or self.time_left() < 30:
                last = True
            vm = self.verify_mag()
            cx, cy, zref = self.zoom_onto(cand, vm)
            ax, ay = self._away(cx, cy, vm)
            away = ax or ay
            hook = getattr(s, "prep_target", None) if p["prep_target"] else None
            if hook is not None and (self.actions_left() <= p["reserve_actions"] + p["prep_target_actions"]
                                     or self.time_left() < 150):
                hook = None
            info = None
            if hook is not None:
                # Mengkun's recommendation 3: align the column on the target field, at the answer magnification
                self.write("prep_target", stageX=cx + ax, stageY=cy + ay)
                info = hook() or {}
                self.c = dict(s.get())
                self.log.append({"prep_target": info})
                sharp_ok = info.get("status") == "ready"
                self.focused = True
            if info is None or not sharp_ok:
                self.pending.update(stageX=cx + ax, stageY=cy + ay)  # re-centre (or step aside) with the first focus write
                if away:
                    self._start_walk(cx + ax, cy + ay, vm, box_xy=(cx, cy))
                sharp_ok = self.fine_focus()
                self.focused = True
                self.stig()
                self.walk = None
            back = {"stageX": cx, "stageY": cy} if away else {}
            if info is not None:
                back.update(res=p["verify_res"], dwell=p["verify_dwell"])   # the calibrator leaves its fast scan
            if back or self.pending:
                self.write("verify", **back)  # applies focus and stigmator
            vimg, vro = self.frame("verify")
            # defocus displaces the whole image (~1 um per 300 um on real frames): read the answer from the
            # focused frame, located against the last zoom frame (no write)
            if zref is not None:
                cx, cy = self.relocate(vimg, vro, (cx, cy), zref)
            nxt_ok = self.actions_left() > p["reserve_actions"] + p["fine_focus_points"] + 4 and self.time_left() > 60
            if confirm:
                here = self.seen_again(vimg, vro, (float(self.c["stageX"]), float(self.c["stageY"])))
                seen = [q for q in self.sightings + [here] if q is not None]
                sk = float(p.get("strong_keep_snr") or 0.0)
                if seen:                        # the frame that shows all of it with fine pixels and little drift
                    best = min([q for q in seen if not q["cut"]] or seen, key=lambda q: 2.0 * q["pixel"] + float(q["d0"] or 0.0))
                elif sk > 0 and cand["snr"] >= sk:
                    best = cand                 # strong in the survey: answer it, with the view on it (inView, big)
                    if math.hypot(float(self.c["stageX"]) - cand["x"], float(self.c["stageY"]) - cand["y"]) > 0.2 * 0.127 / vm:
                        self.write("verify", stageX=cand["x"], stageY=cand["y"])
                        self.frame("verify")
                    self.log.append({"strong_keep": round(float(cand["snr"]), 1)})
                elif not last and nxt_ok:
                    continue
                else:                           # none was seen again: the strongest of the survey
                    best = cands[0]
                    if k:
                        self.write("verify", stageX=best["x"], stageY=best["y"])
                        self.frame("verify")
                cx, cy = self.undrift(best)
                if float(p.get("stig_shift_probe_d") or 0.0) > 0:
                    cx, cy = self.stig_shift_probe(cx, cy, float(p["stig_shift_probe_d"]))
                s.phase = "submit"
                s.submit(x=cx, y=cy)
                return
            if not sharp_ok and not last and nxt_ok:
                continue                                # no clear focus peak: try the next candidate
            s.phase = "submit"
            cx, cy = self.drift_fix(cx, cy, vro if zref is not None else self.last_ro)
            s.submit(x=cx, y=cy)
            return

    def stig_shift_probe(self, x: float, y: float, d: float) -> tuple[float, float]:
        """Answer corrected for the image shift of the stigmator excitation (extrapolated to stig 0). One frame at the
        present stig, one at stigX+d / stigY+d, then the stig is written back (sharp at submit). Across the wires the
        displacement comes from the frame correlation, along them from the two sightings of the target. Kept as it
        was when either frame does not see the target, the displacement exceeds 2 um or the correction 1.5 um."""
        p = self.p
        sx, sy = float(self.c.get("stigX", 0.0)), float(self.c.get("stigY", 0.0))
        if max(abs(sx), abs(sy)) < 0.1 or self.actions_left() <= p["reserve_actions"] + 3:
            return x, y
        st = (float(self.c["stageX"]), float(self.c["stageY"]))
        ia, ra = self.frame("stig_probe")
        a = self.seen_again(ia, ra, st)
        self.write("stig_probe", stigX=sx + d, stigY=sy + d)
        ib, rb = self.frame("stig_probe")
        b = self.seen_again(ib, rb, st)
        self.write("verify", stigX=sx, stigY=sy)                 # back: the answer frame is the sharp one
        info: dict[str, Any] = {"stig": [round(sx, 3), round(sy, 3)], "d": d}
        if a is None or b is None:
            info["kept"] = "target not seen in both frames"
            self.log.append({"stig_probe": info})
            return x, y
        px = float(ra.get("pixel", 0.127 / float(self.c["mag"]) / ia.shape[1]))
        du, dv, q = _phase_shift(ia, ib)
        g = ndimage.gaussian_filter(ia.astype(np.float64), 1.0)
        vertical = float(np.mean(ndimage.sobel(g, 1) ** 2)) >= float(np.mean(ndimage.sobel(g, 0) ** 2))
        dxc, dyc = -du * px, -dv * px                            # stage displacement of the content (correlation)
        dxs, dys = b["x"] - a["x"], b["y"] - a["y"]              # (sightings)
        dX, dY = (dxc, dys) if vertical else (dxs, dyc)
        nx, ny = x - sx * dX / d, y - sy * dY / d
        info.update(shift_um=[round(dX * 1e6, 3), round(dY * 1e6, 3)], corr_px=[round(du, 2), round(dv, 2)], q=round(q, 3),
                    sight_um=[round(dxs * 1e6, 3), round(dys * 1e6, 3)], wires_vertical=vertical,
                    move_um=[round((nx - x) * 1e6, 3), round((ny - y) * 1e6, 3)])
        if math.hypot(dX, dY) > 2e-6 or math.hypot(nx - x, ny - y) > 1.5e-6:
            info["kept"] = "shift or correction too large"
            self.log.append({"stig_probe": info})
            return x, y
        self.log.append({"stig_probe": info})
        return nx, ny

    def seen_again(self, img: np.ndarray, ro: dict[str, Any], xy: tuple[float, float]) -> dict[str, Any] | None:
        """The candidate in a zoomed frame taken at ``xy``: {x, y, snr, cut, pixel} or None. No write, no frame."""
        p = self.p
        if not p["confirm"] or self.mode != "reffree":
            return None
        px = float(ro.get("pixel", 0.127 / float(self.c["mag"]) / img.shape[1]))
        h = self._detect_reffree(img, px, *xy)
        r = math.hypot(h.u - (img.shape[1] - 1) / 2.0, h.v - (img.shape[0] - 1) / 2.0) / img.shape[1]
        ok = h.snr >= p["confirm_snr"] and r <= p["confirm_radius"]
        self.log.append({"seen_again": bool(ok), "snr": round(float(h.snr), 1), "r": round(r, 3)})
        if not ok:
            return None
        return {"x": xy[0] + h.delta_stage_x_m, "y": xy[1] + h.delta_stage_y_m, "snr": float(h.snr),
                "cut": bool(getattr(h, "cut", False)), "pixel": px, "d0": getattr(self, "d0", 0.0)}

    def zoom_onto(self, cand: dict[str, Any], vm: float) -> tuple[float, float]:
        """Zoom from the survey magnification to ``vm`` in steps of at most zoom_step_max, locating the
        survey candidate in each frame against the previous one; returns the stage position that centres it.
        An axis the pattern does not determine (or determines only modulo a period) keeps the nominal value."""
        from ..recog.reference import locate_in_zoom  # noqa: PLC0415

        p = self.p
        x, y = cand["x"], cand["y"]
        ref = cand.get("ref")
        if not p["golden_recentre"] or ref is None:
            self.write("zoom", stageX=x, stageY=y, mag=vm, res=p["verify_res"], dwell=p["verify_dwell"])
            img, ro = self.frame("zoom")
            self.sightings.append(self.seen_again(img, ro, (x, y)))
            return x, y, None
        n = max(1, int(math.ceil(math.log(vm / p["survey_mag"]) / math.log(p["zoom_step_max"]) - 1e-9)))
        for m in np.geomspace(p["survey_mag"], vm, n + 1)[1:]:
            self.write("zoom", stageX=x, stageY=y, mag=float(m), res=p["verify_res"], dwell=p["verify_dwell"])
            img, ro = self.frame("zoom")
            zp = float(ro.get("pixel", 0.127 / m / img.shape[1]))
            again = self.seen_again(img, ro, (x, y))
            self.sightings.append(again)
            r = locate_in_zoom(img, zp, (x, y), ref["img"], ref["pixel"], ref["xy"], ref["uv"])
            du, dv = r["shift_px"]
            u = r["u"] - (du if (not r["det"][0] or r["alias"][0] > 0.9) else 0.0)
            v = r["v"] - (dv if (not r["det"][1] or r["alias"][1] > 0.9) else 0.0)
            self.log.append({"zoom": round(float(m)), "ncc": round(float(r["ncc"]), 3), "det": r["det"],
                             "shift_px": (round(du, 2), round(dv, 2))})
            nx, ny = x - (u - (img.shape[1] - 1) / 2.0) * zp, y - (v - (img.shape[0] - 1) / 2.0) * zp
            if again is not None and not again["cut"]:          # seen directly: better than the pattern match
                nx, ny = again["x"], again["y"]
                u, v = (x - nx) / zp + (img.shape[1] - 1) / 2.0, (y - ny) / zp + (img.shape[0] - 1) / 2.0
            ref = {"img": img, "pixel": zp, "xy": (x, y), "uv": (u, v)}
            x, y = nx, ny
        return x, y, ref

    def relocate(self, img: np.ndarray, ro: dict[str, Any], xy: tuple[float, float],
                 ref: dict[str, Any]) -> tuple[float, float]:
        """Stage position that centres the candidate, read from ``img`` (taken at ``xy``) against ``ref``."""
        from ..recog.reference import locate_in_zoom  # noqa: PLC0415

        zp = float(ro.get("pixel", ref["pixel"]))
        r = locate_in_zoom(img, zp, xy, ref["img"], ref["pixel"], ref["xy"], ref["uv"])
        du, dv = r["shift_px"]
        u = r["u"] - (du if (not r["det"][0] or r["alias"][0] > 0.9) else 0.0)
        v = r["v"] - (dv if (not r["det"][1] or r["alias"][1] > 0.9) else 0.0)
        self.log.append({"relocate": True, "ncc": round(float(r["ncc"]), 3), "det": r["det"],
                         "shift_px": (round(du, 2), round(dv, 2))})
        if float(r["ncc"]) < float(self.p.get("relocate_min_ncc") or 0.0):
            return xy
        return xy[0] - (u - (img.shape[1] - 1) / 2.0) * zp, xy[1] - (v - (img.shape[0] - 1) / 2.0) * zp

    def run(self) -> None:
        p, s = self.p, self.s
        if self.task.id not in LOCATE:
            raise PolicyUnsupported(self.task.id)
        if self.mode != "adam":
            tiles = self.tiles()
            self.align_and_first_tile(tiles)
            if float(p["comb_overview_mag"]) > 0:
                tiles = self.comb_tiles(tiles)
            self.golden_survey_tiles = len(tiles)
            return self.golden_run(tiles)
        tiles = self.tiles()
        self.align_and_first_tile(tiles)
        cands = self.survey(tiles)
        for cand in cands:
            if self.actions_left() <= p["reserve_actions"] + p["fine_focus_points"] + 2 or self.time_left() < 30:
                break
            hit = self.zoom_and_centre(cand)
            if hit is None:
                continue
            sharp_ok = self.fine_focus()
            self.focused = True
            self.stig()
            # final recentre carries the best focus (one write), then one confirming frame
            self.write("verify", stageX=hit["x"], stageY=hit["y"])
            img, _ = self.frame("verify")
            c = self.detect(img, hit["mag"])
            if c.snr < p["verify_snr"] or not sharp_ok:
                continue
            x, y = hit["x"] + c.delta_stage_x_m, hit["y"] + c.delta_stage_y_m
            if math.hypot(c.delta_stage_x_m, c.delta_stage_y_m) > 0.5 * self.tol:
                if self.actions_left() <= 2:
                    continue
                self.write("verify", stageX=x, stageY=y)
                self.frame("verify")
            s.phase = "submit"
            s.submit(x=x, y=y)
            return
        # no confirmed candidate: give up rather than guess


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    p = {**DEFAULTS, **(params or {})}
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown nj_fsm parameters {sorted(unknown)}")
    r = _Run(session, task, p)
    session.policy_log = r.log          # detector decisions, saved by the rehearsal
    try:
        r.run()
    except RunOver:
        raise
