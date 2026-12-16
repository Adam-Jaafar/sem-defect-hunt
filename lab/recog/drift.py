"""Charge drift of the image: its magnitude from the readouts, its direction from two frames of one field, and the
corrected position of an answer.

A charging specimen deflects the beam. The whole image moves along one direction that is fixed for the session, by an
amount that grows with the dose and decays while the beam is elsewhere (REPORT.md section 5.2). The viewer reports the
amount in the status text of the stage, ``readouts["panel"]["stageMeta"]``, e.g. "... · charge drift 13.8 µm".

Convention. For a frame taken at stage S with pixel size p, the stage that centres the content of pixel (u, v) is
S + stage_delta(u, v, p) (core.stage_delta). With drift magnitude d and unit direction n (stage coordinates) this
apparent position is the true one plus d * n:

    apparent = true + d * n,        true = apparent - d * n        (correct)

n is measured from two frames that show one place at different drift values d_a and d_b: the content moves in stage
coordinates by (d_b - d_a) * n (estimate_direction). The magnitude to use in ``correct`` is the one of the frame the
position was read from, not the one at the moment of submission.

    d = parse_drift(readouts)                                   # metres, 0.0 when the viewer shows none, None if unknown
    n = estimate_direction([((img_a, ro_a), (img_b, ro_b)), ...])   # unit vector or None
    x, y = correct(x, y, ro_of_that_frame, n)
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Sequence

import numpy as np
from scipy import ndimage as ndi

from .core import CENTRE_U, CENTRE_V, as_float, xcorr_shift_info

_UNITS = {"pm": 1e-12, "nm": 1e-9, "µm": 1e-6, "μm": 1e-6, "um": 1e-6, "mm": 1e-3, "m": 1.0}
_RX = re.compile(r"charge\s+drift\s*[:=]?\s*([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)\s*(pm|nm|µm|μm|um|mm|m)(?![a-z])",
                 re.IGNORECASE)


def parse_drift(readouts: Any) -> float | None:
    """Charge drift [m] from the status texts of the readouts.

    0.0 when the stage status text is there without a drift (the viewer omits it below its display threshold); None when
    the readouts carry no status text at all, so nothing is known."""
    if not isinstance(readouts, dict):
        return None
    panel = readouts.get("panel")
    if isinstance(panel, str):
        texts = [panel]
    elif isinstance(panel, dict):
        first = panel.get("stageMeta")
        texts = [first] + [v for k, v in panel.items() if k != "stageMeta"]
    else:
        return None
    for t in texts:
        if not isinstance(t, str):
            continue
        m = _RX.search(t)
        if m:
            unit = m.group(2)
            scale = _UNITS.get(unit, _UNITS.get(unit.lower()))
            if scale is None:
                continue
            return abs(float(m.group(1).replace(",", "."))) * scale
    stage = panel.get("stageMeta") if isinstance(panel, dict) else panel
    if isinstance(stage, str) and stage.strip():
        return 0.0
    return None


def _frame_geometry(readouts: dict) -> tuple[float, float, float] | None:
    """(pixel [m], stage x [m], stage y [m]) of a frame from its readouts."""
    try:
        px = float(readouts["pixel"])
        st = readouts["stage"]
        return px, float(st["x"]), float(st["y"])
    except (KeyError, TypeError, ValueError):
        return None


def _edges(a: np.ndarray) -> np.ndarray:
    """Gradient magnitude of the frame smoothed over one pixel, normalised: the same for both signs of the contrast, so a
    field whose contrast inverted while it charged still registers."""
    s = ndi.gaussian_filter(a, 1.0)
    g = np.hypot(ndi.sobel(s, 0), ndi.sobel(s, 1))
    g -= float(np.median(g))
    sd = float(g.std())
    return g / sd if sd > 0 else g


def register(img_a: np.ndarray, ro_a: dict, img_b: np.ndarray, ro_b: dict, max_shift_m: float | None = None,
             min_size_px: int = 64) -> dict | None:
    """Apparent displacement [m, stage coordinates] of the content of frame b against frame a.

    Both frames are resampled onto one grid in stage coordinates at the coarser pixel size, over the part of the
    specimen both show, and their gradient images are cross-correlated. Returns None when the frames do not overlap by
    ``min_size_px`` grid pixels each way; otherwise a dict with shift_m (x, y), grid_m, ok (both axes determined and
    unique, not only modulo a pitch) and the correlation details."""
    ga, gb = _frame_geometry(ro_a), _frame_geometry(ro_b)
    if ga is None or gb is None:
        return None
    a = as_float(np.asarray(img_a))
    b = as_float(np.asarray(img_b))
    (pa, sax, say), (pb, sbx, sby) = ga, gb
    g = max(pa, pb)

    def extent(img, p, sx, sy):
        h, w = img.shape
        # apparent stage of pixel u: S - (u - cu) p   (decreasing in u)
        return (sx - (w - 1 - CENTRE_U) * p, sx + CENTRE_U * p, sy - (h - 1 - CENTRE_V) * p, sy + CENTRE_V * p)

    ea, eb = extent(a, pa, sax, say), extent(b, pb, sbx, sby)
    x_lo, x_hi = max(ea[0], eb[0]), min(ea[1], eb[1])
    y_lo, y_hi = max(ea[2], eb[2]), min(ea[3], eb[3])
    nx, ny = int((x_hi - x_lo) / g), int((y_hi - y_lo) / g)
    if nx < min_size_px or ny < min_size_px:
        return None
    # grid index i grows with u (apparent x decreasing), j with v
    gx = x_hi - (np.arange(nx) + 0.5) * g
    gy = y_hi - (np.arange(ny) + 0.5) * g

    def sample(img, p, sx, sy):
        src = img
        f = g / p
        if f > 1.2:
            src = ndi.gaussian_filter(img, 0.5 * f)
        u = CENTRE_U + (sx - gx) / p
        v = CENTRE_V + (sy - gy) / p
        vv, uu = np.meshgrid(v, u, indexing="ij")
        return ndi.map_coordinates(src, [vv, uu], order=1, mode="nearest")

    A = _edges(sample(a, pa, sax, say))
    B = _edges(sample(b, pb, sbx, sby))
    lim = 0.25 * min(nx, ny)
    if max_shift_m is not None:
        lim = min(lim, max_shift_m / g + 3.0)
    info = xcorr_shift_info(A, B, max_shift=max(4.0, lim))
    # the content at grid index i of A is at i + du in B; index grows as apparent stage decreases
    sx, sy = -info["du"] * g, -info["dv"] * g
    return {"shift_m": (sx, sy), "grid_m": g, "ok": bool(info["ok_u"] and info["ok_v"]), "ncc": info["ncc"],
            "alias_u": info["alias_u"], "alias_v": info["alias_v"], "size_px": (nx, ny)}


def estimate_direction_info(pairs: Iterable[Sequence], min_delta_px: float = 2.0, ratio_range: tuple[float, float] = (0.6, 1.5)) -> dict:
    """estimate_direction with its reasons: direction (or None), and per pair delta_m, shift_m, used and why."""
    acc = np.zeros(2)
    rows = []
    for pair in pairs:
        (img_a, ro_a), (img_b, ro_b) = pair
        da, db = parse_drift(ro_a), parse_drift(ro_b)
        row: dict[str, Any] = {"drift_a_m": da, "drift_b_m": db, "used": False}
        rows.append(row)
        if da is None or db is None:
            row["why"] = "no drift in the readouts"
            continue
        delta = db - da
        row["delta_m"] = delta
        ga, gb = _frame_geometry(ro_a), _frame_geometry(ro_b)
        if ga is None or gb is None:
            row["why"] = "no pixel size or stage in the readouts"
            continue
        g = max(ga[0], gb[0])
        if abs(delta) / g < min_delta_px:
            row["why"] = f"drift changed by {abs(delta) / g:.1f} px only"
            continue
        r = register(img_a, ro_a, img_b, ro_b, max_shift_m=1.6 * abs(delta) + 4 * g)
        if r is None:
            row["why"] = "the frames do not overlap"
            continue
        row.update(shift_m=r["shift_m"], ncc=r["ncc"], registered_ok=r["ok"])
        if not r["ok"]:
            row["why"] = "displacement not determined on both axes (featureless or periodic field)"
            continue
        s = np.array(r["shift_m"])
        ratio = float(np.hypot(*s)) / abs(delta)
        row["ratio"] = ratio
        if not (ratio_range[0] <= ratio <= ratio_range[1]):
            row["why"] = f"displacement {ratio:.2f} times the change of the drift"
            continue
        n = s / delta
        n /= np.hypot(*n)
        w = (delta / g) ** 2
        acc += w * n
        row.update(used=True, direction=(float(n[0]), float(n[1])), weight=w)
    norm = float(np.hypot(*acc))
    direction = (float(acc[0] / norm), float(acc[1] / norm)) if norm > 0 else None
    used = [r for r in rows if r["used"]]
    spread = None
    if direction is not None and len(used) > 1:
        spread = max(math.degrees(math.acos(max(-1.0, min(1.0, r["direction"][0] * direction[0] + r["direction"][1] * direction[1]))))
                     for r in used)
    return {"direction": direction, "pairs": rows, "n_used": len(used), "spread_deg": spread}


def estimate_direction(pairs: Iterable[Sequence], min_delta_px: float = 2.0) -> tuple[float, float] | None:
    """Unit drift direction (stage coordinates) from pairs ((img_a, readouts_a), (img_b, readouts_b)) of frames that show
    one place at different drift values; None when no pair determines it.

    A pair counts when its drift changed by at least ``min_delta_px`` grid pixels, its displacement is determined on both
    axes, and the displacement is 0.6 to 1.5 times the change of the drift. Pairs are weighted by the square of that
    change."""
    return estimate_direction_info(pairs, min_delta_px)["direction"]


def correct(x: float, y: float, readouts: Any, direction: Sequence[float] | None) -> tuple[float, float]:
    """True stage position of content that appeared at stage (x, y) in the frame of ``readouts``; unchanged when the
    direction or the drift is unknown."""
    if direction is None:
        return x, y
    d = parse_drift(readouts)
    if d is None or d == 0.0:
        return x, y
    nx, ny = float(direction[0]), float(direction[1])
    norm = math.hypot(nx, ny)
    if not norm > 0:
        return x, y
    return x - d * nx / norm, y - d * ny / norm
