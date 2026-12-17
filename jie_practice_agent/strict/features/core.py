"""Shared image helpers: scaling, streak removal, robust statistics, components, registration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage as ndi

FULL_SCALE = 65535.0
WIDTH, HEIGHT = 1024, 768
# Optical centre of the frame in pixel-centre coordinates (pixel (0, 0) is the centre of the first pixel).
# Measured: frames of one stage position at 150x, 500x and 1500x register with zero offset for this centre,
# and with (ratio - 1) / 2 pixels of offset for (512, 384).
CENTRE_U, CENTRE_V = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0


@dataclass
class Candidate:
    """One possible target. ``u``, ``v`` are pixels of the 1024 x 768 frame; ``dx_m``, ``dy_m`` is the
    stage step that centres it (levelled scan); ``size_m`` its extent; ``score`` in [0, 1] is the
    confidence that it is the wanted kind of object (not a calibrated probability)."""

    u: float
    v: float
    dx_m: float
    dy_m: float
    size_m: float
    score: float
    kind: str
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class Measurement:
    value: float            # SI
    sigma_rel: float        # estimated relative standard uncertainty
    ok: bool
    reason: str = ""
    info: dict[str, Any] = field(default_factory=dict)


def as_float(frame: np.ndarray) -> np.ndarray:
    """Frame as float32 in [0, 1] (uint16 full scale, uint8 full scale, or float passed through)."""
    a = np.asarray(frame)
    if a.dtype == np.uint16:
        return a.astype(np.float32) / FULL_SCALE
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    return a / FULL_SCALE if a.max(initial=0.0) > 1.5 else a


def native_step(a: np.ndarray) -> int:
    """Pixel replication factor of a frame scanned below 1024 x 768 (512 x 384 arrives as 2 x 2 blocks)."""
    for k in (8, 4, 2):
        b = a[: a.shape[0] // k * k, : a.shape[1] // k * k]
        blk = b.reshape(b.shape[0] // k, k, b.shape[1] // k, k)
        if np.all(blk == blk[:, :1, :, :1]):
            return k
    return 1


def destreak(a: np.ndarray, step: int = 1) -> np.ndarray:
    """Remove the short horizontal line-noise streaks (one scan line high, 5 to 60 pixels long).

    A streak is brighter (or darker) than both vertical neighbours; the median over three scan
    lines removes it and keeps edges. ``step`` is the pixel replication factor of the frame.
    """
    if step > 1:
        b = a[::step, ::step]
        b = ndi.median_filter(b, size=(3, 1), mode="nearest")
        return np.repeat(np.repeat(b, step, 0), step, 1)[: a.shape[0], : a.shape[1]]
    return ndi.median_filter(a, size=(3, 1), mode="nearest")


def robust_sigma(a: np.ndarray) -> float:
    m = np.median(a)
    return float(1.4826 * np.median(np.abs(a - m)))


def noise_sigma(a: np.ndarray) -> float:
    """Pixel noise from the horizontal second difference (insensitive to slow structure)."""
    d = a[:, 2:] - 2.0 * a[:, 1:-1] + a[:, :-2]
    return robust_sigma(d) / math.sqrt(6.0)


def stage_delta(u: float, v: float, pixel_m: float) -> tuple[float, float]:
    """Stage step that brings pixel (u, v) to the image centre (levelled scan)."""
    return (-(u - CENTRE_U) * pixel_m, -(v - CENTRE_V) * pixel_m)


@dataclass
class Blob:
    label: int
    n: int                  # pixels
    u: float
    v: float
    w: int
    h: int
    fill: float             # n / (w h): pi/4 for an ellipse, 1 for an axis-parallel rectangle
    aspect: float           # long / short axis from second moments
    solidity: float         # n / (4 pi sqrt(det cov)): 1 for a filled ellipse, lower for rings and stars
    eq_diam_px: float
    touches_border: bool
    sl: tuple


def blobs(mask: np.ndarray, min_px: int = 4, fill_holes: bool = True) -> tuple[np.ndarray, list[Blob]]:
    """Connected components (8-connected) with shape descriptors."""
    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    lab, n = ndi.label(mask, structure=np.ones((3, 3), bool))
    out: list[Blob] = []
    H, W = mask.shape
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = lab[sl] == i
        npx = int(m.sum())
        if npx < min_px:
            continue
        yy, xx = np.nonzero(m)
        cy, cx = yy.mean(), xx.mean()
        h, w = m.shape
        if npx >= 3:
            cov = np.cov(np.vstack([xx, yy])) + np.eye(2) / 12.0
            ev = np.linalg.eigvalsh(cov)
            aspect = float(math.sqrt(ev[1] / max(ev[0], 1e-9)))
            solidity = float(npx / (4.0 * math.pi * math.sqrt(max(ev[0] * ev[1], 1e-12))))
        else:
            aspect, solidity = 1.0, 1.0
        out.append(Blob(i, npx, cx + sl[1].start, cy + sl[0].start, w, h, npx / float(w * h), aspect, solidity,
                        2.0 * math.sqrt(npx / math.pi),
                        sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == H or sl[1].stop == W, sl))
    return lab, out


def phase_shift(ref: np.ndarray, img: np.ndarray, max_shift: float | None = None) -> tuple[float, float, float]:
    """Translation (du, dv) [px] such that img(u, v) ~ ref(u - du, v - dv), and the peak height (0..1).

    Phase correlation with a Hann window and a parabolic sub-pixel peak. ``max_shift`` limits the search.
    """
    a = ref.astype(np.float64)
    b = img.astype(np.float64)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.rfft2((a - a.mean()) * win)
    fb = np.fft.rfft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9 * np.abs(r).max() + 1e-30
    c = np.fft.irfft2(r, s=a.shape)
    h, w = c.shape
    if max_shift is not None:
        m = int(max_shift)
        keep = np.zeros_like(c, bool)
        keep[:m + 1, :m + 1] = keep[:m + 1, -m:] = keep[-m:, :m + 1] = keep[-m:, -m:] = True
        c = np.where(keep, c, -1.0)
    v, u = np.unravel_index(np.argmax(c), c.shape)

    def sub(cm: float, c0: float, cp: float) -> float:
        den = cm - 2.0 * c0 + cp
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (cm - cp) / den, -0.5, 0.5))

    du = u + sub(c[v, (u - 1) % w], c[v, u], c[v, (u + 1) % w])
    dv = v + sub(c[(v - 1) % h, u], c[v, u], c[(v + 1) % h, u])
    du = du - w if du > w / 2 else du
    dv = dv - h if dv > h / 2 else dv
    return float(du), float(dv), float(c[v, u])


def shift_image(a: np.ndarray, du: float, dv: float, order: int = 1) -> np.ndarray:
    """a moved by (du, dv) pixels (content moves right / down for positive values)."""
    return ndi.shift(a, (dv, du), order=order, mode="nearest")


def xcorr_shift(ref: np.ndarray, img: np.ndarray, max_shift: float = 60.0) -> tuple[float, float, float]:
    """Translation (du, dv) [px] such that img(u, v) ~ ref(u - du, v - dv), by plain cross-correlation.

    Unlike phase correlation the spectrum is not whitened, so it stays reliable when the two images differ
    in resolution, detector or noise (reference rendered from a coarser frame). The third value is the
    normalised correlation coefficient at the peak (-1..1). Search limited to +-max_shift pixels.
    """
    a = ref.astype(np.float64) - float(np.mean(ref))
    b = img.astype(np.float64) - float(np.mean(img))
    c = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape)
    h, w = c.shape
    m = int(max_shift)
    keep = np.zeros_like(c, bool)
    keep[:m + 1, :m + 1] = keep[:m + 1, -m:] = keep[-m:, :m + 1] = keep[-m:, -m:] = True
    cm = np.where(keep, c, -np.inf)
    v, u = np.unravel_index(np.argmax(cm), c.shape)

    def sub(lo: float, mid: float, hi: float) -> float:
        den = lo - 2.0 * mid + hi
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5))

    du = u + sub(c[v, (u - 1) % w], c[v, u], c[v, (u + 1) % w])
    dv = v + sub(c[(v - 1) % h, u], c[v, u], c[(v + 1) % h, u])
    du = du - w if du > w / 2 else du
    dv = dv - h if dv > h / 2 else dv
    ncc = float(c[v, u] / (math.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-12))
    return float(du), float(dv), ncc


def xcorr_shift_info(ref: np.ndarray, img: np.ndarray, max_shift: float = 60.0, probe: int = 3) -> dict:
    """Cross-correlation shift with a statement of how well each axis is determined.

    Returns du, dv, ncc as ``xcorr_shift`` and
      kappa_u, kappa_v : relative drop of the correlation ``probe`` pixels away from the peak along u and v
                         (0 = flat: the pattern does not constrain that axis; lines along v give kappa_v = 0);
      det_u, det_v     : correlation at least 0.1 and kappa >= 0.08: the pattern constrains that axis;
      ok_u, ok_v       : det and no competing peak along that axis (unique, not only modulo a pitch);
      alias_u, alias_v : height of the strongest other maximum along that axis relative to the peak
                         (near 1 for a periodic pattern: the shift is known only modulo the pitch);
      n_alias          : number of maxima within 10 % of the highest.
    Among maxima within 10 % of the highest, the one nearest to zero shift is taken (the stage error is small).
    The noise of the two images is independent, so it does not contribute to the correlation or its curvature.
    """
    a = ref.astype(np.float64) - float(np.mean(ref))
    b = img.astype(np.float64) - float(np.mean(img))
    c = np.fft.irfft2(np.fft.rfft2(b) * np.conj(np.fft.rfft2(a)), s=a.shape)
    h, w = c.shape
    m = int(max(max_shift, probe + 1))
    # window of shifts [-m, m] x [-m, m], centre at index (m, m)
    win = np.roll(np.roll(c, m, axis=0), m, axis=1)[: 2 * m + 1, : 2 * m + 1]
    top = float(win.max())
    if top <= 0:
        return {"du": 0.0, "dv": 0.0, "ncc": 0.0, "kappa_u": 0.0, "kappa_v": 0.0, "ok_u": False, "ok_v": False,
                "det_u": False, "det_v": False,
                "alias_u": 1.0, "alias_v": 1.0, "n_alias": 0}
    loc = (win == ndi.maximum_filter(win, size=2 * probe + 1)) & (win >= 0.9 * top)
    ys, xs = np.nonzero(loc)
    k = int(np.argmin((ys - m) ** 2 + (xs - m) ** 2))
    v0, u0 = int(ys[k]), int(xs[k])
    c0 = float(win[v0, u0])

    def at(v: int, u: int) -> float:
        return float(c[(v - m) % h, (u - m) % w])

    def sub(lo: float, mid: float, hi: float) -> float:
        den = lo - 2.0 * mid + hi
        return 0.0 if abs(den) < 1e-12 else float(np.clip(0.5 * (lo - hi) / den, -0.5, 0.5))

    du = (u0 - m) + sub(at(v0, u0 - 1), c0, at(v0, u0 + 1))
    dv = (v0 - m) + sub(at(v0 - 1, u0), c0, at(v0 + 1, u0))
    kap_u = 1.0 - 0.5 * (at(v0, u0 - probe) + at(v0, u0 + probe)) / c0
    kap_v = 1.0 - 0.5 * (at(v0 - probe, u0) + at(v0 + probe, u0)) / c0
    row, col = win[v0, :].copy(), win[:, u0].copy()
    row[max(0, u0 - 2 * probe): u0 + 2 * probe + 1] = -np.inf
    col[max(0, v0 - 2 * probe): v0 + 2 * probe + 1] = -np.inf
    # a competing maximum must be a local maximum of the line, not the slope of the main peak
    def other(line: np.ndarray, full: np.ndarray) -> float:
        best = 0.0
        for i in range(1, full.size - 1):
            if np.isfinite(line[i]) and full[i] >= full[i - 1] and full[i] >= full[i + 1]:
                best = max(best, float(full[i]))
        return best / c0
    alias_u, alias_v = other(row, win[v0, :]), other(col, win[:, u0])
    ncc = float(c0 / (math.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-12))
    det_u, det_v = bool(ncc >= 0.1 and kap_u >= 0.08), bool(ncc >= 0.1 and kap_v >= 0.08)
    return {"du": float(du), "dv": float(dv), "ncc": ncc, "kappa_u": float(kap_u), "kappa_v": float(kap_v),
            "det_u": det_u, "det_v": det_v,                       # the pattern constrains this axis at all
            "ok_u": bool(det_u and alias_u < 0.9), "ok_v": bool(det_v and alias_v < 0.9),   # and uniquely
            "alias_u": float(alias_u), "alias_v": float(alias_v), "n_alias": int(len(ys))}
