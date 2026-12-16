"""Detect signed square interruptions of a textured, level metalens field.

The image may contain a projected periodic pattern whose raw variance is below
that of a bright uniform patch. Test spectral concentration locally, allowing
the rings outside the square to change orientation and period across the field.
Only the detector image, its pixel pitch, and the requested task enter here.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from ..v5.experts import Candidate, propose as v5_propose


MISSING = "missing_pillars"
FILM = "unetched_film"
TAPER = "pillar_taper"


@dataclass(frozen=True)
class _Square:
    point: Candidate
    span_px: float
    axis_error: float
    edge_support: float
    inner_periodicity: float
    outer_periodicity: float


def _input(gray, pixel_um, task):
    a = np.asarray(gray)
    if a.dtype != np.uint8 or a.ndim != 2 or min(a.shape) < 8:
        raise ValueError(
            "Expected a 2D 8-bit detector frame at least 8 pixels wide and tall"
        )
    if not (np.isfinite(pixel_um) and pixel_um > 0):
        raise ValueError("Expected a positive calibrated pixel pitch in µm")
    if task not in (MISSING, FILM, TAPER):
        raise ValueError("Expected missing_pillars, unetched_film or pillar_taper")
    return a


def _candidate_boxes(a, sign):
    blurred = cv2.GaussianBlur(a, (0, 0), 1.6)
    med = np.median(blurred[::3, ::3])
    contrast = sign * (blurred - med)
    # An adaptive high cut separates a square from adjacent dark rings.
    scale = np.percentile(contrast[::3, ::3], 98)
    if scale < 6:
        return
    for level in (max(6, 0.65 * scale), max(5, 0.45 * scale), max(4, 0.18 * scale)):
        mask = (contrast > level).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for contour in cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]:
            x, y, w, h = cv2.boundingRect(contour)
            if min(w, h) < 18 or max(w, h) > 1.20 * min(w, h):
                continue
            if cv2.contourArea(contour) < 0.76 * w * h:
                continue
            if min(x, y, a.shape[1] - x - w, a.shape[0] - y - h) < 5:
                continue
            yield x, y, w, h


def _fit_axis(a, x, y, w, h):
    """Locate both intensity steps along five parallel, independent strips."""
    margin = min(max(5, round(0.10 * w)), x, a.shape[1] - x - w)
    if margin < 4:
        return None
    lo = x - margin
    crop = a[y + h // 8 : y + h - h // 8, lo : x + w + margin]
    strip = len(crop) // 5
    profiles = np.median(crop[: 5 * strip].reshape(5, strip, -1), axis=1)
    edges, supports, deltas = [], [], []
    for p in (profiles, profiles[:, ::-1]):
        segment = p[:, : 2 * margin]
        delta = np.median(segment[:, margin + margin // 2 :], axis=1) - np.median(
            segment[:, : margin // 2], axis=1
        )
        if np.median(delta) < 6:
            return None
        grad = np.diff(cv2.GaussianBlur(segment, (5, 1), 0.74), axis=1)
        k = np.argmax(grad, axis=1)
        i = np.arange(len(k))
        j = k.clip(1, grad.shape[1] - 2)
        l, m, r = grad[i, j - 1], grad[i, j], grad[i, j + 1]
        offset = np.clip(0.5 * (r - l) / np.maximum(0.1, 2 * m - r - l), -0.5, 0.5)
        edge = k + offset + 0.5
        loc = np.median(edge)
        support = (np.abs(edge - loc) <= max(1.5, 0.018 * w)) & (delta > 4) & (m > 2)
        if support.sum() < 3:
            return None
        edges.append(float(np.median(edge[support])))
        supports.append(float(support.mean()))
        deltas.append(float(np.median(delta[support])))
    return lo + edges[0], x + w + margin - 1 - edges[1], min(supports), min(deltas)


def _spectral_test(a, cx, cy, side):
    """Compare local periodic peak power inside the square and around it."""
    n = max(12, min(36, int(side * 0.35)))
    patches = []
    for v in (-0.20, 0.20):
        for u in (-0.20, 0.20):
            x, y = round(cx + u * side - n / 2), round(cy + v * side - n / 2)
            patches.append(a[y : y + n, x : x + n])
    for direction in (-1, 1):
        gap = direction * (side / 2 + 3 + n / 2)
        for pos in (-0.32, 0, 0.32):
            for u, v in ((gap, pos * side), (pos * side, gap)):
                x, y = round(cx + u - n / 2), round(cy + v - n / 2)
                if 0 <= x <= a.shape[1] - n and 0 <= y <= a.shape[0] - n:
                    patches.append(a[y : y + n, x : x + n])
    if len(patches) < 7:
        return 1.0, 0.0
    window = np.hanning(n)
    window = window[:, None] * window
    patches = np.stack(patches)
    patches = patches - (patches * window).sum((1, 2), keepdims=True) / window.sum()
    power = np.abs(np.fft.fft2(patches * window)) ** 2
    f = np.fft.fftfreq(n)
    radius = np.hypot(f[:, None], f)
    local = power[:, (radius >= 1.7 / n) & (radius < 0.43)]
    ratio = local.max(1) / np.maximum(1, power.sum((1, 2)))
    return float(np.median(ratio[:4])), float(np.median(ratio[4:]))


def _fits(a, pixel_um, task):
    sign = 1 if task == FILM else -1
    a = a.astype(np.float32)
    signed = a * sign
    hits = []
    for x, y, w, h in _candidate_boxes(a, sign):
        if any(
            math.hypot(f.point.x - x - w / 2, f.point.y - y - h / 2) < 0.15 * f.span_px
            for f in hits
        ):
            continue
        horizontal = _fit_axis(signed, x, y, w, h)
        vertical = _fit_axis(signed.T, y, x, h, w)
        if not (horizontal and vertical):
            continue
        left, right, sh, dh = horizontal
        top, bottom, sv, dv = vertical
        cx, cy = (left + right) / 2, (top + bottom) / 2
        width, height = right - left, bottom - top
        side = 0.5 * (width + height)
        mismatch = abs(width - height) / side
        if mismatch > 0.10:
            continue
        inner, outer = _spectral_test(signed, cx, cy, side)
        support = (sh + sv) / 2
        quality = (
            0.45 * support
            + 0.3 * max(0.0, 1 - 10 * mismatch)
            + 0.25 * min(1.0, outer / max(0.001, 2 * inner))
        )
        reason = "bright film" if task == FILM else "dark missing-pillar patch"
        reason += (
            f" with {width * pixel_um:.3f} × {height * pixel_um:.3f} µm opposed spans, "
            f"minimum step {min(dh, dv):.1f}, periodic peak inside/outside {inner:.4f}/{outer:.4f}"
        )
        hits.append(
            _Square(
                Candidate(cx, cy, quality, reason),
                side,
                mismatch,
                support,
                inner,
                outer,
            )
        )
    return sorted(hits, key=lambda f: -f.point.score)


def _supported(f):
    return (
        f.span_px >= 30
        and f.axis_error <= 0.05
        and f.edge_support >= 0.70
        and f.outer_periodicity >= 1.5 * f.inner_periodicity
        and f.outer_periodicity > 0.01
    )


def propose(gray, pixel_um, task):
    """Return possible sites. Verification independently requires texture and edge support."""
    a = _input(gray, pixel_um, task)
    if task == TAPER:
        return v5_propose(a, pixel_um, task)
    return [f.point for f in _fits(a, pixel_um, task)]


def verify(gray, pixel_um, task, x, y):
    """Re-fit locally in a calibrated image. Distances are measured in zero-based pixel centres."""
    a = _input(gray, pixel_um, task)
    if not np.isfinite([x, y]).all():
        raise ValueError("Candidate coordinates must be finite")
    if task == TAPER:
        return dict(
            accepted=False,
            reason="Sidewall angle requires two calibrated tilted views",
            x=x,
            y=y,
        )

    def distance(f):
        return math.hypot(f.point.x - x, f.point.y - y)

    for f in sorted(_fits(a, pixel_um, task), key=distance):
        if distance(f) > max(3.0, 0.30 * f.span_px):
            continue
        c = f.point
        if not _supported(f):
            return dict(
                accepted=False,
                x=c.x,
                y=c.y,
                reason="Insufficient geometry or periodicity for " + c.reason,
            )
        result = dict(accepted=True, reason=c.reason, x=c.x, y=c.y, score=c.score)
        if task == FILM:
            result.update(value=f.span_px * pixel_um, unit="um")
        return result
    return dict(
        accepted=False, reason="No local square with four supported edges", x=x, y=y
    )
