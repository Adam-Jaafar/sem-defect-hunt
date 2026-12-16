"""Survey-to-metrology routing for the metalens, using detector content only.

ETD contrast is signed relative to the surrounding patterned substrate. Coincident
sites across views are fused in stage coordinates. A survey identifies a region
to inspect, never a validated target.
"""

import math

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..v6 import array, taper

MISSING, FILM, TAPER = array.MISSING, array.FILM, array.TAPER


def _a(gray):
    a = np.asarray(gray)
    if a.ndim != 2 or min(a.shape) < 16 or a.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected a grayscale detector frame")
    return a if a.dtype == np.uint8 else (a >> 8).astype(np.uint8)


def _regions(a, p, task):
    """Separate the patterned circular aperture and the square reference array."""
    z = cv2.GaussianBlur(a.astype(np.float32), (0, 0), 1.7)
    median = float(np.median(z[::3, ::3]))
    contrast = max(4.0, float(np.percentile(z[::3, ::3], 97) - median))
    boundaries = []
    for offset in (0.40, 0.58):
        mask = (z > median + offset * contrast).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            area = cv2.contourArea(c)
            (x, y), r = cv2.minEnclosingCircle(c)
            if r * p >= 80 and area > 0.67 * math.pi * r * r:
                boundaries.append((area, x, y, r))
            elif task == TAPER:
                i, j, w, h = cv2.boundingRect(c)
                d = p * (w + h) / 2
                if 34 < d < 95 and min(w, h) > 0.75 * max(w, h) and area > 0.67 * w * h:
                    score = (
                        0.4 * area / (w * h)
                        + 0.4 * min(w, h) / max(w, h)
                        + 0.2 * math.exp(-abs(d - 60) / 24)
                    )
                    yield score, i + w / 2, j + h / 2
    if task == TAPER or not boundaries:
        return
    _, x, y, r = max(boundaries)
    iy, ix = np.ogrid[: len(a), : a.shape[1]]
    inside = (ix - x) ** 2 + (iy - y) ** 2 < (0.93 * r) ** 2
    sign = 1 if task == FILM else -1
    for span in (27.0, 38.0):
        n = max(5, round(span / p)) | 1
        core = cv2.blur(z, (n, n))
        broad = cv2.blur(z, (3 * n, 3 * n))
        # Require a contrast step on every edge to avoid lens rings and scratches.
        ring = np.minimum.reduce(
            [
                sign * (z - np.roll(z, shift, axis))
                for shift in (-n, n)
                for axis in (0, 1)
            ]
        )
        scores = sign * (core - broad) + 0.65 * ring
        scores[~inside] = 0.0
        scores[:n] = scores[-n:] = scores[:, :n] = scores[:, -n:] = 0.0
        for _ in range(4):
            _, score, _, (u, v) = cv2.minMaxLoc(scores)
            if score < max(3.5, 0.24 * contrast):
                break
            yield score / contrast, u + 0.5, v + 0.5
            cv2.circle(scores, (u, v), int(1.8 * n), 0.0, -1)


def windows(surveys, task):
    """Return ranked (stage X, stage Y, field width) tuples in µm."""
    if task not in (MISSING, FILM, TAPER):
        raise ValueError("Unknown metalens task")
    sites = []
    for idx, frame in enumerate(surveys):
        a = _a(frame["gray"])
        h, w = a.shape
        p = float(frame.get("pixel_um", frame["hfw_um"] / w))
        if not math.isfinite(p) or p <= 0 or frame.get("tilt_deg", 0):
            raise ValueError("Use level surveys with calibrated pitch")
        for score, x, y in _regions(a, p, task):
            sx, sy = frame["x_um"] - (x - w / 2) * p, frame["y_um"] - (y - h / 2) * p
            if max(abs(sx), abs(sy)) <= 600:
                sites.append((float(score), float(sx), float(sy), idx))
    groups = []
    for score, x, y, idx in sorted(sites, reverse=True):
        group = next(
            (q for q in groups if math.hypot(x - q[0][1], y - q[0][2]) < 21.0), None
        )
        if group is None:
            groups.append([(score, x, y, idx)])
        elif all(o[3] != idx for o in group):
            group.append((score, x, y, idx))
    ranked = []
    for group in groups:
        total = sum(q[0] for q in group)
        x, y = [sum(q[0] * q[k] for q in group) / total for k in (1, 2)]
        ranked.append((total, x, y))
    return [
        (x, y, 5.6 if task == TAPER else 116.0)
        for _, x, y in sorted(ranked, reverse=True)[:6]
    ]


def _texture_support(a, fit, task):
    """Check local autocorrelation at the four edges when a spectral peak is weak.

    Divide smoothed contrast by raw spread to remove the first-order effect of
    shot noise. A bright film can have more raw noise than the periodic exterior.
    """
    x, y, s = fit.point.x, fit.point.y, fit.span_px
    n = min(56, int(0.17 * s))
    if n < 16:
        return 0
    sign = 1 if task == FILM else -1
    sides = 0
    for u, v in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        count = 0
        for k in (-0.25, 0, 0.25):
            pair = []
            for j in (-1, 1):
                d = s / 2 + j * (0.64 * n + 2)
                i, l = (
                    round(x + u * d + v * k * s - n / 2),
                    round(y + v * d + u * k * s - n / 2),
                )
                if i < 0 or l < 0 or i + n > a.shape[1] or l + n > a.shape[0]:
                    break
                roi = a[l : l + n, i : i + n].astype(np.float32)
                ratio = cv2.GaussianBlur(roi, (7, 7), 1.2).std() / max(
                    0.5, float(roi.std())
                )
                pair.append((roi.mean(), ratio))
            if len(pair) == 2:
                (mi, ri), (mo, ro) = pair
                if sign * (mi - mo) > 5 and ri < 0.39 and ro > max(0.4, 1.42 * ri):
                    count += 1
        sides += int(count >= 2)
    return sides


def _disks(a, tilt=0.0):
    """Measure apparent circular features and count mutually supported lattice sites."""
    z = cv2.GaussianBlur(a, (5, 5), 1.0)
    _, mask = cv2.threshold(z, 0, 255, cv2.THRESH_OTSU)
    disks = []
    c = math.cos(math.radians(tilt))
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            min(w, h) < 7
            or min(x, y, a.shape[1] - x - w, a.shape[0] - y - h) < 3
            or not 0.75 < h / (c * w) < 1.3
            or cv2.contourArea(contour) < 0.52 * w * h
        ):
            continue
        (u, v), axes, _ = cv2.fitEllipse(contour)
        disks.append((u, v, max(axes) / 2))
    if len(disks) < 6:
        return np.empty((0, 3)), 0.0
    ds = np.asarray(disks)
    ds = ds[abs(ds[:, 2] / np.median(ds[:, 2]) - 1) < 0.19]
    if len(ds) < 6:
        return np.empty((0, 3)), 0.0
    coords = ds[:, :2] / [1.0, c]
    tree = cKDTree(coords)
    neighbors = tree.query(coords, k=2)[0][:, 1]
    pitch = np.median(neighbors)
    if pitch < 2.05 * np.median(ds[:, 2]):
        return np.empty((0, 3)), 0.0
    aligned = sum(
        tree.query(coords + pitch * np.array(d))[0] < 0.14 * pitch
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1))
    )
    return ds[aligned >= 2], float(pitch)


def detect(gray, pixel_um, task):
    """Verify the level image, withholding any single-view sidewall angle."""
    a = _a(gray)
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("Invalid pixel pitch")
    x, y = (a.shape[1] - 1) / 2, (a.shape[0] - 1) / 2
    if task == TAPER:
        disks, period = _disks(a)
        ready = bool(len(disks) >= 6 and 0.15 < period * pixel_um < 1.3)
        if ready:
            x, y = map(
                float, min(disks, key=lambda d: math.hypot(d[0] - x, d[1] - y))[:2]
            )
        return dict(
            accepted=False,
            ready_for_tilt=ready,
            x=x,
            y=y,
            lattice_sites=len(disks),
            pitch_um=period * pixel_um,
            reason="Square lattice resolved. Need calibrated tilt views"
            if ready
            else "No resolved regular pillar lattice",
        )
    if task not in (FILM, MISSING):
        raise ValueError("Unknown metalens task")
    tentative = None
    for fit in array._fits(a, pixel_um, task):
        z = fit.point
        ok = array._supported(fit)
        extra = (
            not ok
            and fit.axis_error < 0.025
            and fit.edge_support >= 0.8
            and _texture_support(a, fit, task) == 4
        )
        if ok or extra:
            result = dict(
                accepted=True,
                x=z.x,
                y=z.y,
                score=z.score,
                reason=("Four matched texture changes. " if extra else "") + z.reason,
            )
            if task == FILM:
                result.update(value=fit.span_px * pixel_um, unit="um")
            return result
        if tentative is None:
            tentative = dict(
                accepted=False,
                x=z.x,
                y=z.y,
                refine=True,
                reason="A possible square lacks consistent texture support",
            )
    return tentative or dict(
        accepted=False, x=x, y=y, reason="No supported signed square"
    )


def _rim_test(a, pitch, tilt):
    """A nested ring resembles an end disk only if it shows height parallax."""
    disks, period = _disks(a, tilt)
    required = 0.6 * math.sin(math.radians(tilt)) / pitch
    offsets = []
    radii = []
    for x, y, r in disks[:80]:
        n = int(math.ceil(r * 1.12))
        u, v = round(x) - n, round(y) - n
        if min(u, v) < 0 or u + 2 * n + 1 > a.shape[1] or v + 2 * n + 1 > a.shape[0]:
            continue
        roi = a[v : v + 2 * n + 1, u : u + 2 * n + 1].astype(np.float32)
        im = cv2.GaussianBlur(roi, (5, 5), 1.0)
        yy, xx = np.indices(im.shape)
        radius = np.hypot(xx + u - x, (yy + v - y) / math.cos(math.radians(tilt))) / r
        base = np.median(im[radius < 0.3])
        high = np.percentile(im[(radius > 0.3) & (radius < 0.96)], 90)
        if high - base < 12:
            continue
        binary = (im > 0.5 * (base + high)).astype(np.uint8)
        cs, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if hierarchy is None:
            continue
        for c, node in zip(cs, hierarchy[0]):
            if (
                node[3] < 0
                or len(c) < 12
                or cv2.contourArea(c) < 0.05 * math.pi * r * r
            ):
                continue
            (cx, cy), axes, _ = cv2.fitEllipse(c)
            if max(axes) > 1.8 * r or abs(cx + u - x) > 0.2 * r:
                continue
            offsets.append(float(y - cy - v))
            radii.append(float(max(axes) / 2))
            break
    return dict(
        tilt_deg=tilt,
        lattice_sites=len(disks),
        pitch_um=period * pitch,
        nested_centers=len(offsets),
        required_sep_px=required,
        observed_sep_px=float(np.median(offsets)) if offsets else None,
    )


def verify_taper(level, view30, view45, pixel_um):
    """Verify three registered images. Never interpret a contrast ring as a base."""
    a, b, c = map(_a, (level, view30, view45))
    p = np.atleast_1d(np.asarray(pixel_um, dtype=float))
    if p.shape == (1,):
        p = np.repeat(p, 3)
    if (
        p.shape != (3,)
        or not np.isfinite(p).all()
        or min(p) <= 0
        or max(p) > 1.01 * min(p)
    ):
        raise ValueError("Need three matched calibrated pixel sizes")
    level_check = detect(a, float(p[0]), TAPER)
    if not level_check["ready_for_tilt"]:
        return level_check
    result = taper.verify_pair(b, c, tuple(p[1:]))
    result["lattice_sites"] = level_check["lattice_sites"]
    if not result["accepted"]:
        checks = [
            _rim_test(im, float(step), ang)
            for im, step, ang in zip((a, b, c), p, (0, 30, 45))
        ]
        result["rim_evidence"] = checks
        result["reason"] += ". Top and base rims cannot be independently identified"
    return result
