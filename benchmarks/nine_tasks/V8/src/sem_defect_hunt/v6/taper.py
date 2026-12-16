"""Conservative goniometry for calibrated SEM images of upright 0.60 µm pillars.

The stage must tilt about horizontal X. Each array image must show the same
registered footprint at the same nominal magnification. A foreshortened cap
contains insufficient information to determine the wall slope. Reject it
before estimating a taper. No stage positions or known defect sizes are read.
"""

from dataclasses import dataclass
import math

import cv2
import numpy as np


HEIGHT_UM = 0.60


@dataclass(frozen=True)
class _Wall:
    x: float
    y: float
    width: float
    angle: float


def _fit_silhouette(mask, scale, theta, x, y):
    """Fit paired projected frustum tangents and independently check end spans."""
    h, w = mask.shape
    sine, cosine = math.sin(theta), math.cos(theta)
    axis = HEIGHT_UM * sine / scale
    mid = (h - 1) / 2
    rows = np.arange(math.ceil(mid - 0.31 * axis), math.floor(mid + 0.31 * axis) + 1)
    if len(rows) < 14 or not mask[rows].any(1).all():
        return None
    left = mask[rows].argmax(1)
    right = w - 1 - mask[rows, ::-1].argmax(1)
    if (right - left).min() < 6:
        return None
    sides = np.column_stack((left, right))
    slopes, offsets = np.polyfit(rows, sides, 1)
    residual = sides - (rows[:, None] * slopes + offsets)
    if max(residual.std(0)) > max(0.85, 0.018 * w):
        return None
    if slopes[0] * slopes[1] >= 0 or abs(slopes.sum()) > 0.22 * abs(
        slopes[1] - slopes[0]
    ):
        return None
    slope = 0.5 * abs(slopes[1] - slopes[0])
    # Tangent to the envelope of ellipses from circular cross sections.
    # m*sin(theta) = tan(alpha)*sqrt(1 + m²*cos²(theta)).
    tangent = slope * sine / math.hypot(1, slope * cosine)
    delta = HEIGHT_UM * tangent / scale
    if not 3 < delta < 0.45 * w:
        return None
    # Forward projection of both end disks and the axial displacement.
    predicted = axis + (w - delta) * cosine
    if abs(predicted - h) > max(2.0, 0.045 * predicted):
        return None
    return _Wall(float(x), float(y), float(w), math.atan(tangent))


def _inspect(a, pitch, tilt):
    theta = math.radians(tilt)
    sine, cosine = math.sin(theta), math.cos(theta)
    axis = HEIGHT_UM * sine / pitch
    smooth = cv2.GaussianBlur(a, (5, 5), 1.0)
    _, thresh = cv2.threshold(smooth, 0, 255, cv2.THRESH_OTSU)
    contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    ratios, spans, heights, fits = [], [], [], []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if min(x, y, a.shape[1] - x - w, a.shape[0] - y - h) < 4:
            continue
        if w < 10 or h < 7 or w * pitch > 1.2 or cv2.contourArea(c) < 0.4 * w * h:
            continue
        # The wider end sets w. Even a sharp cone spans at least
        # H sin(theta) + w cos(theta)/2 along the projection axis.
        lower = axis + 0.5 * w * cosine
        upper = axis + w * cosine
        ratios.append(h / lower)
        heights.append(h)
        spans.append(lower)
        if h < lower - 2 or h > upper + 2:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [c], -1, 1, cv2.FILLED, offset=(-x, -y))
        fit = _fit_silhouette(mask, pitch, theta, x + (w - 1) / 2, y + (h - 1) / 2)
        if fit:
            fits.append(fit)

    def median(a):
        return float(np.median(a)) if len(a) else None

    return fits, dict(
        tilt_deg=float(tilt),
        objects=len(ratios),
        supported=len(fits),
        median_span_px=median(heights),
        median_required_min_px=median(spans),
        median_span_fraction=median(ratios),
    )


def verify_pair(gray1, gray2, pixel_um, tilts_deg=(30, 45)):
    """Return angle in radians only for at least three repeatable matched profiles.

    Accept a shared pitch or two slightly different calibrated pitches (≤1%
    mismatch). Account for foreshortening and require registration vertically
    to within a pillar height and horizontally to a fraction of the width.
    """
    a, b = np.asarray(gray1), np.asarray(gray2)
    if any(v.dtype != np.uint8 or v.ndim != 2 or min(v.shape) < 8 for v in (a, b)):
        raise ValueError("Expected two single-channel, 8-bit detector frames")
    cx, cy = (a.shape[1] - 1) / 2, (a.shape[0] - 1) / 2
    result = dict(accepted=False, x=cx, y=cy)

    def reject(reason):
        return dict(**result, reason=reason)

    if a.shape != b.shape:
        return reject("Tilt views must have matching detector dimensions")
    pitches = np.atleast_1d(np.asarray(pixel_um, dtype=float))
    if pitches.shape == (1,):
        pitches = np.repeat(pitches, 2)
    if (
        pitches.shape != (2,)
        or not np.isfinite(pitches).all()
        or min(pitches) <= 0
        or max(pitches) > 1.01 * min(pitches)
    ):
        return reject("Require two positive calibrated pixel sizes within 1%")
    angles = np.asarray(tilts_deg, dtype=float)
    if (
        angles.shape != (2,)
        or not np.isfinite(angles).all()
        or min(angles) < 15
        or max(angles) > 80
        or abs(angles[0] - angles[1]) < 8
    ):
        return reject("Require two distinct calibrated nonzero tilt angles")
    radians = np.deg2rad(angles)
    if min(HEIGHT_UM * np.sin(radians) / pitches) < 24:
        return reject("Projected pillar height is under-resolved")
    if np.array_equal(a, b):
        return reject("Repeated detector frame")
    f, d = _inspect(a, pitches[0], angles[0])
    g, e = _inspect(b, pitches[1], angles[1])
    result["views"] = [d, e]
    if min(len(f), len(g)) < 3:
        return reject(
            "Insufficient isolated pillars with projected height and opposed sidewalls"
        )

    # Map each silhouette midpoint to a footprint line at the reference plane.
    # In this microscope positive height projects upward under positive tilt.
    def footprint(v, j):
        return (
            (v.x - cx) * pitches[j],
            ((v.y - cy) * pitches[j] + 0.5 * HEIGHT_UM * math.sin(radians[j]))
            / math.cos(radians[j]),
        )

    matches = []
    for u in f:
        pairs = []
        for i, v in enumerate(g):
            w, z = u.width * pitches[0], v.width * pitches[1]
            if abs(w - z) > 0.08 * min(w, z):
                continue
            distance = math.dist(footprint(u, 0), footprint(v, 1))
            if distance < 0.25 * min(w, z):
                pairs.append((i, v))
        if len(pairs) != 1:
            continue
        i, v = pairs[0]
        if abs(u.angle - v.angle) > 0.12 * min(u.angle, v.angle):
            continue
        matches.append((i, 0.5 * (v.angle + u.angle)))
    if len(matches) < 3 or len({i for i, _ in matches}) != len(matches):
        return reject("Require three uniquely paired, mutually consistent sidewalls")
    estimates = np.array([t for _, t in matches])
    angle = float(np.median(estimates))
    if np.max(abs(estimates - angle)) > 0.12 * angle:
        return reject("Wall slope changes across pillars")
    return dict(
        accepted=True,
        x=cx,
        y=cy,
        value=angle,
        unit="rad",
        views=result["views"],
        reason=f"Matched opposed sidewalls on {len(matches)} pillars at two tilts",
    )
