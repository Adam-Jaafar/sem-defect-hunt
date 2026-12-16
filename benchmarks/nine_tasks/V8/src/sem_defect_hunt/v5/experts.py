"""Independent pixel checks for the nine tasks, using level, unrotated ETD images.

Coordinates are zero-based pixel centres. Scores are heuristics for ranking, never
probabilities or official verdicts. A bright compact anomaly alone cannot establish
an electrical contact. The circuit checks require the surrounding tracks too.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.signal import find_peaks

TASKS = (
    "loose_particle",
    "particle_diameter",
    "cracked_pad",
    "open_track",
    "short_circuit",
    "missing_pillars",
    "unetched_film",
    "electrode_gap",
    "pillar_taper",
)


@dataclass(frozen=True)
class Candidate:
    x: float
    y: float
    score: float
    reason: str


@dataclass(frozen=True)
class _Fit:
    point: Candidate
    radius: float
    confirmed: bool
    value: float | None = None


def _fit(x, y, score, reason, radius, confirmed=True, value=None):
    pt = Candidate(float(x), float(y), float(min(1, max(0, score))), reason)
    return _Fit(
        pt, float(radius), bool(confirmed), None if value is None else float(value)
    )


def _gray(gray, pixel_um):
    a = np.asarray(gray)
    if not (np.isfinite(pixel_um) and pixel_um > 0):
        raise ValueError("pixel_um must be positive and finite")
    if a.ndim != 2 or min(a.shape) < 8 or a.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected a 2-D uint8/uint16 detector frame, at least 8 x 8")
    return cv2.GaussianBlur(
        a.astype(np.float32) / (257 if a.dtype == np.uint16 else 1), (5, 5), 0.88
    )


def _contours(mask):
    return cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]


def _interior(a, x, y, w, h, border):
    return min(x, y, a.shape[1] - x - w, a.shape[0] - y - h) >= border


def _rims(a, p):
    # Thresholds define candidate envelopes only. Measure the strongest *outward*
    # drop along each ray so that shadows and dark interiors do not shrink the fit.
    t = np.linspace(0, 2 * np.pi, 96, endpoint=False, dtype=np.float32)[:, None]
    ct, st = np.cos(t), np.sin(t)
    for cut in (135, 190, 115, 95, 65):
        for c in _contours(a > cut):
            x, y, w, h = cv2.boundingRect(c)
            r = (w + h) / 4
            if (
                min(w, h) < 6
                or max(w, h) > 1.65 * min(w, h)
                or not 4 < 2 * r * p < 75
                or not _interior(a, x, y, w, h, 0.28 * r)
                or not 0.54 < cv2.contourArea(c) / (w * h) < 0.88
            ):
                continue
            # Screen square openings and T-shaped couplers before fitting a rim.
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            rw, rh = cv2.minAreaRect(hull)[1]
            if hull_area > 0.879 * rw * rh or cv2.contourArea(c) < 0.84 * hull_area:
                continue
            cx, cy = x + (w - 1) / 2, y + (h - 1) / 2
            ratio = np.linspace(0.45, 1.34, max(32, int(2 * r)), dtype=np.float32)
            xs = cx + ct * ratio * w * 0.5
            ys = cy + st * ratio * h * 0.5
            rays = cv2.remap(a, xs, ys, cv2.INTER_LINEAR)
            baseline = rays[:, -max(3, len(ratio) // 10) :].mean(1)
            rise = rays.max(1) - baseline
            support = (rise > 34).mean()
            if support < 0.64 or np.median(rise) < 47:
                continue
            edge = np.maximum(0, -np.gradient(rays, axis=1))
            edge[:, ratio < 0.73] = 0
            j = np.arange(len(t)), edge.argmax(1)
            border = np.stack([xs[j], ys[j]], axis=1)
            (ex, ey), axes, _ = cv2.fitEllipse(border)
            if min(axes) < 0.55 * max(axes) or math.hypot(ex - cx, ey - cy) > 0.23 * r:
                continue
            # Polygon area preserves unequal major/minor axes.
            diameter = 2 * p * math.sqrt(cv2.contourArea(border) / math.pi)
            if not 4 < diameter < 75:
                continue
            quality = (
                0.42 * support
                + 0.30 * min(np.median(rise) / 140, 1)
                + 0.28 * min(diameter / 25, 1)
            )
            # A gear hub also has a bright circular edge. A loose particle has
            # either a raised cap or a vertical shading gradient in its interior.
            cap = rays[:, ratio < 0.66].mean(1)
            relief = max(
                float(cap.mean() - np.median(baseline)),
                float(abs(cap[:48].mean() - cap[48:].mean())),
            )
            if relief < 9 or (
                r <= 20 and a[round(cy), round(cx)] < np.median(baseline) - 15
            ):
                continue
            confirmed = (
                support >= 0.83
                and min(w, h) >= 10
                and np.median(rise) >= 63
                and min(axes) > 0.63 * max(axes)
            )
            yield _fit(
                ex,
                ey,
                quality,
                "closed particle rim, projected area-equivalent diameter",
                r,
                confirmed,
                diameter,
            )


def _cracks(a, p):
    k = max(3, min(101, round(3.5 / p)) | 1)
    residual = cv2.morphologyEx(
        a, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    )
    mask = residual > max(16, np.median(residual[::4, ::4]) + 13)
    for c in _contours(mask):
        (cx, cy), axes, _ = cv2.minAreaRect(c)
        length, width = max(axes), min(axes)
        if length < max(9, 4 / p) or length > 55 / p or length < width * 2.7:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not _interior(a, x, y, w, h, max(3, 0.11 * length)):
            continue
        yy, xx = np.where(mask[y : y + h, x : x + w])
        vals = residual[yy + y, xx + x]
        if len(vals) < length * 1.4:
            continue
        # The opposite banks must both be brighter, throughout most of the slot.
        pts = c[:, 0].astype(float)
        _, _, basis = np.linalg.svd(pts - [cx, cy], full_matrices=False)
        offset = basis[1] * max(2, 0.68 * width)
        xx, yy = xx + x, yy + y
        banks = []
        for sign in (-1, 1):
            u = np.clip(np.rint(xx + sign * offset[0]).astype(int), 0, a.shape[1] - 1)
            v = np.clip(np.rint(yy + sign * offset[1]).astype(int), 0, a.shape[0] - 1)
            banks.append(a[v, u])
        contrast = np.minimum(*banks) - a[yy, xx]
        coverage = np.mean(contrast > 13)
        if coverage > 0.42:
            yield _fit(
                cx,
                cy,
                0.45 * coverage + 0.55 * min(np.median(vals) / 55, 1),
                "elongated dark slot with two brighter banks",
                length * 0.5,
                coverage > 0.64
                and np.median(contrast) > 22
                and np.median(np.minimum(*banks)) > 54
                and length * p > 7,
            )


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[0, mask, 0]))
    return zip(edges[::2], edges[1::2])


def _conductors(a, p, task):
    # Transform so wire axes run horizontally. Wire material assignment assumes
    # standard ETD polarity and zero stage rotation. Reject common-mode stripes.
    opening = task == "open_track"
    gap = task == "electrode_gap"
    if opening:
        a = a.T.copy()
    profile = np.median(a[:, ::3], axis=1)
    sigma = max(0.7, min(12, 0.065 / p))
    profile = cv2.GaussianBlur(profile[:, None], (1, 0), sigma).ravel()
    peaks, info = find_peaks(profile, prominence=9, width=2, distance=max(3, 0.2 / p))
    if len(peaks) < 2:
        return
    period = np.median(np.diff(peaks))
    for i, y in enumerate(peaks):
        if opening:
            r = max(1, int(info["widths"][i] * 0.38))
            d = max(2, round(period * 0.47))
            if y - d < 0 or y + d >= a.shape[0] or d <= r:
                continue
            lane = a[y - r : y + r + 1]
            center = lane.mean(0)
            flank = (a[y - d] + a[y + d]) * 0.5
            level = np.median(center)
            relief = np.median(center - flank)
            if relief < 10:
                continue
            for left, right in _runs(center < level - 0.55 * relief):
                n = right - left
                if (
                    n < 3
                    or not 0.12 < n * p < 3.5
                    or left < d
                    or right + d > a.shape[1]
                ):
                    continue
                sides = np.r_[left - d : left, right : right + d]
                depth = np.median(center[sides]) - np.median(center[left:right])
                span = (
                    np.median(lane[:, left:right], axis=1) < level - 0.5 * relief
                ).mean()
                stripe = np.median(flank[sides]) - np.median(flank[left:right])
                if (
                    span < 0.65
                    or depth < 10
                    or stripe > 0.42 * depth
                    or min(
                        np.median(center[left - d : left]),
                        np.median(center[right : right + d]),
                    )
                    < level - 0.25 * relief
                ):
                    continue
                yield _fit(
                    y,
                    (left + right - 1) / 2,
                    0.45 * span + 0.55 * min(1, depth / relief),
                    "interruption between two aligned M4 ends",
                    max(r, n / 2),
                    span > 0.9 and depth > 0.78 * relief and stripe < 0.25 * depth,
                )
        elif i + 1 < len(peaks):
            lo = round(info["right_ips"][i])
            hi = round(info["left_ips"][i + 1])
            if hi - lo < 4 or (not gap and (hi - lo) * p > 3):
                continue
            band = a[lo : hi + 1]
            residual = band - profile[lo : hi + 1, None]
            for c in _contours(residual > 22):
                u, v, w, h = cv2.boundingRect(c)
                if (
                    min(w, h) < 3
                    or max(w, h) > 2.1 * min(w, h)
                    or min(u, a.shape[1] - u - w) < 2
                ):
                    continue
                if cv2.contourArea(c) < w * h * 0.36:
                    continue
                if gap and max(w, h) * p >= 1:
                    continue
                contacts = v <= 1 and v + h >= hi - lo
                if not gap and not contacts:
                    continue
                if gap and (v == 0 or v + h >= hi - lo + 1):
                    continue
                z = residual[v : v + h, u : u + w]
                quality = np.mean(z > 20)
                intensity = np.percentile(z, 80)
                reason = (
                    "submicrometre particle between electrode ridges"
                    if gap
                    else "compact excess spanning both M3 edges"
                )
                yield _fit(
                    u + (w - 1) / 2,
                    lo + v + (h - 1) / 2,
                    0.45 * quality + 0.55 * min(1, intensity / 65),
                    reason,
                    max(w, h) / 2,
                    intensity > 35 and quality > 0.5 and min(w, h) >= 5,
                )


def _patches(a, p, film):
    # The flat patch has less local texture than the surrounding pillar lattice.
    # Relative brightness is a provisional ETD contrast test, not material analysis.
    blur = cv2.GaussianBlur(a, (0, 0), min(6, max(1, 0.2 / p)))
    for c in _contours(cv2.Canny(blur.astype(np.uint8), 13, 33)):
        x, y, w, h = cv2.boundingRect(c)
        r = int(0.17 * min(w, h))
        if (
            min(w, h) < 12
            or max(w, h) > min(w, h) * 1.18
            or not _interior(a, x, y, w, h, r)
            or cv2.contourArea(c) < 0.76 * w * h
        ):
            continue
        outer = a[y - r : y + h + r, x - r : x + w + r]
        inner = outer[2 * r : h, 2 * r : w]
        ring = np.concatenate(
            [v.ravel() for v in (outer[:r], outer[-r:], outer[:, :r], outer[:, -r:])]
        )
        delta = (inner.mean() - ring.mean()) * (1 if film else -1)
        if delta < 6 or inner.std() > ring.std() * 0.92 or ring.std() < 4:
            continue
        score = 0.45 * min(1, delta / 25) + 0.55 * min(
            1, ring.std() / max(1, inner.std()) / 2
        )
        yield _fit(
            x + (w - 1) / 2,
            y + (h - 1) / 2,
            score,
            "flat bright square consistent with residual film"
            if film
            else "dark square interrupting textured array",
            (w + h) / 4,
            min(w, h) > 25
            and abs(w - h) <= 0.05 * max(w, h)
            and delta > 11
            and inner.std() < 0.72 * ring.std(),
            (w + h) * 0.5 * p if film else None,
        )


def _pillars(a, p):
    base = np.median(a[::3, ::3])
    for c in _contours(a > base + 18):
        x, y, w, h = cv2.boundingRect(c)
        if (
            min(w, h) >= 5
            and 0.05 < max(w, h) * p < 1.2
            and cv2.contourArea(c) > 0.42 * w * h
            and _interior(a, x, y, w, h, 2)
        ):
            yield _fit(
                x + (w - 1) / 2,
                y + (h - 1) / 2,
                0.5 * min(w, h) / max(w, h),
                "potential pillar, requires a matched tilt pair",
                max(w, h) / 2,
                False,
            )


def _fits(gray, pixel_um, task):
    a = _gray(gray, pixel_um)
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}")
    if a.max() - a.min() < 15:
        return []
    if task in TASKS[:2]:
        raw = _rims(a, pixel_um)
    elif task == "cracked_pad":
        raw = _cracks(a, pixel_um)
    elif task in ("open_track", "short_circuit", "electrode_gap"):
        raw = _conductors(a, pixel_um, task)
    elif task == "pillar_taper":
        raw = _pillars(a, pixel_um)
    else:
        raw = _patches(a, pixel_um, task == "unetched_film")
    found = []
    for fit in sorted(raw, key=lambda f: -f.point.score):
        z = fit.point
        if not any(
            math.hypot(z.x - c.point.x, z.y - c.point.y) < max(3, 0.8 * c.radius)
            for c in found
        ):
            found.append(fit)
            if len(found) == 32:
                break
    return found


def propose(gray, pixel_um, task) -> list[Candidate]:
    """Rank image features. Even a high-ranking candidate can fail verification."""
    return [f.point for f in _fits(gray, pixel_um, task)]


def _reject(x, y, reason):
    return dict(accepted=False, x=float(x), y=float(y), reason=reason)


def verify(gray, pixel_um, task, x, y) -> dict:
    """Fit the candidate again in a detail view. Never switch to a distant object."""
    if not np.isfinite([x, y]).all():
        raise ValueError("Coordinates must be finite")
    if task == "pillar_taper":
        return _reject(x, y, "requires registered tilted views with resolved sidewalls")
    fits = _fits(gray, pixel_um, task)
    distance = lambda f: math.hypot(x - f.point.x, y - f.point.y)
    for fit in sorted(fits, key=distance):
        if distance(fit) > max(fit.radius * 0.85, 0.035 * min(gray.shape), 3):
            continue
        z = fit.point
        if not fit.confirmed or (task == "particle_diameter" and fit.radius < 18):
            return _reject(z.x, z.y, "weak, incomplete or under-resolved " + z.reason)
        result = dict(x=z.x, y=z.y, accepted=True, reason=z.reason, score=z.score)
        if task in ("particle_diameter", "unetched_film"):
            result.update(value=fit.value, unit="um")
        return result
    return _reject(x, y, "no matching local geometry in detail view")


def _angle(a, p, x, y, tilt):
    """Fit symmetric projected flanks on an isolated edge-on pillar silhouette."""
    sine = math.sin(math.radians(tilt))
    projected = 0.60 * sine / p
    if projected < 20:
        return None
    candidates = []
    for contour in _contours(a > np.median(a[::3, ::3]) + 18):
        u, v, w, h = cv2.boundingRect(contour)
        if not (
            0.80 * projected < h < 1.20 * projected
            and w >= 10
            and w * p < 1.2
            and _interior(a, u, v, w, h, 3)
            and cv2.contourArea(contour) > 0.39 * w * h
        ):
            continue
        cx, cy = u + (w - 1) / 2, v + (h - 1) / 2
        if abs(cx - x) > w * 0.6 or abs(cy - y) > h * 0.6:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED, offset=(-u, -v))
        j = np.arange(round(0.20 * h), round(0.80 * h))
        if not mask[j].any(1).all():
            continue
        sides = np.stack([mask[j].argmax(1), w - 1 - mask[j, ::-1].argmax(1)], axis=1)
        slopes, offsets = np.polyfit(j, sides, 1)
        residual = sides - j[:, None] * slopes - offsets
        if (
            max(residual.std(0)) > max(1, 0.02 * w)
            or slopes[0] * slopes[1] >= 0
            or abs(slopes.sum()) > 0.3 * abs(slopes[1] - slopes[0])
        ):
            continue
        # x is the unforeshortened lateral axis. y spans H sin(tilt).
        theta = math.atan(0.5 * abs(slopes[1] - slopes[0]) * sine)
        candidates.append((math.hypot(cx - x, cy - y), theta, cx, cy, w))
    return min(candidates) if candidates else None


def verify_taper(gray1, gray2, pixel_um, x, y, tilts_deg=(30, 45)):
    """Estimate unsigned taper from *registered* tilt images of the same pillar.

    The tilt axis must be horizontal. This assumes a 0.60 µm high isolated pillar,
    a near-frontal silhouette, matched pitch and both wall outlines resolved.
    The caller is responsible for registration and tilt metadata. An array top
    view or overlapped pillars cannot supply these data.
    """
    if (
        not np.isfinite([x, y, *tilts_deg]).all()
        or len(tilts_deg) != 2
        or min(tilts_deg) < 10
        or max(tilts_deg) > 85
        or abs(tilts_deg[0] - tilts_deg[1]) < 8
    ):
        return _reject(x, y, "need two distinct, calibrated tilts")
    if gray1.shape != gray2.shape:
        return _reject(x, y, "need registered equal-size views")
    fits = [
        _angle(_gray(gray, pixel_um), pixel_um, x, y, tilt)
        for gray, tilt in zip((gray1, gray2), tilts_deg)
    ]
    if any(f is None for f in fits):
        return _reject(x, y, "insufficient evidence for isolated opposed sidewalls")
    (_, t1, x1, y1, w1), (_, t2, x2, y2, w2) = fits
    if (
        abs(t1 - t2) > 0.12 * min(t1, t2)
        or abs(w1 - w2) > 0.1 * min(w1, w2)
        or math.hypot(x1 - x2, y1 - y2) > 0.25 * min(w1, w2)
    ):
        return _reject(x, y, "inconsistent registered pillar geometry")
    return dict(
        accepted=True,
        x=x1,
        y=y1,
        value=0.5 * (t1 + t2),
        unit="rad",
        reason="two matched projected flank slopes, angle from vertical",
        views_rad=[float(t1), float(t2)],
    )
