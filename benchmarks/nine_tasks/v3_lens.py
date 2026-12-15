"""Four-sided verification of upright, level 96×96 metalens detail frames.

Coordinates and widths refer to pixel centers at the original detail sampling.
The field contains at most one target. The FFT estimates a common pitch over
the field when pillars are resolved. A curved or unresolved array uses a
four-side intensity search instead. The fit uses the edge ridge typical of
these SEM renderings and makes no claim to infer depth from intensity alone.
Fit thresholds are development settings, not instrument calibrations.
"""

from functools import lru_cache

import numpy as np
from scipy import ndimage as nd


def _frequency(image):
    """Estimate carrier frequency and phase from two projections, pitch 4–12 px."""
    axes = np.stack([image.mean(0), image.mean(1)])
    axes -= axes.mean(1, keepdims=True)
    spectrum = np.fft.rfft(axes, n=1024)
    amplitude = np.abs(spectrum)
    peak = np.argmax(amplitude[:, 86:270].sum(0)) + 86
    strength = amplitude[:, peak].min() / (48 * (image.std() + 1e-4))
    phase = np.angle(spectrum[:, peak])
    basis = np.cos(2 * np.pi * peak / 1024 * np.arange(96)[None, :] + phase[:, None])
    return 1024.0 / peak, strength, basis.astype("f")


def _texture_candidate(image, basis, pitch):
    """Demodulate each fitted lattice harmonic locally, then find its largest hole."""
    carrier = basis[0][None, :] + basis[1][:, None]
    detail = image - nd.gaussian_filter(image, 1.55)
    response = nd.gaussian_filter(carrier * detail, 0.33 * pitch)
    response /= max(1, np.median(response))
    labels, _ = nd.label(response < 0.38)
    count = np.bincount(labels.ravel())
    count[0] = 0
    idx = np.argmax(count)
    if not idx:
        return 47.5, 47.5, 24.0, 0.0
    y, x = np.where(labels == idx)
    # Allow for loss of edge pixels when smoothing.
    side = 0.5 * (np.ptp(x) + np.ptp(y)) + 3
    return x.mean(), y.mean(), np.clip(side, 14, 36), len(x) / side**2


def _integral(image):
    return np.pad(image.astype("d").cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def _ridge_candidate(image, kind):
    """Scan translated squares with integral images, penalizing uneven interiors."""
    m, ss = _integral(image), _integral(image * image)
    best = -np.inf
    level = np.median(image)
    for radius in range(8, 18):
        z = radius + 2

        def mean(s, t, i=0, j=0, m=m, z=z):
            def at(dx, dy):
                return m[z + dy : 96 - z + dy, z + dx : 96 - z + dx]

            return (
                at(i + s + 1, j + t + 1)
                - at(i + s + 1, j - t)
                - at(i - s, j + t + 1)
                + at(i - s, j - t)
            ) / ((2 * s + 1) * (2 * t + 1))

        w = radius - 4
        core = mean(w, w)
        sigma = np.sqrt(np.maximum(0, mean(w, w, m=ss) - core * core))
        top, bottom = mean(w, 1, j=-radius), mean(w, 1, j=radius)
        left, right = mean(1, w, i=-radius), mean(1, w, i=radius)
        weakest = np.minimum.reduce([top, bottom, left, right]) - core
        avg = (top + bottom + left + right) * 0.25 - core
        merit = 0.35 * weakest + 0.65 * avg - 1.35 * sigma
        if kind == 5:
            merit -= np.maximum(0, level - core - 2)
        y, x = np.unravel_index(merit.argmax(), merit.shape)
        if merit[y, x] > best:
            best = merit[y, x]
            result = x + z, y + z, radius * 2, best
    return result


def _profiles(image, basis, pitch, x, y, side):
    """Build inward-to-outward profiles along all four normals.

    Channels are mean intensity relative to the center, transverse harmonic,
    predicted exterior intensity and harmonic, and signed edge coordinate.
    The exterior model is fitted outside the proposed feature.
    """
    q = np.arange(96)
    wave = q * 2 * np.pi / pitch
    design = np.stack(
        [
            np.ones(96),
            q / 96,
            np.sin(wave),
            np.cos(wave),
            np.cos(2 * wave),
            np.sin(2 * wave),
        ],
        1,
    )
    out = []
    for i, img, c, d in [(0, image, x, y), (1, image.T, y, x)]:
        band = abs(q - d) < max(4, side / 2 - 4)
        sample = img[band]
        u = basis[1 - i, band]
        dc = sample.mean(0)
        ac = (u - u.mean()) @ sample / ((u - u.mean()) @ u + 1e-5)
        keep = abs(q - c) > side / 2 + 5
        pred = (
            design
            @ np.linalg.lstsq(
                design[keep], np.stack([dc[keep], ac[keep]], 1), rcond=None
            )[0]
        )
        base = np.median(dc[abs(q - c) <= max(2, side / 2 - 5)])
        for sign in (-1, 1):
            loc = round(c + sign * side / 2)
            inds = np.clip(loc + sign * np.arange(-8, 9), 0, 95)
            out.append(
                np.stack(
                    [
                        dc[inds] - base,
                        ac[inds],
                        pred[inds, 0] - base,
                        pred[inds, 1],
                        np.full(17, loc * sign),
                    ]
                )
            )
    return np.stack(out)


@lru_cache
def _templates(periodic):
    """Subpixel edge hypotheses, blurred exposure of a step and a bright rim."""
    step = 0.05 if periodic else 0.1
    shift = np.arange(-6 + step / 2, 6, step)
    offsets = np.arange(-8, 9) - shift[:, None]
    exterior = nd.gaussian_filter1d(
        (offsets > 0).astype(float), 0.75 if periodic else 0.67, axis=1
    )
    rim = np.exp(-0.5 * (offsets / 0.96) ** 2)
    if periodic:
        return shift, exterior, rim
    # Locally linear exterior, ridge height free. Penalize steep backgrounds.
    design = np.stack([exterior, exterior * offsets, rim], 2)
    t = design.transpose(0, 2, 1)
    inv = np.linalg.solve(t @ design + np.diag([0.08, 1.0, 0.06]), t)
    return shift, design, inv


def _fit(obs, periodic):
    if periodic:
        shift, exterior, rim = _templates(True)
        residual = obs[:, 0, None, :] - exterior * obs[:, 2, None, :]
        heights = (residual * rim).sum(2) / (rim * rim).sum(1)
        # Bound the fitted height for edge search, retain raw support for checking.
        err = np.square(residual - np.clip(heights, 8, 44)[:, :, None] * rim)
        err += 0.65 * (obs[:, 1, None, :] - exterior * obs[:, 3, None, :]) ** 2
        err = err.mean(2)
        cost = err
    else:
        shift, design, inv = _templates(False)
        dc = obs[:, 0, :].T
        coeff = inv @ dc
        err = np.square(dc - (design @ coeff)).mean(1).T
        heights = coeff[:, 2, :].T
        cost = (
            err
            + np.square(np.minimum(0.0, heights - 10)) * 0.2
            + 0.08 * coeff[:, 1, :].T ** 2
            + 0.02 * shift**2
        )
    j = np.argmin(cost, axis=1)
    ii = (np.arange(4), j)
    return obs[:, 4, 0] + shift[j], heights[ii], np.sqrt(err[ii])


def analyze(image, kind):
    """Return x, y, side and a heuristic side uncertainty in pixels.

    kind 4 looks for missing film and pillars, kind 5 for remaining flat film.
    Score ranks candidate fields. It is not a calibrated probability. A rejected
    result has score below 0.5 and its coordinates must not be used as a detection.
    """
    image = np.asarray(image, dtype="f")
    if kind not in (4, 5) or image.shape != (96, 96) or not np.isfinite(image).all():
        raise ValueError("Expected a finite 96×96 frame and metalens kind 4 or 5")
    pitch, strength, basis = _frequency(image)
    periodic = strength > 0.25
    if periodic:
        x, y, side, merit = _texture_candidate(image, basis, pitch)
        proposed = merit > 0.45
    else:
        x, y, side, merit = _ridge_candidate(image, kind)
        proposed = merit > 0
    if not proposed:
        return {
            "x": float(x),
            "y": float(y),
            "side": float(side),
            "score": 0.0,
            "accept": False,
            "uncertainty": 48.0,
            "pitch": float(pitch) if periodic else 0.0,
            "periodic": float(strength),
            "texture": float(merit) if periodic else 0.0,
            "edge": 0.0,
            "asymmetry": 0.0,
            "fit_rms": 0.0,
        }
    obs = _profiles(image, basis, pitch, x, y, side)
    (left, right, top, bottom), heights, err = _fit(obs, periodic)
    x, y = (right - left) / 2, (bottom - top) / 2
    side = (left + right + top + bottom) / 2
    asymmetry = abs(left + right - top - bottom)
    # Reject a seam or clipped feature even if its intensity is compelling.
    bounded = min(-left, -top, 95 - right, 95 - bottom) >= 1.5
    square = 13.5 <= side <= 37 and asymmetry < max(2.3, 0.10 * side)
    edge = heights.mean()
    rms = err.mean()
    support = heights.min() > (2.0 if periodic else 8.0) and edge > (
        8.0 if periodic else 14.0
    )
    yy, xx = np.ogrid[:96, :96]
    interior = image[
        (abs(xx - x) < max(2, side / 2 - 3)) & (abs(yy - y) < max(2, side / 2 - 3))
    ]
    dark = (
        (image.mean() - interior.mean()) / (image.std() + 1.0) if interior.size else 0.0
    )
    if kind == 4:
        contrast = dark > 0.55
    else:
        contrast = dark < (2.4 if periodic else 0.6)
    # Use disagreement of independent width estimates and residual/ridge ratio.
    uncertainty = np.hypot(asymmetry / 2, max(0.125, rms / max(edge, 1.0)))
    ok = bool(
        bounded and square and support and contrast and rms < max(8.0, 0.65 * edge)
    )
    quality = np.clip(heights.min() / max(edge, 1.0), 0, 1) / (1 + uncertainty)
    score = 0.5 + 0.5 * quality if ok else 0.49 * quality
    return {
        "x": float(x),
        "y": float(y),
        "side": float(side),
        "score": float(score),
        "accept": ok,
        "uncertainty": float(uncertainty),
        "pitch": float(pitch) if periodic else 0.0,
        "periodic": float(strength),
        "texture": float(merit) if periodic else 0.0,
        "edge": float(edge),
        "asymmetry": float(asymmetry),
        "fit_rms": float(rms),
    }
