"""Robust radial fit and an edge offset calibrated using only training particles."""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from scenes import SCALE


def radial(image, x, y):
    """Fit a circle to independent arcs and extract subpixel radial edge locations."""
    a = ndimage.gaussian_filter(image.astype(float), 0.42)
    theta = np.arange(80) * np.pi / 40
    c, s = np.cos(theta), np.sin(theta)
    axis = np.arange(2, 22, 0.25)

    def lines(x, y):
        return ndimage.map_coordinates(
            a, [y + s[:, None] * axis, x + c[:, None] * axis], order=1, mode="nearest"
        )

    def inward(profile):
        return (profile[:, :-4] - profile[:, 4:]) * 0.5

    for _ in range(3):
        u = lines(x, y)
        edge = inward(u)
        edge[:, :12] = -np.inf
        i = edge.argmax(axis=1)
        radius = axis[i + 2]
        ok = (np.abs(radius - np.median(radius)) < 2.7) & (edge.max(axis=1) > 5)
        if ok.sum() < 22:
            return None
        X, Y = radius[ok] * c[ok], radius[ok] * s[ok]
        dx, dy, _b = np.linalg.lstsq(
            np.c_[2 * X, 2 * Y, np.ones(len(X))], X * X + Y * Y, rcond=None
        )[0]
        if np.hypot(dx, dy) > 3:
            return None
        x += dx
        y += dy
    u = lines(x, y)
    center = np.median(u, axis=0)
    center = ndimage.gaussian_filter1d(center, 2)
    peak = np.argmax(center[14:]) + 14
    if peak < 15 or peak > len(axis) - 10:
        return None
    z = -np.gradient(center)
    e = z[peak : peak + 10].argmax() + peak

    def refine(q, j):
        aa, bb, cc = q[j - 1 : j + 2]
        return axis[j] + 0.25 * np.clip(
            0.5 * (aa - cc) / min(-1e-6, aa - 2 * bb + cc), -0.5, 0.5
        )

    rim = refine(center, peak)
    drop = refine(z, e)
    edge = inward(u)
    pos = np.abs(axis[2:-2] - drop) < 1.5
    support = float(np.mean(edge[:, pos].max(1) > 8))
    feat = np.array(
        [
            1.0,
            rim,
            drop - rim,
            center[peak] - center[peak - 12],
            z[e],
            center[peak] - center[min(e + 10, len(axis) - 1)],
        ]
    )
    return float(x), float(y), feat, support


def fit_calibration():
    from readout import component

    with np.load("work/train.npz") as dat:
        train = {k: dat[k] for k in ["kind", "target", "hi", "truth", "mask"]}
    inputs = []
    refs = []
    for i in np.where((train["kind"] == 0) & (train["target"] >= 0))[0]:
        origin = component(train["mask"][i], 0, False)[0]
        ans = radial(train["hi"][i], *origin)
        if ans is not None:
            inputs.append(ans[2])
            refs.append(train["truth"][i, 2] / (2 * SCALE[0]))
    features = np.stack(inputs)
    coef = np.linalg.lstsq(features, refs, rcond=None)[0]
    for _ in range(3):
        delta = np.abs(features @ coef - refs)
        valid = delta < 1
        coef = np.linalg.lstsq(features[valid], np.array(refs)[valid], rcond=None)[0]
    params = {
        "coeff": coef.tolist(),
        "n_fit": int(valid.sum()),
        "n_detected": len(inputs),
    }
    Path("checkpoints/rim.json").write_text(json.dumps(params, indent=2))


def fit(image, origin, params):
    found = radial(image, *origin)
    if found is None:
        return *origin, np.nan, 0.0
    x, y, feat, support = found
    diameter = 2 * SCALE[0] * np.dot(feat, params["coeff"])
    return x, y, diameter, support


if __name__ == "__main__":
    fit_calibration()
