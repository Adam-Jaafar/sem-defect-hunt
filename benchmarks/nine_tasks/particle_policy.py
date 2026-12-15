"""Offline single-survey particle proposals and verification for leveled sandbox frames.

Use a 100x MEMS survey at 1024 x 768 pixels. No reference image or target coordinates
are supplied. These radii are a particle prior at this scale, not a general detector.
"""

import numpy as np
from scipy import ndimage as ndi
from scipy import signal

from route import normal, window


def proposals(a):
    if a.shape != (768, 1024):
        raise ValueError("Expected full-frame 100x overview")
    image = ndi.gaussian_filter(a.astype("f") / 257.0, 0.65)
    yy, xx = np.mgrid[-20:21, -20:21]
    d = np.hypot(xx, yy)
    angles = np.arange(48) * np.pi / 24
    candidates = []
    # A closed bright perimeter has support even on its weakest arcs.
    for radius in range(6, 15):
        rim = np.exp(-0.5 * ((d - radius) / 1.0) ** 2)
        outer = (d > radius + 2) & (d < radius + 5)
        k = rim / rim.sum() - outer / outer.sum()
        response = signal.fftconvolve(image, k.astype("f"), mode="same")
        response[:21] = response[-21:] = 0
        response[:, :21] = response[:, -21:] = 0
        rows, cols = np.where((response == ndi.maximum_filter(response, 13)) & (response > 14))
        if not len(rows):
            continue
        ids = np.argsort(-response[rows, cols])[:65]
        rows, cols = rows[ids], cols[ids]

        def polar(r, rows=rows, cols=cols):
            return ndi.map_coordinates(
                image,
                [rows[:, None] + r * np.sin(angles), cols[:, None] + r * np.cos(angles)],
                order=1,
            )

        edge = np.maximum.reduce([polar(radius + delta) for delta in (-1.0, 0.0, 1.0)])
        outside = (polar(radius + 3) + polar(radius + 4)) / 2
        core = polar(0.54 * radius)
        contrast = edge - 0.7 * outside - 0.3 * core
        support = (contrast > 46).mean(1)
        score = 0.62 * np.percentile(contrast, 25, axis=1) + 0.38 * contrast.mean(1)
        # A gear hub has a rim but lacks the raised interior of a particle.
        relief = np.median(core, 1) - np.median(outside, 1)
        score = (
            np.maximum(score, 0)
            * support**1.6
            * (radius / 9.0) ** 0.85
            * np.clip((relief - 9) / 40, 0.0, 1.0)
        )
        for u, v, s, f in zip(cols, rows, score, support):
            if s > 1:
                candidates.append(
                    {"u": int(u), "v": int(v), "r": radius, "geom": float(s), "arc": float(f)}
                )
    keep = []
    for c in sorted(candidates, key=lambda b: -b["geom"]):
        if all(np.hypot(c["u"] - p["u"], c["v"] - p["v"]) > 25 for p in keep):
            keep.append(c)
            if len(keep) == 12:
                break
    return keep


def stage(point, read):
    x = read["stage"]["x"] * 1e6 - (point["u"] - 512) * read["pixel"] * 1e6
    y = read["stage"]["y"] * 1e6 - (point["v"] - 384) * read["pixel"] * 1e6
    return float(x), float(y)


def rank_survey(a, read, policies):
    """Use the task head from an ensemble of new policies, then combine with rim coverage."""
    import torch

    if read["mag"] != 100:
        raise ValueError("Expected 100x")
    proposals0 = proposals(a)
    if not proposals0:
        return []
    image = normal(a)
    frames = [window(image, c["u"], c["v"], max(40, 5 * c["r"]), 48) for c in proposals0]
    x = torch.tensor(np.stack(frames))
    k = torch.zeros(len(x), dtype=torch.long)
    with torch.inference_mode():
        score = torch.stack([model(x, k)[0] for model in policies]).mean(0)
    for c, logit in zip(proposals0, score):
        c["logit"] = float(logit)
        c["score"] = float(c["geom"] * (0.5 + float(logit.sigmoid())))
        c["x"], c["y"] = stage(c, read)
    return sorted(proposals0, key=lambda c: -c["score"])


def verify_rim(a, read):
    """Fit twice at distinct magnifications. A size agreement is a repeatability check only."""
    from scipy.optimize import least_squares

    image = ndi.gaussian_filter(a.astype(float) / 257.0, 2)
    px = read["pixel"] * 1e6
    angles = np.arange(180) * np.pi / 90
    co, si = np.cos(angles), np.sin(angles)
    r = np.arange(4.5, min(19, px * 350), 0.5 * px)
    x, y = 512.0, 384.0
    if len(r) < 12:
        return None
    for _ in range(4):
        vals = ndi.map_coordinates(
            image, [y + si[:, None] * r / px, x + co[:, None] * r / px], order=1
        )
        idx = vals.argmax(1)
        rad = r[idx]
        valid = (idx > 2) & (idx < len(r) - 3) & (np.abs(rad - np.median(rad)) < 2.7)
        if valid.sum() < 60:
            return None
        u, v = (x * px + co * rad)[valid], (y * px + si * rad)[valid]
        ls = least_squares(
            lambda p, u=u, v=v: np.hypot(u - p[0], v - p[1]) - p[2],
            [x * px, y * px, np.median(rad)],
            loss="soft_l1",
            f_scale=0.28,
        )
        x, y, radius = ls.x / px
        if abs(x - 512) > 160 or abs(y - 384) > 160:
            return None
    edge = ndi.map_coordinates(image, [y + si * radius, x + co * radius], order=1)
    background = ndi.map_coordinates(
        image, [y + si * (radius + 2.6 / px), x + co * (radius + 2.6 / px)], order=1
    )
    stage_x, stage_y = stage({"u": x, "v": y}, read)
    residual = float(np.median(np.abs(ls.fun)))
    support = float(valid.mean())
    delta = float(np.median(edge - background))
    return {
        "u": x,
        "v": y,
        "r": radius,
        "x": stage_x,
        "y": stage_y,
        "diam": 2 * radius * px,
        "residual": residual,
        "support": support,
        "contrast": delta,
        "ok": bool(
            support >= 0.77 and residual < 0.95 and delta > 27 and 12 < 2 * radius * px < 35
        ),
    }


def agreement(first, second):
    if first is None or second is None:
        return {"repeatable": False}
    distance = float(np.hypot(first["x"] - second["x"], first["y"] - second["y"]))
    diff = 200 * abs(first["diam"] - second["diam"]) / (first["diam"] + second["diam"])
    return {
        "center_um": distance,
        "diameter_difference_pct": diff,
        "repeatable": bool(first["ok"] and second["ok"] and distance <= 2 and diff <= 4),
    }


def replay(root, seed, policy):
    """Replay the chosen action from saved images. Stop if the next image is off-policy."""
    import json
    from pathlib import Path

    from PIL import Image

    def readframe(tag):
        p = Path(root) / f"s{seed}_{tag}"
        return np.array(Image.open(p.with_suffix(".png"))), json.load(open(p.with_suffix(".json")))[
            "read"
        ]

    survey, meta = readframe("survey")
    plans = rank_survey(survey, meta, [policy])
    if not plans:
        return {"seed": seed, "repeatable": False}
    c = plans[0]
    fits = []
    for tag in ("zoom", "confirm"):
        a, read = readframe(tag)
        if np.hypot(read["stage"]["x"] * 1e6 - c["x"], read["stage"]["y"] * 1e6 - c["y"]) > 0.05:
            raise ValueError("Recorded scan does not correspond to the requested stage setting")
        fit = verify_rim(a, read)
        if fit and fit["ok"]:
            c = fit
        fits.append(fit)
    return dict(
        seed=seed,
        choice=plans[0],
        geometry=max(plans, key=lambda b: b["geom"]),
        fit1=fits[0],
        fit2=fits[1],
        **agreement(*fits),
    )


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    from intent import get

    root = Path(sys.argv[1])
    policy = get("sadl", 17)
    for path in sorted(root.glob("s*_confirm.png")):
        seed = int(path.stem.split("_")[0][1:])
        print(json.dumps(replay(root, seed, policy)))
