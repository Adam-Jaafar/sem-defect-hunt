"""Image feedback for the manual lens, two coil axes, contrast and brightness."""

from time import perf_counter
import numpy as np
from ..v6.optics import optical_score, settings_for


def autocontrast(gray, contrast=28, brightness=-6):
    """Conservative gain and offset control for a calibrated ETD intensity range."""
    a = np.asarray(gray)
    if a.ndim != 2 or a.dtype != np.uint8 or min(a.shape) < 48:
        raise ValueError("Expected a detector frame")
    lo, median, hi = map(float, np.percentile(a, [0.5, 50, 99.5]))
    span = hi - lo
    if span < 6:
        return dict(
            contrast=contrast,
            brightness=brightness,
            reason="No reliable intensity span",
            low=lo,
            median=median,
            high=hi,
        )
    gain = 1.0
    if span < 74:
        gain = min(1.18, 74 / span)
    if span > 200 or lo < 2 or hi > 252:
        gain = 0.86
    offset = (
        0 if 86 <= median <= 132 else int(np.clip(round((105 - median) / 4), -6, 6))
    )
    return dict(
        contrast=int(np.clip(round(contrast * gain), 20, 36)),
        brightness=int(np.clip(brightness + offset, -14, 4)),
        reason="Bounded percentile gain and offset",
        low=lo,
        median=median,
        high=hi,
    )


def apply_tone(cam, gray):
    if not hasattr(cam, "settings"):
        return {}
    q = autocontrast(gray, cam.settings["contrast"], cam.settings["brightness"])
    cam.settings = settings_for(
        {**cam.settings, "contrast": q["contrast"], "brightness": q["brightness"]}
    )
    return q


def optimize(agent, site, task, steps, *, coils=True):
    """Compare focus and coil probes at the same site and the same detector settings."""
    cam = agent.camera

    def probe(label):
        f = cam.acquire(*site, quality=False)
        start = perf_counter()
        score = optical_score(f["gray"])
        dt = perf_counter() - start
        f.update(probe=label, sharpness=score["score"])
        f["readouts"]["alignment"] = score
        agent.log.record(f, "alignment", agent.sample, task)
        step = dict(
            frame=f["id"],
            action=label,
            response=score["score"],
            timing=dict(alignment_metric=dt),
            reused=False,
        )
        steps.append(step)
        return dict(**score, focus=cam._focus, stig=cam._stig.copy(), step=step)

    def apply(p):
        cam._focus = p["focus"]
        cam._stig = p["stig"].copy()

    def choose(c):
        best = c[0]
        for p in c[1:]:
            if (
                p["edge_tiles"] >= 2
                and p["clipped_fraction"] < 0.1
                and p["score"]
                > best["score"]
                + max(0.17, 0.055 * best["score"], 0.15 * p["noise_proxy"])
            ):
                best = p
        apply(best)
        return best

    origin = probe("Measure reference sharpness")
    span = min(6.0, max(0.32, site[2] * 0.055)) * 1e-6
    q = [origin]
    for sign in (-1, 1):
        cam._focus = origin["focus"] + sign * span
        q.append(probe("Bracket focus at fixed stage and gain"))
    best = choose(q)
    if coils:
        for axis in ("stigX", "stigY"):
            q = [best]
            for sign in (-1, 1):
                apply(best)
                cam._stig[axis] = float(np.clip(cam._stig[axis] + sign * 0.21, -1, 1))
                q.append(probe("Compare " + axis + " correction"))
            best = choose(q)
    best["step"]["alignment_status"] = "Selected for the confirmation scan"
    return dict(
        reference=origin["step"]["frame"],
        selected=best["step"]["frame"],
        initial_score=origin["score"],
        selected_score=best["score"],
        focus_mm=cam._focus * 1e3,
        **cam._stig,
    )


def source_peak(minus, center, plus, step):
    """Position of the fitted peak around the present setting in control units."""
    vals = np.asarray([minus, center, plus], float)
    if (
        not np.isfinite(vals).all()
        or np.min(vals) <= 0
        or np.max(vals) > 1
        or not 0 < step <= 0.25
    ):
        raise ValueError("Invalid transmission feedback")
    a, b, c = np.log(vals)
    curvature = 2 * b - a - c
    if curvature < 1e-5:
        return 0.0
    return float(np.clip(0.5 * step * (c - a) / curvature, -0.8, 0.8))
