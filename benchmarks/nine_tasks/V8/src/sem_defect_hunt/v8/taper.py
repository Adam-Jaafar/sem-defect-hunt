"""Detector-only manual stigmation for the SEM twin's test lattice.

The controller chooses the field from two surveys before invoking align().
All probe positions are on that same lattice. Six candidate coil settings
identify a coarse direction. Symmetric probes estimate a local maximum of
band-pass contrast. No marker, seed, remote action or hidden readout is used.
"""

from time import perf_counter
import numpy as np
from ..v7.controller import in_bounds
from ..v7.manual import contrast

_ANGLES = np.arange(6) * np.pi / 3
RING = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES))) * 0.32
AXES = np.array([(0.0, 0.0), (1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)])
SCALES = ((0.135, 14.0), (0.060, 11.2), (0.027, 8.4))


def direction(scores):
    """Estimate the beam correction direction from neighboring ring samples."""
    z = np.asarray(scores, dtype=float)
    if z.shape != (6,) or not np.all(np.isfinite(z)) or min(z) < 0:
        raise ValueError("Expected six nonnegative contrast scores")
    peak = int(z.argmax())
    spread = np.ptp(z)
    if spread < max(0.36, 0.14 * z.max()):
        return None
    neighbors = np.array([(peak - 1) % 6, peak, (peak + 1) % 6])
    weights = (z[neighbors] - z.min()) / spread
    v = weights @ RING[neighbors]
    return 0.335 * v / np.linalg.norm(v)


def peak_step(centre, scores, step):
    """Fit an isotropic quadratic to log contrast, with bounded movement."""
    z = np.asarray(scores, dtype=float)
    if (
        z.shape != (5,)
        or not np.all(np.isfinite(z))
        or min(z) < 0
        or not 0 < step < 0.2
    ):
        raise ValueError("Invalid symmetric probe series")
    if np.ptp(z) < max(0.07, 0.01 * z.max()):
        return centre.copy()
    m, xp, xn, yp, yn = np.log(np.maximum(z, 0.1))
    h = (4 * m - xp - xn - yp - yn) / 2
    if h < 0.02:
        return centre + step * AXES[int(z.argmax())]
    delta = np.array([xp - xn, yp - yn]) / (2 * h)
    return centre + step * delta / max(1.0, float(np.linalg.norm(delta)))


def _set(cam, v):
    if not np.all(np.isfinite(v)) or np.max(abs(v)) > 1.0:
        raise ValueError("Invalid manual stigmation correction")
    cam._stig = dict(stigX=float(v[0]), stigY=float(v[1]))


def align(cam, log, sample, site, steps):
    """Set manual focus and stigmators, preserving every alignment exposure.

    Call after clearing the search cache. The 82.32 µm focus offset and
    probe widths refer to the metalens array and V7 ETD scan settings.
    On weak contrast, retain the incoming coils for the downstream check.
    """
    x, y, _ = site
    if sample != "metalens" or not in_bounds(x, y, 14.0):
        raise ValueError("Expected a metalens array in range")
    start = cam._stig.copy()
    cam._focus = cam._wd - 82.32e-6

    def probe(v, width, label):
        _set(cam, v)
        f = log.record(
            cam.acquire(x, y, width, quality=False), "alignment", sample, "pillar_taper"
        )
        t = perf_counter()
        score = contrast(f["gray"])
        steps.append(
            dict(
                frame=f["id"],
                action=label,
                reused=False,
                stigmator=[float(s) for s in v],
                response=score,
                timing={"alignment_metric": perf_counter() - t},
            )
        )
        return score

    values = [
        probe(v, 14.0, "Find the stigmator direction from lattice contrast")
        for v in RING
    ]
    v = direction(values)
    if v is None:
        cam._stig = start
        steps[-1]["alignment_status"] = "No directional contrast"
        return
    for h, w in SCALES:
        scores = [
            probe(v + h * d, w, "Refine the two coil settings from lattice contrast")
            for d in AXES
        ]
        updated = peak_step(v, scores, h)
        steps[-1]["estimated_stigmator"] = updated.tolist()
        done = (
            h < 0.1 and np.linalg.norm(updated - v) < 0.012 and scores[0] == max(scores)
        )
        v = updated
        if done:
            break
    _set(cam, v)
    steps[-1]["alignment_status"] = (
        "Manual correction selected for geometric verification"
    )
