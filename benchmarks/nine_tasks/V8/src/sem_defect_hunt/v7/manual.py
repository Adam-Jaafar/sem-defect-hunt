"""Image-only manual stigmation experiment for the native metalens test array.

Use the corner of the standard 60 µm test structure to estimate a coarse
direction, then fit a local contrast maximum at its centre. This is an offline
diagnostic. It is never enabled by default for the live client.
"""

from time import perf_counter
import cv2
import numpy as np
from .controller import RevisedAgent, in_bounds


def corner(gray):
    """Average the edge slope across the final 22% of each axis."""
    slopes = []
    for a in (gray, gray.T):
        p = a[int(a.shape[0] * 0.78) :].mean(axis=0)
        i = int(np.argmax(np.diff(cv2.GaussianBlur(p[None, :], (17, 1), 3).ravel())))
        if not 56 <= i <= len(p) - 60:
            return None
        lo, hi = np.median(p[i - 55 : i - 16]), np.median(p[i + 16 : i + 55])
        if hi - lo < 7:
            return None
        q = (p[i - 23 : i + 25] - lo) / (hi - lo)
        slopes.append(
            float(np.max(np.diff(cv2.GaussianBlur(q[None, :], (7, 1), 1.15).ravel())))
        )
    if min(slopes) < 0.04 or max(slopes) > 0.95:
        return None
    return float(np.mean(slopes))


def coarse(slopes):
    if any(x is None or not np.isfinite(x) or x <= 0 for x in slopes):
        return None
    # V7 development calibration at 18 µm and 512 px. Infer a relative
    # residual from the slopes at the four opposite settings.
    d = (0.136 * np.asarray(slopes) ** -0.60) ** 2
    base, px, nx, py, ny = d
    delta = np.array([nx - px, ny - py]) / 0.72
    size = np.linalg.norm(delta)
    if size < 0.02:
        return None
    return delta / size * np.clip(np.sqrt(base), 0.25, 0.45)


def contrast(gray):
    small = cv2.GaussianBlur(gray.astype(np.float32), (5, 5), 1.0)
    return float(np.mean((small - cv2.GaussianBlur(small, (9, 9), 2.0)) ** 2) ** 0.5)


def improve(centre, scores, step):
    m, px, nx, py, ny = np.log(np.maximum(scores, 0.1))
    curvature = (4 * m - px - nx - py - ny) / 2
    if curvature <= 0.02 or max(scores) < 1:
        return None
    move = np.array([px - nx, py - ny]) / (2 * max(0.07, curvature))
    return centre + step * np.clip(move, -0.92, 0.92)


class ManualAgent(RevisedAgent):
    name = "manual-taper"

    def inspect(self, task):
        if task != "pillar_taper":
            raise ValueError("Manual sweep is a taper-only experiment")
        return super().inspect(task)

    def align_taper(self, site, steps):
        cam = self.camera
        cam._focus = cam._wd - 82.32e-6
        self.cache.clear()
        x, y, _ = site
        if not in_bounds(x + 30, y + 30, 18):
            return

        def series(start, step, pose, metric, label):
            out = []
            for axis in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                sx, sy = start + step * np.asarray(axis)
                if max(abs(sx), abs(sy)) > 1:
                    raise ValueError("Invalid stigmator command")
                cam._stig = dict(stigX=float(sx), stigY=float(sy))
                fr = self.log.record(
                    cam.acquire(*pose, quality=False),
                    "alignment",
                    self.sample,
                    "pillar_taper",
                )
                t = perf_counter()
                score = metric(fr["gray"])
                steps.append(
                    dict(
                        frame=fr["id"],
                        action=label,
                        reused=False,
                        stigmator=[float(sx), float(sy)],
                        response=score,
                        timing={"alignment_metric": perf_counter() - t},
                    )
                )
                out.append(score)
            return out

        first = series(
            np.zeros(2),
            0.18,
            (x + 30, y + 30, 18),
            corner,
            "Measure orthogonal edges of the lattice field",
        )
        v = coarse(first)
        if v is None:
            cam._stig = dict(stigX=0.0, stigY=0.0)
            steps[-1]["alignment_status"] = "Unsupported corner"
            return
        second = series(
            v, 0.085, (x, y, 11.2), contrast, "Measure local lattice contrast"
        )
        result = improve(v, second, 0.085)
        if result is None:
            result = v
            steps[-1]["alignment_status"] = "No concave maximum. Keep coarse setting"
        cam._stig = dict(stigX=float(result[0]), stigY=float(result[1]))
