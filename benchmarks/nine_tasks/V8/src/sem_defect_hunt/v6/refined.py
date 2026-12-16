"""Final V6 policy. Keep the earlier field comparison reproducible in agent.py."""

import math
from time import perf_counter
import cv2
import numpy as np
from ..v5.experts import TASKS
from ..v5.policy import stage
from . import agent, array, highres, taper


def texture_change(a, fit):
    """Verify a texture change around four square edges even for aliased lattices."""
    s = fit.span_px
    x, y = fit.point.x, fit.point.y
    n = min(56, int(0.18 * s))
    if n < 16:
        return 0
    # Paired in/out windows at matched edge positions, separated from the rim.
    evidence = []
    for u, v in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        side = []
        for k in (-0.27, 0, 0.27):
            std = []
            for j in (-1, 1):
                d = 0.5 * s + j * (0.6 * n + 2)
                i = round(x + u * d + k * v * s - n / 2)
                l = round(y + v * d + k * u * s - n / 2)
                if i < 0 or l < 0 or i + n > a.shape[1] or l + n > a.shape[0]:
                    break
                patch = a[l : l + n, i : i + n].astype("f")
                # Low-frequency autocorrelation rejects an increase in shot noise alone.
                q = cv2.GaussianBlur(patch, (5, 5), 1.15)
                std.append(
                    (float(patch.std()), float(q.std()) / max(0.1, float(patch.std())))
                )
            if len(std) == 2:
                side.append(
                    std[1][0] > 1.15 * std[0][0] and std[1][1] > 1.15 * std[0][1]
                )
        evidence.append(sum(side) >= 2)
    return sum(evidence)


def assess(gray, pixel_um, task, version="v6", tilts=None):
    if version == "v6" and task == TASKS[3]:
        sites = highres.propose(gray, pixel_um, task)
        if sites:
            return highres.verify(gray, pixel_um, task, sites[0].x, sites[0].y)
    result = agent.assess(gray, pixel_um, task, version, tilts)
    if version == "v6" and task == TASKS[5] and not result["accepted"]:
        fits = array._fits(gray, pixel_um, task)
        if fits:
            fit = fits[0]
            if (
                fit.axis_error < 0.03
                and fit.edge_support >= 0.90
                and fit.outer_periodicity > 1.5 * fit.inner_periodicity
                and texture_change(gray, fit) == 4
            ):
                return dict(
                    accepted=True,
                    reason="All four edges show loss of spatial texture. "
                    + fit.point.reason,
                    x=fit.point.x,
                    y=fit.point.y,
                    score=fit.point.score,
                )
    return result


def overview_proposals(a, p, task):
    """Propose places to inspect by size and topology. No fixed specimen coordinates."""
    if task in TASKS[:2]:
        # Small bright caps are only two to five pixels wide at survey scale.
        f = a.astype("f")
        bg = cv2.GaussianBlur(f, (0, 0), 5)
        diff = f - bg
        mask = (diff > max(22, 3.5 * float(np.median(abs(diff))))).astype("uint8")
        n, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            x, y, w, h, area = stats[i].tolist()
            if 2 <= area <= 150 and max(w, h) <= 2.2 * min(w, h) and (w + h) * p < 85:
                cx, cy = centers[i]
                if min(cx, cy, a.shape[1] - cx, a.shape[0] - cy) < 8:
                    continue
                radius = max(6, round(0.8 * (w + h)))
                roi = diff[
                    max(0, y - radius) : y + h + radius,
                    max(0, x - radius) : x + w + radius,
                ]
                score = float(diff[y : y + h, x : x + w].max())
                other = int((roi > 22).sum()) - area
                if score >= 45 and other < area * 0.65 + 3:
                    yield (
                        cx,
                        cy,
                        0.61 + min(0.15, score / 900) + min(area / 150, 0.27),
                        "isolated high contrast cap",
                    )
    elif task == TASKS[2]:
        # A pad is a physically large, nearly square, uniform island. Score contrast
        # on all four sides. Repeating thin electrode fingers have textured interiors.
        f = cv2.GaussianBlur(a.astype("f"), (5, 5), 0.9)
        sd = np.sqrt(
            np.maximum(0, cv2.blur(f * f, (21, 21)) - cv2.blur(f, (21, 21)) ** 2)
        )
        for side in (64, 83):
            n = int(round(side / p)) | 1
            core = cv2.blur(f, (n - 6, n - 6))
            shifts = [
                np.roll(np.roll(core, dx, 1), dy, 0)
                for dx, dy in ((n, 0), (-n, 0), (0, n), (0, -n))
            ]
            diffs = np.sort(np.stack([core - z for z in shifts]), axis=0)
            score = np.maximum(0, diffs[1]) + 0.25 * (diffs[2] + diffs[3]) - 1.7 * sd
            score[: n // 2] = score[-n // 2 :] = 0
            score[:, : n // 2] = score[:, -n // 2 :] = 0
            for _ in range(9):
                _, q, _, (x, y) = cv2.minMaxLoc(score)
                if q < 4:
                    break
                yield (
                    x,
                    y,
                    0.57 + min(0.6, q / 42),
                    "uniform square with a raised contact-pad footprint",
                )
                cv2.circle(score, (x, y), n, 0, -1)
    elif task in (TASKS[5], TASKS[6]):
        # Compact positive or negative residuals within a locally textured field.
        sign = -1 if task == TASKS[5] else 1
        f = cv2.GaussianBlur(a.astype("f"), (7, 7), 1.45)
        for size in (26, 38):
            n = round(size / p) | 1
            r = sign * (cv2.blur(f, (n, n)) - cv2.blur(f, (3 * n, 3 * n)))
            ring = [
                np.roll(np.roll(f, dx, 1), dy, 0)
                for dx, dy in ((n, 0), (-n, 0), (0, n), (0, -n))
            ]
            r += 0.65 * np.min(np.stack([sign * (f - k) for k in ring]), axis=0)
            r[:n] = r[-n:] = 0
            r[:, :n] = r[:, -n:] = 0
            for _ in range(4):
                _, q, _, (x, y) = cv2.minMaxLoc(r)
                if q < 6:
                    break
                yield (
                    x,
                    y,
                    0.88 + min(0.5, q / 38),
                    "localized contrast change across four sides",
                )
                cv2.circle(r, (x, y), n * 2, 0, -1)


class Agent(agent.Agent):
    evaluate = staticmethod(assess)
    schedule = {**agent.WIDTHS, TASKS[2]: (103,), TASKS[5]: (116,), TASKS[6]: (116,)}

    def rank(self, f, task, width):
        ranked, times = super().rank(f, task, width)
        start = perf_counter()
        if f is self.survey:
            for x, y, priority, reason in overview_proposals(
                f["gray"], f["pixel_um"], task
            ):
                sx, sy = stage(f, x, y)
                if max(abs(sx), abs(sy)) > 600:
                    continue
                ranked.append(
                    dict(
                        x=x,
                        y=y,
                        sx=sx,
                        sy=sy,
                        score=priority,
                        reason=reason,
                        neural=0.0,
                        context=0.5,
                        signals={},
                        structure=1.0,
                        morphology=min(1, priority),
                        priority=priority,
                    )
                )
        out = []
        for z in sorted(ranked, key=lambda q: -q["priority"]):
            if all(
                math.hypot(z["sx"] - q["sx"], z["sy"] - q["sy"]) > 0.38 * width
                for q in out
            ):
                out.append(z)
        times["overview"] = perf_counter() - start
        return out[:8], times

    def _pair(self, task, f, trace):
        # Estimate pivot offset from measured level focus. Require a real match
        # after compensation. Coarse focus alone cannot certify registration.
        old_focus = self.camera._focus
        height = (self.camera._wd - old_focus) * 1e6
        pair = []
        try:
            for ang in (30, 45):
                angle = math.radians(ang)
                y = f["y_um"] + height * math.tan(angle)
                focus = self.camera._wd - height * 1e-6 / math.cos(angle)
                if abs(y) > 600 or not 0.00305 <= focus <= 0.04:
                    return dict(
                        accepted=False,
                        reason="Tilt compensation exceeds calibrated range",
                    )
                self.camera._focus = focus
                g, reuse = self._view(task, dict(sx=f["x_um"], sy=y), 5.6, True, ang)
                pair.append(g)
                trace.append(
                    dict(
                        frame=g["id"],
                        tilt_deg=ang,
                        reused=reuse,
                        timing={},
                        estimated_pivot_um=height,
                    )
                )
        finally:
            self.camera._focus = old_focus
        start = perf_counter()
        result = taper.verify_pair(
            pair[0]["gray"], pair[1]["gray"], tuple(g["pixel_um"] for g in pair)
        )
        trace[-1]["timing"]["verify"] = perf_counter() - start
        trace[-1]["check"] = result
        return result
