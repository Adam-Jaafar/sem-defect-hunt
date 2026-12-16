"""Multiscale, closed-loop inspection using calibrated readings and detector pixels.

No camera is visible to the networks. The observation passed to the policy does
not include specimen IDs, seeds, Reveal data, task masks or absolute target poses.
"""

import json
import math
from dataclasses import asdict
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np
from PIL import Image

from . import experts
from .experts import TASKS
from .instrument import FrameRejected
from .planner import GOALS, WIDTHS, choose


def stage(frame, u, v):
    """Stage setting to center this pixel in an untilted, unrotated frame."""
    if abs(frame.get("tilt_deg", 0)) > 1e-5:
        raise ValueError("Recenter only in untilted views")
    h, w = frame["gray"].shape
    return (
        float(frame["x_um"] - (u - w / 2) * frame["pixel_um"]),
        float(frame["y_um"] - (v - h / 2) * frame["pixel_um"]),
    )


def array_centers(a):
    """Find large circular patterned fields by their footprint in a wide view.

    A region proposal is a place to look, never evidence of a defect.
    """
    h, w = a.shape
    blurred = cv2.GaussianBlur(a, (0, 0), w / 128)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # A broad substrate can dominate Otsu's split. Also inspect the highest
    # intensity percentiles with small holes in the lattice closed.
    masks = [binary]
    if float(blurred.std()) < 3:
        return
    k = max(3, int(w * 0.02) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    for percentile in (92, 90, 94):
        b = (blurred > np.percentile(blurred, percentile)).astype(np.uint8)
        masks.append(cv2.morphologyEx(b, cv2.MORPH_CLOSE, kernel))
    candidates = []
    for mask in masks:
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            area = cv2.contourArea(c)
            (_, _), radius = cv2.minEnclosingCircle(c)
            circularity = area / max(math.pi * radius**2, 1.0)
            if area > 0.012 * w * h and circularity > 0.74:
                candidates.append((circularity * math.sqrt(area), c))
    for _, c in sorted(candidates, key=lambda v: -v[0]):
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        if not (
            0.045 * w < radius < 0.39 * w
            and min(cx, w - cx, cy, h - cy) > 0.86 * radius
            and cv2.contourArea(c) > 0.68 * math.pi * radius**2
        ):
            continue
        for dx, dy in ((0, 0), (0.48, 0), (-0.48, 0), (0, -0.48), (0, 0.48)):
            yield dict(
                x=cx + radius * dx,
                y=cy + radius * dy,
                score=0.0,
                reason="interior of observed circular array",
                footprint=True,
            )
        break


def _json(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o).__name__)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".part")
    tmp.write_text(
        json.dumps(obj, default=_json, indent=2, allow_nan=False), encoding="utf-8"
    )
    tmp.replace(path)


class Recorder:
    """Persist each scan immediately. Analysis files reference the same PNG on reuse."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.frames, self.results = [], []
        self.begin = clock()

    def record(self, f, role, sample, task=None):
        uid = f"F{len(self.frames) + 1:03d}"
        f["id"] = uid
        a = f["gray"]
        if a.dtype != np.uint8 or a.ndim != 2:
            raise ValueError("Expected uint8 detector plane")
        Image.fromarray(a).save(self.folder / (uid + ".png"), compress_level=1)
        info = {
            k: f[k]
            for k in (
                "x_um",
                "y_um",
                "hfw_um",
                "pixel_um",
                "focus_mm",
                "wall_s",
                "readouts",
                "tilt_deg",
                "probe",
                "hv",
                "sharpness",
                "selected",
                "focus_selected",
                "stigX",
                "stigY",
            )
            if k in f
        }
        info.update(
            id=uid,
            role=role,
            sample=sample,
            task=task,
            shape=list(a.shape),
            elapsed_s=clock() - self.begin,
        )
        self.frames.append(info)
        write_json(self.folder / "frames.json", self.frames)
        print(uid, sample, role, task or "", "%.2fs" % info["wall_s"], flush=True)
        return f


class Agent:
    def __init__(
        self,
        camera,
        log,
        method="unet",
        use_claude=False,
        max_retries=1,
        array_guide=False,
    ):
        if method not in ("fusion", "unet", "jepa", "geometry"):
            raise ValueError("Unknown detector")
        self.camera, self.log = camera, log
        self.method, self.use_claude = method, use_claude
        self.max_retries = min(5, max(0, int(max_retries)))
        self.array_guide = array_guide
        self.networks = {}
        cv2.setNumThreads(1)
        if method in ("unet", "fusion"):
            from .vision import UNetDetector

            self.networks["unet"] = UNetDetector()
        if method in ("jepa", "fusion"):
            from .jepa import JEPADetector

            self.networks["jepa"] = JEPADetector()
        self.maps = {}
        self.shared = {}

    def begin(self, sample, start=None, stig=False):
        """The environment chooses an initial stage pose independently of features."""
        self.sample = sample
        self.maps.clear()
        self.shared.clear()
        if start is not None:
            self.log.record(self.camera.acquire(*start, hfw_um=423), "start", sample)
        for frame in self.camera.align(stig=stig):
            self.log.record(frame, "alignment", sample)
        self.survey = self.log.record(
            self.camera.acquire(hfw_um=1270), "survey", sample
        )

    def _infer(self, f):
        if f["id"] in self.maps:
            return self.maps[f["id"]], {}
        maps, cost = {}, {}
        for name, net in self.networks.items():
            t = clock()
            pred = net.predict(f["gray"])
            cost[name] = clock() - t
            if pred.shape != f["gray"].shape or not np.isfinite(pred).all():
                raise ValueError("Bad neural map")
            maps[name] = pred
            Image.fromarray(np.clip(255 * pred, 0, 255).astype(np.uint8)).save(
                self.log.folder / (f["id"] + "_" + name + ".png"), compress_level=1
            )
        self.maps[f["id"]] = maps
        return maps, cost

    def rank(self, f, task, width):
        maps, timing = self._infer(f)
        t = clock()
        a = f["gray"]
        h, w = a.shape
        p = f["pixel_um"]
        smooth = cv2.GaussianBlur(a.astype("f"), (5, 5), 1.25)
        gx = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0))
        gy = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
        # Edge energy targets structured regions while respecting line orientation.
        energy = gx + gy
        if task == "open_track":
            energy = gx + 0.22 * gy
        if task in ("short_circuit", "electrode_gap"):
            energy = gy + 0.22 * gx
        if task == "cracked_pad":
            energy = 0.3 * energy + smooth
        if task in TASKS[:2]:
            energy = np.maximum(smooth - cv2.GaussianBlur(smooth, (0, 0), 6), 0)
        k = max(5, min(105, int(0.46 * width / p))) | 1
        energy = cv2.blur(energy, (k, k))
        energy /= max(1.0, float(energy.max()))
        fusion = np.mean(list(maps.values()), axis=0) if maps else np.zeros_like(energy)
        scoremap = 0.42 * fusion + 0.58 * energy if maps else energy
        peaks = scoremap.copy()
        pool = [asdict(z) for z in experts.propose(a, p, task)]
        if (
            self.array_guide
            and task in (TASKS[5], TASKS[6], TASKS[8])
            and f["hfw_um"] > 800
        ):
            pool.extend(array_centers(a))
        for _ in range(16):
            _, s, _, (x, y) = cv2.minMaxLoc(peaks)
            if s <= 0:
                break
            pool.append(
                dict(x=x, y=y, score=0.0, reason="structured area for inspection")
            )
            cv2.circle(peaks, (x, y), max(6, int(width * 0.32 / p)), -1, -1)
        candidates = []
        for z in pool:
            x, y = int(round(z["x"])), int(round(z["y"]))
            if not (0 <= x < w and 0 <= y < h):
                continue
            sx, sy = stage(f, z["x"], z["y"])
            if max(abs(sx), abs(sy)) > 600:
                continue
            signals = {
                n: float(m[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4].max())
                for n, m in maps.items()
            }
            neural = float(np.mean(list(signals.values()))) if signals else 0.0
            structural = float(energy[y, x])
            priority = 0.59 * z["score"] + 0.22 * neural + 0.19 * structural
            if z.get("footprint"):
                priority += 1.0
            candidates.append(
                dict(
                    **z,
                    sx=sx,
                    sy=sy,
                    morphology=z["score"],
                    structure=structural,
                    neural=neural,
                    signals=signals,
                    priority=priority,
                )
            )
        out = []
        for z in sorted(candidates, key=lambda z: -z["priority"]):
            if all(
                math.hypot(z["sx"] - q["sx"], z["sy"] - q["sy"]) > 0.23 * width
                for q in out
            ):
                out.append(z)
                if len(out) == 8:
                    break
        timing["geometry_and_rank"] = clock() - t
        return out, timing

    def _capture(self, task, x, y, width, detail, tilt=0):
        key = (x, y, width, detail, tilt)
        if key in self.shared:
            return self.shared[key], True
        frame = self.camera.acquire(x, y, width, quality=detail, tilt_deg=tilt)
        role = "tilted" if tilt else ("detail" if detail else "search")
        self.shared[key] = self.log.record(frame, role, self.sample, task)
        return frame, False

    def _check_taper(self, frame, task, trace):
        """Keep same stage center. Register lateral displacement and reject weak matches."""
        p = frame["pixel_um"]
        points = experts.propose(frame["gray"], p, task)
        if not points:
            return dict(accepted=False, reason="no resolved pillar in top view")
        h, w = frame["gray"].shape
        z = min(points, key=lambda q: math.hypot(q.x - w / 2, q.y - h / 2))
        sx, sy = stage(frame, z.x, z.y)
        if max(abs(sx), abs(sy)) > 600:
            return dict(accepted=False, reason="outside travel limit")
        pair = []
        for angle in (30, 45):
            f, reused = self._capture(task, sx, sy, 5.0, True, angle)
            trace.append(dict(frame=f["id"], reused=reused, tilt_deg=angle))
            pair.append(f)
        a, b = pair
        if not math.isclose(a["pixel_um"], b["pixel_um"], rel_tol=1e-5):
            return dict(accepted=False, reason="tilt pair scale mismatch")
        (dx, dy), quality = cv2.phaseCorrelate(
            a["gray"].astype("f"), b["gray"].astype("f")
        )
        trace[-1].update(registration=[dx, dy, quality])
        if (
            not np.isfinite([dx, dy, quality]).all()
            or quality < 0.35
            or math.hypot(dx, dy) > w * 0.075
        ):
            return dict(accepted=False, reason="unreliable tilt registration")
        registered = cv2.warpAffine(
            b["gray"], np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]]), (w, h)
        )
        return experts.verify_taper(a["gray"], registered, a["pixel_um"], w / 2, h / 2)

    def inspect(self, task):
        widths = WIDTHS[task]
        begin = clock()
        nf = len(self.log.frames)
        trace = []
        f = self.survey
        result = dict(accepted=False, reason="no candidate within travel limits")
        first, timing = self.rank(f, task, widths[0])
        decision = "local"
        if first:
            pick, decision = choose(task, first, self.use_claude)
            first.insert(0, first.pop(pick))
        trace.append(
            dict(
                frame=f["id"],
                candidates=first,
                timing=timing,
                reused=True,
                decision=decision,
            )
        )
        attempted = set()
        fine_focused = False
        for branch in first[: self.max_retries + 1]:
            z = branch
            for depth, width in enumerate(widths):
                detail = depth == len(widths) - 1
                acquired_at = clock()
                try:
                    if (
                        self.array_guide
                        and task == TASKS[8]
                        and detail
                        and not fine_focused
                    ):
                        fine_focused = True
                        for bracket in self.camera.fine_focus(z["sx"], z["sy"]):
                            self.log.record(bracket, "fine focus", self.sample, task)
                            trace.append(dict(frame=bracket["id"], reused=False))
                    f, reused = self._capture(task, z["sx"], z["sy"], width, detail)
                except FrameRejected as exc:
                    result = dict(accepted=False, reason=str(exc))
                    trace[-1]["discarded_next"] = dict(
                        x_um=z["sx"],
                        y_um=z["sy"],
                        hfw_um=width,
                        reason=str(exc),
                        wall_s=clock() - acquired_at,
                    )
                    break
                step = dict(frame=f["id"], reused=reused)
                trace.append(step)
                if not detail:
                    candidates, cost = self.rank(f, task, widths[depth + 1])
                    step.update(candidates=candidates, timing=cost)
                    if not candidates:
                        break
                    z = candidates[0]
                    continue
                if f["id"] in attempted:
                    break
                attempted.add(f["id"])
                _, cost = self._infer(f)
                step["timing"] = cost
                h, w = f["gray"].shape
                t = clock()
                if task == TASKS[-1]:
                    try:
                        result = self._check_taper(f, task, trace)
                    except FrameRejected as exc:
                        result = dict(accepted=False, reason=str(exc))
                        trace[-1]["discarded_next"] = dict(
                            reason=str(exc), wall_s=clock() - t
                        )
                else:
                    result = experts.verify(
                        f["gray"], f["pixel_um"], task, w / 2, h / 2
                    )
                    cost["verify"] = clock() - t
                if result["accepted"] and task != TASKS[-1]:
                    result["stage_um"] = stage(f, result["x"], result["y"])
                step["check"] = result
            if result["accepted"]:
                break
        out = dict(
            task=task,
            goal=GOALS[task],
            specimen=self.sample,
            method=self.method,
            result=result,
            steps=trace,
            new_frames=len(self.log.frames) - nf,
            wall_s=clock() - begin,
        )
        self.log.results.append(out)
        write_json(self.log.folder / "tasks.json", self.log.results)
        print(
            task,
            "candidate" if result["accepted"] else "abstain",
            result["reason"],
            "%.2fs" % out["wall_s"],
            flush=True,
        )
        return out
