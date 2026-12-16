"""One task-aware search loop. Observations contain detector pixels and readings only."""

from __future__ import annotations
from importlib import import_module
from math import cos, radians, tan
from time import perf_counter
import cv2
import numpy as np
from ..v5.experts import TASKS
from ..v5.planner import GOALS
from ..v5.instrument import FrameRejected
from ..v5.policy import write_json

MODULES = (
    "particles",
    "particles",
    "soi",
    "wires",
    "wires",
    "arrays",
    "arrays",
    "soi",
    "arrays",
)
BUDGET = (3, 3, 6, 7, 7, 3, 3, 9, 3)
REFINE = (68, 68, 84, 18, 25, 116, 116, 7, 5.6)
STRUCTURES = (
    "isolated bright object",
    "isolated bright object",
    "contact pad row",
    "vertical conductor bank",
    "horizontal conductor bank",
    "missing-pillar patch",
    "film patch",
    "electrode bank",
    "test lattice",
)


def height(sample):
    """Nominal working-plane offset from the tilt pivot, in µm."""
    return 82.0 if sample == "metalens" else 88.0


def calibrate(f):
    """Correct the nominal scan pitch for focus offset from the pivot."""
    stage = f["readouts"]["stage"]
    corrected = f["pixel_um"] * (
        1 + (float(stage["wd"]) - f["focus_mm"] * 0.001) / 0.04
    )
    if not np.isfinite(corrected) or corrected <= 0:
        raise ValueError("Invalid pitch")
    return dict(f, pixel_um=float(corrected))


def centered(f, x, y):
    if f["tilt_deg"]:
        raise ValueError("Require a zero tilt frame")
    h, w = f["gray"].shape
    if not 0 <= x < w or not 0 <= y < h:
        raise ValueError("Proposal outside detector")
    return (
        f["x_um"] - (float(x) + 0.5 - 0.5 * w) * f["pixel_um"],
        f["y_um"] - (float(y) + 0.5 - 0.5 * h) * f["pixel_um"],
    )


def in_bounds(x, y, w):
    return bool(
        np.isfinite([x, y, w]).all()
        and max(abs(x), abs(y)) <= 600.000001
        and 1.53 <= w <= 1270.00001
    )


def validate(r, task):
    """Do not convert a weak proposal, implausible value or a missing unit to an answer."""
    if not r.get("accepted"):
        return r
    unit = {
        "particle_diameter": "um",
        "unetched_film": "um",
        "pillar_taper": "rad",
    }.get(task)
    if unit and (
        r.get("unit") != unit
        or not np.isfinite(r.get("value", np.nan))
        or r.get("value", -1) < 0
        or (r.get("value") == 0 and unit == "um")
    ):
        return dict(
            accepted=False, reason="Measurement is missing physical calibration"
        )
    return r


class Agent:
    modules = MODULES
    angle_module = "edge_taper"
    name = "structural"

    def __init__(self, camera, log, limit=None):
        self.camera = camera
        self.log = log
        self.limit = limit
        cv2.setNumThreads(1)

    def begin(self, sample, order=-1, previous=None):
        self.sample = sample
        self.cache = {}
        self.surveys = []
        self.camera._focus = self.camera._wd - height(sample) * 1e-6
        if previous is None:
            for role, y in zip(("survey", "supplement"), (150 * order, -150 * order)):
                f = self.camera.acquire(0.0, float(y), 1270, quality=False)
                self.surveys.append(calibrate(self.log.record(f, role, self.sample)))
        else:
            if len(previous) != 2:
                raise ValueError("Incomplete paired survey")
            for f in previous:
                if (
                    f["sample"] != sample
                    or abs(f["x_um"]) > 0.005
                    or abs(abs(f["y_um"]) - 150) > 0.005
                    or abs(f["hfw_um"] - 1270) > 0.1
                    or f["gray"].shape != (384, 512)
                    or abs(f["focus_mm"] - 1000 * self.camera._focus) > 0.0005
                ):
                    raise ValueError("Incompatible survey")
                self.surveys.append(calibrate(f))
            if abs(sum(f["y_um"] for f in previous)) > 0.005:
                raise ValueError("Missing survey panel")

    def scan(self, task, site, angle=0):
        x, y, w = map(float, site)
        if not in_bounds(x, y, w):
            raise ValueError("Outside stage range")
        # Cache only fields with the same FOV, orientation and near-identical centers.
        key = (x, y, w, angle, self.camera._focus)
        for (u, v, z, a, focus), f in self.cache.items():
            if (
                a == angle
                and focus == key[-1]
                and w == z
                and abs(x - u) < 0.015 * w
                and abs(y - v) < 0.011 * w
            ):
                return f, True
        raw = self.camera.acquire(x, y, w, quality=True, tilt_deg=angle)
        frame = calibrate(
            self.log.record(raw, "tilted" if angle else "detail", self.sample, task)
        )
        self.cache[key] = frame
        return frame, False

    def pair(self, task, level, steps, detector):
        """Tilt compensation is estimated from the nominal plane. Matching is mandatory."""
        saved = self.camera._focus
        views = [level]
        try:
            for degree in (30, 45):
                a = radians(degree)
                h = height(self.sample) + 0.30
                self.camera._focus = self.camera._wd - h * 1e-6 / cos(a)
                dest = (level["x_um"], level["y_um"] + h * tan(a), 5.6)
                if not in_bounds(*dest):
                    return dict(accepted=False, reason="Tilt would exceed travel")
                f, used = self.scan(task, dest, degree)
                steps.append(
                    dict(
                        frame=f["id"],
                        reused=used,
                        action=f"Inspect sidewalls at {degree} degrees",
                        timing={},
                        tilt_deg=degree,
                    )
                )
                views.append(f)
        finally:
            self.camera._focus = saved
        t = perf_counter()
        result = validate(
            detector.verify_taper(
                *(f["gray"] for f in views), tuple(f["pixel_um"] for f in views)
            ),
            task,
        )
        steps[-1]["timing"]["verify"] = perf_counter() - t
        steps[-1]["check"] = result
        return result

    def align_taper(self, site, steps):
        if callable(getattr(self.camera, "prepare_taper", None)):
            t = perf_counter()
            self.camera.prepare_taper()
            self.camera._focus = self.camera._wd - 82.32e-6
            self.cache.clear()
            steps[-1]["timing"]["stigmation"] = perf_counter() - t

    def inspect(self, task):
        start = perf_counter()
        i = TASKS.index(task)
        det = import_module("." + self.modules[i], __package__)
        initial = len(self.log.frames)
        steps = [
            dict(
                frame=f["id"],
                action="Survey one half of the travel range"
                if k == 0
                else "Cover the opposite edge",
                reused=True,
                timing={},
            )
            for k, f in enumerate(self.surveys)
        ]
        t = perf_counter()
        queue = [
            (tuple(float(v) for v in win), False)
            for win in det.windows(self.surveys, task)
            if in_bounds(*win)
        ]
        # Re-measure an already centered, resolved particle before moving.
        # The cache is cleared when the specimen changes.
        if task == TASKS[1] and queue:
            x, y, _ = queue[0][0]
            for u, v, w, a, focus in self.cache:
                if (
                    not a
                    and focus == self.camera._focus
                    and w <= 95
                    and abs(u - x) < 0.1 * w
                    and abs(v - y) < 0.1 * w
                ):
                    queue[0] = ((u, v, w), False)
                    break
        steps[-1]["timing"]["plan"] = perf_counter() - t
        steps[-1]["windows_um"] = [list(s[0]) for s in queue]
        checked = set()
        result = dict(accepted=False, reason="No supporting structure in the survey")
        used = 0
        cap = BUDGET[i] if self.limit is None else min(self.limit, BUDGET[i])
        if i == 8 and queue and cap:
            self.align_taper(queue[0][0], steps)
        while queue and used < cap:
            site, refine = queue.pop(0)
            try:
                f, reused = self.scan(task, site)
                if f["id"] in checked:
                    continue
                checked.add(f["id"])
                used += 1
                step = dict(
                    frame=f["id"],
                    action=("Confirm " if refine else "Inspect ") + STRUCTURES[i],
                    reused=reused,
                    timing={},
                    region=used,
                )
                steps.append(step)
                t = perf_counter()
                answer = validate(det.detect(f["gray"], f["pixel_um"], task), task)
                step["timing"]["verify"] = perf_counter() - t
                result = dict(answer)
                if i == 8:
                    if result.get("ready_for_tilt"):
                        measure = import_module(
                            "." + self.angle_module, __package__
                        ).measure

                        t = perf_counter()
                        estimate = validate(measure(f["gray"], f["pixel_um"]), task)
                        step["timing"]["edge_measure"] = perf_counter() - t
                        if estimate["accepted"]:
                            result = estimate
                            step["check"] = result
                            break
                        step["edge_rejection"] = estimate["reason"]
                    if result.get("ready_for_tilt") and cap - used >= 2:
                        step["check"] = answer
                        result = self.pair(task, f, steps, det)
                    else:
                        result["accepted"] = False
                        step["check"] = result
                    break
                if answer.get("accepted") or answer.get("refine"):
                    point = centered(f, answer["x"], answer["y"])
                    if max(map(abs, point)) > 600:
                        result = dict(
                            accepted=False, reason="Outside calibrated travel"
                        )
                    elif answer.get("accepted"):
                        result["stage_um"] = point
                    elif not refine and site[2] > REFINE[i] * 1.06:
                        queue.insert(0, ((*point, REFINE[i]), True))
                step["check"] = result
                if result["accepted"]:
                    break
            except FrameRejected as e:
                result = dict(accepted=False, reason=str(e))
                steps[-1]["discarded_next"] = dict(reason=str(e), window_um=list(site))
                if i == 8:
                    break
        row = dict(
            task=task,
            goal=(
                "Estimate taper from vertical in radians on the test lattice."
                if i == 8
                else GOALS[task]
            ),
            specimen=self.sample,
            method=self.name,
            result=result,
            steps=steps,
            new_frames=len(self.log.frames) - initial,
            wall_s=perf_counter() - start,
        )
        self.log.results.append(row)
        write_json(self.log.folder / "tasks.json", self.log.results)
        print(task, result["accepted"], result["reason"], flush=True)
        return row


class RevisedAgent(Agent):
    """Only recheck unsupported wire and electrode candidates and correct calibration."""

    name = "structural-recheck"
    modules = tuple(
        {3: "track_retry", 7: "gap_retry"}.get(i, s) for i, s in enumerate(MODULES)
    )
    angle_module = "taper_calibrated"
