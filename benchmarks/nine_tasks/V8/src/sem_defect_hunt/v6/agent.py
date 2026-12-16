"""A bounded, observation-driven search policy. No access to Reveal or target poses."""

from dataclasses import asdict
import math
from time import perf_counter as clock
import cv2
import numpy as np
from ..v5 import experts
from ..v5.experts import TASKS
from ..v5.instrument import FrameRejected
from ..v5.planner import GOALS, choose
from ..v5.policy import Agent as BaseAgent, stage, write_json
from . import circuits, array, taper, optics
from .context import ContextModel
from .rl import next_action

WIDTHS = dict(
    zip(
        TASKS,
        [
            (95,),
            (95,),
            (218, 92),
            (196, 43, 16),
            (196, 43, 25),
            (124,),
            (124,),
            (205, 38, 7),
            (124, 22, 5.6),
        ],
    )
)


def specialist(task):
    if task not in TASKS:
        raise ValueError("Unknown task")
    if task in TASKS[:2]:
        return experts
    if task in (TASKS[5], TASKS[6], TASKS[-1]):
        return array
    return circuits


def assess(gray, pixel_um, task, version="v6", tilts=None):
    """Single field comparison. Never use the annotated location to select an object."""
    if version not in ("v5", "v6"):
        raise ValueError("Unknown version")
    model = specialist(task) if version == "v6" else experts
    if task == TASKS[-1]:
        if tilts is None:
            return dict(
                accepted=False, reason="Need two tilted views with visible sidewalls"
            )
        if version == "v6":
            return taper.verify_pair(*tilts, pixel_um)
        return experts.verify_taper(
            *tilts, pixel_um, gray.shape[1] / 2, gray.shape[0] / 2
        )
    candidates = model.propose(gray, pixel_um, task)
    if not candidates:
        return dict(accepted=False, reason="No matching geometry")
    z = candidates[0]
    return model.verify(gray, pixel_um, task, z.x, z.y)


def select_region(pool, observed, peaks, width, learned):
    """Enforce an unvisited region even if the experimental Q policy asks to stop."""
    prior = [float(np.clip(q["priority"], 0, 1)) for q in pool]
    remaining = [i for i, s in enumerate(observed) if s is None]
    if not remaining:
        return "exhausted", None
    best = max(remaining, key=prior.__getitem__)
    if not learned:
        return "rank", best
    tiles = [(-q["sx"] - width / 2, -q["sy"] - 0.375 * width) for q in pool]
    act, i = next_action(prior, observed, tiles, peaks, (width, 0.75 * width))
    if i not in remaining:
        return act + " overridden after failed verification", best
    return act, i


class Agent(BaseAgent):
    evaluate = staticmethod(assess)
    schedule = WIDTHS

    def __init__(
        self, camera, log, regions=3, learned=False, use_claude=False, method="unet"
    ):
        super().__init__(camera, log, method, use_claude, regions - 1, True)
        self.ctx = ContextModel()
        self.learned = learned
        self.regions = max(1, min(int(regions), 8))

    def begin(self, sample, start, stig=True):
        self.sample = sample
        self.maps.clear()
        self.shared.clear()
        self.survey = self.log.record(
            self.camera.acquire(*start, hfw_um=1270), "survey", sample
        )
        a = self.survey["gray"].astype("f")
        m = cv2.GaussianBlur(a, (7, 7), 1)
        edges = cv2.blur(
            abs(cv2.Sobel(m, -1, 1, 0)) + abs(cv2.Sobel(m, -1, 0, 1)), (33, 33)
        )
        y, x = np.unravel_index(
            edges[18:-18, 18:-18].argmax(), edges[18:-18, 18:-18].shape
        )
        sx, sy = stage(self.survey, int(x) + 18, int(y) + 18)
        pos = tuple(float(np.clip(v, -560, 560)) for v in (sx, sy))
        for f in optics.align(self.camera, *pos, 120, stig=stig):
            self.log.record(f, "alignment", sample)

    def rank(self, f, task, width):
        pool, cost = super().rank(f, task, width)
        start = clock()
        a = f["gray"]
        h, w = a.shape
        if specialist(task) != experts and f["hfw_um"] < 400:
            for item in specialist(task).propose(a, f["pixel_um"], task)[:6]:
                sx, sy = stage(f, item.x, item.y)
                if max(abs(sx), abs(sy)) > 600:
                    continue
                pool.append(
                    dict(
                        **asdict(item),
                        sx=sx,
                        sy=sy,
                        neural=0.0,
                        structure=1.0,
                        morphology=item.score,
                        priority=0.45 + 0.54 * item.score,
                    )
                )
        for c in pool:
            x = int(np.clip(round(c["x"]), 64, w - 64))
            y = int(np.clip(round(c["y"]), 64, h - 64))
            c["context"] = float(
                self.ctx.score(a[y - 64 : y + 64, x - 64 : x + 64], task)
            )
            c["priority"] += 0.12 * (c["context"] - 0.5)
        ranked = []
        for z in sorted(pool, key=lambda e: -e["priority"]):
            if all(
                math.hypot(z["sx"] - q["sx"], z["sy"] - q["sy"]) > 0.27 * width
                for q in ranked
            ):
                ranked.append(z)
        cost["context_and_refine"] = clock() - start
        return ranked[:8], cost

    def _view(self, task, z, width, detail, tilt=0):
        # Reuse fields when at least 94% of each dimension is shared.
        x, y = z["sx"], z["sy"]
        for (u, v, w, d, t), f in self.shared.items():
            if (
                (w, d, t) == (width, detail, tilt)
                and not tilt
                and abs(x - u) < 0.06 * w
                and abs(y - v) < 0.045 * w
            ):
                return f, True
        return self._capture(task, x, y, width, detail, tilt)

    def _pair(self, task, f, trace):
        z = dict(sx=f["x_um"], sy=f["y_um"])
        pair = []
        for ang in (30, 45):
            g, reused = self._view(task, z, 5.6, True, ang)
            pair.append(g)
            trace.append(dict(frame=g["id"], tilt_deg=ang, reused=reused, timing={}))
        t = clock()
        result = taper.verify_pair(
            pair[0]["gray"], pair[1]["gray"], tuple(g["pixel_um"] for g in pair)
        )
        trace[-1]["timing"]["verify"] = clock() - t
        trace[-1]["check"] = result
        return result

    def inspect(self, task):
        t0 = clock()
        nf = len(self.log.frames)
        widths = self.schedule[task]
        pool, cost = self.rank(self.survey, task, widths[0])
        choice = "local"
        if pool:
            i, choice = choose(task, pool, self.use_claude)
            pool.insert(0, pool.pop(i))
        trace = [
            dict(
                frame=self.survey["id"],
                reused=True,
                candidates=pool,
                timing=cost,
                decision=choice,
            )
        ]
        observed = [None] * len(pool)
        peaks = observed.copy()
        result = dict(accepted=False, reason="No viable region within travel limits")
        seen = set()
        for branch in range(min(self.regions, len(pool))):
            action, idx = select_region(pool, observed, peaks, widths[0], self.learned)
            if not branch and choice == "claude":
                action, idx = "claude", 0
            if idx is None:
                break
            z = pool[idx]
            observed[idx] = 0.0
            for j, width in enumerate(widths):
                detail = j == len(widths) - 1
                try:
                    f, reuse = self._view(task, z, width, detail)
                    step = dict(
                        frame=f["id"],
                        reused=reuse,
                        region=branch + 1,
                        choice=idx,
                        action=action if not j else "refine",
                        timing={},
                    )
                    trace.append(step)
                    if f["id"] in seen:
                        break
                    seen.add(f["id"])
                    if detail:
                        maps, cost = self._infer(f)
                    else:
                        candidates, cost = self.rank(f, task, widths[j + 1])
                        step["candidates"] = candidates
                        maps = self.maps[f["id"]]
                    step["timing"] = cost
                    if not j and maps:
                        scoremap = np.mean(list(maps.values()), axis=0)
                        _, p, _, xy = cv2.minMaxLoc(scoremap)
                        observed[idx] = float(np.clip(p, 0, 1))
                        peaks[idx] = tuple(-a for a in stage(f, *xy))
                    if not detail:
                        if not candidates:
                            break
                        z = candidates[0]
                        continue
                    if task == TASKS[-1]:
                        result = self._pair(task, f, trace)
                    else:
                        t = clock()
                        result = self.evaluate(f["gray"], f["pixel_um"], task)
                        cost["verify"] = clock() - t
                        if result["accepted"]:
                            result["stage_um"] = stage(f, result["x"], result["y"])
                        step["check"] = result
                except FrameRejected as exc:
                    result = dict(accepted=False, reason=str(exc))
                    trace[-1]["discarded_next"] = dict(reason=str(exc))
                    break
            if result["accepted"]:
                break
        row = dict(
            task=task,
            goal=GOALS[task],
            specimen=self.sample,
            method=self.method,
            result=result,
            steps=trace,
            new_frames=len(self.log.frames) - nf,
            wall_s=clock() - t0,
        )
        self.log.results.append(row)
        write_json(self.log.folder / "tasks.json", self.log.results)
        print(task, result["accepted"], result["reason"], flush=True)
        return row
