"""Optional, conservative reuse of the single selected probe on square-array tasks."""

from time import perf_counter
import cv2
from ..v5.policy import write_json, stage
from ..v5.planner import TASKS, GOALS
from .refined import Agent as Refined, assess


def reuse(frame, task):
    if (
        task not in TASKS[5:7]
        or frame.get("role") != "alignment"
        or not frame.get("selected")
        or frame.get("tilt_deg") != 0
    ):
        return None
    if not 95 <= frame["hfw_um"] <= 155 or frame["pixel_um"] > 0.3:
        return None
    result = assess(frame["gray"], frame["pixel_um"], task)
    if result["accepted"]:
        result["stage_um"] = stage(frame, result["x"], result["y"])
        if max(map(abs, result["stage_um"])) > 600:
            return None
        result["reason"] = "Selected focus image. " + result["reason"]
        return result
    return None


class Agent(Refined):
    """Use only the current sample's already selected image. No additional exposure."""

    def begin(self, sample, start, stig=True):
        self.saved = None
        old = len(self.log.frames)
        super().begin(sample, start, stig)
        for f in self.log.frames[old:]:
            if (
                f.get("selected")
                and f["role"] == "alignment"
                and f["sample"] == self.sample
            ):
                self.saved = {
                    **f,
                    "gray": cv2.imread(str(self.log.folder / (f["id"] + ".png")), 0),
                }

    def inspect(self, task):
        start = perf_counter()
        verdict = reuse(self.saved, task) if self.saved is not None else None
        if not verdict:
            return super().inspect(task)
        elapsed = perf_counter() - start
        row = dict(
            task=task,
            goal=GOALS[task],
            specimen=self.sample,
            method=self.method,
            result=verdict,
            steps=[
                dict(
                    frame=self.saved["id"],
                    reused=True,
                    action="review alignment",
                    timing=dict(verify=elapsed),
                    check=verdict,
                )
            ],
            new_frames=0,
            wall_s=elapsed,
        )
        self.log.results.append(row)
        write_json(self.log.folder / "tasks.json", self.log.results)
        return row
