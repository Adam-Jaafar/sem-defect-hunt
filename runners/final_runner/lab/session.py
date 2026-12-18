"""Offline session that charges actions and time the way the server does.

``LabSession`` exposes the subset of the ``semtwin`` session API that our
agents use (set, act, acquire, wait, readouts, get, submit) on top of an
offline environment. It adds what the bare offline environments lack:

* one action per write call (``set`` with many controls is one write),
  ``submit`` included; the run ends when the action budget is spent;
* a wall-clock model: modelled request costs plus the policy's own measured
  compute time between calls; the run ends at the time budget;
* read-outs restricted to the fields the live server returns (no detector,
  contrast, brightness, stigmator or scan rotation in them);
* locked actions refused, one submission, the official score formula.

It never talks to a server. ``challenge`` is ``None`` like a sandbox session.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Callable

import numpy as np

from .tasks import TaskInfo, official_score, quality
from .timing import TimeModel

# Read-out keys the live server returns (observed in a sandbox, server 1.15.0). Note that
# detector, hv, spot and dwell ARE read-outs, while srot, stigX/Y, contrast and brightness are not.
LIVE_READOUT_KEYS = (
    "t", "vacuum", "lowVac", "pressure", "sampleLoaded", "coat", "beam", "beamLevel", "emission",
    "probeCurrent", "hv", "landing", "mag", "hfw", "pixel", "focus", "spot", "dwell", "frameTime",
    "detector", "stage", "wdMin", "touchAlarm", "charging", "gunTransmission", "scan", "xover",
    "message", "panel",
)


class RunOver(Exception):
    """The run ended (budget spent or answer given); further calls are refused."""

    def __init__(self, status: str):
        super().__init__(status)
        self.status = status


class LockedAction(Exception):
    """Mirror of the server's 422 unknown_action for a locked action."""


class LabSession:
    challenge = None  # same marker as a semtwin sandbox session

    def __init__(
        self,
        task: TaskInfo,
        env: Any,
        time_model: TimeModel,
        readout_mode: str = "live",
        image_bits: int = 16,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.task = task
        self.env = env
        self.tm = time_model
        self.readout_mode = readout_mode
        self.image_bits = image_bits
        self._clock = clock
        self._last = clock()

        self.status = "running"
        self.t_model = 0.0
        self.t_compute = 0.0
        self.actions = 0
        self.set_calls = 0
        self.acquire_calls = 0
        self.read_calls = 0
        self.wait_s = 0.0
        self.phase = "start"
        self.phase_time: dict[str, float] = defaultdict(float)
        self.phase_actions: dict[str, int] = defaultdict(int)
        self.submission: dict[str, Any] | None = None

    # ------------------------------------------------------------------ clock
    @property
    def t(self) -> float:
        return self.t_model + self.t_compute

    def _enter(self) -> None:
        now = self._clock()
        dt = (now - self._last) * self.tm.compute_scale
        self.t_compute += dt
        self.phase_time[self.phase] += dt
        self._require_open()
        self._check_time()

    def _leave(self, cost: float) -> None:
        self.t_model += cost
        self.phase_time[self.phase] += cost
        self._last = self._clock()
        self._check_time()

    def _require_open(self) -> None:
        if self.status != "running":
            raise RunOver(self.status)

    def _check_time(self) -> None:
        if self.status == "running" and self.t >= self.task.time_budget_s:
            self.status = "budget-time"
            raise RunOver(self.status)

    def _write(self) -> None:
        self.actions += 1
        self.phase_actions[self.phase] += 1

    def _after_write(self) -> None:
        if self.status == "running" and self.actions >= self.task.action_budget:
            self.status = "budget-actions"

    # ------------------------------------------------------------- API subset
    def set(self, **controls: Any) -> dict[str, Any]:
        self._enter()
        self._write()
        self.set_calls += 1
        for key in ("seed", "specimen"):
            if key in controls and key in self.task.locked:
                raise LockedAction(key)
        self.env.set(**controls)
        self._leave(self.tm.set_cost())
        self._after_write()
        return {"ok": True, "applied": dict(controls), "errors": {}}

    def act(self, name: str) -> dict[str, Any]:
        self._enter()
        if name in self.task.locked:
            self._leave(self.tm.set_cost())
            raise LockedAction(name)
        self._write()
        self.env.act(name)
        self._leave(self.tm.set_cost())
        self._after_write()
        return {"ok": True}

    press = act

    def acquire(self) -> tuple[np.ndarray, dict[str, Any]]:
        self._enter()
        self.acquire_calls += 1
        w, h = self.env.resolution()
        dwell = float(self.env.controls.get("dwell", 1e-6))
        img, ro = self.env.render()
        img = self._to_bits(img)
        self._leave(self.tm.acquire_cost(w, h, dwell))
        return img, self._filter(ro)

    def readouts(self) -> dict[str, Any]:
        self._enter()
        self.read_calls += 1
        ro = self.env.readouts()
        self._leave(self.tm.read_cost())
        return self._filter(ro)

    def get(self) -> dict[str, Any]:
        self._enter()
        self.read_calls += 1
        out = dict(self.env.controls)
        self._leave(self.tm.read_cost())
        return out

    def wait(self, seconds: float) -> dict[str, Any]:
        self._enter()
        seconds = max(0.0, min(60.0, float(seconds)))
        self.env.wait(seconds)
        self.wait_s += seconds
        self._leave(self.tm.wait_cost(seconds))
        return self._filter(self.env.readouts())

    def submit(self, x: float | None = None, y: float | None = None, value: float | None = None) -> dict[str, Any]:
        self._enter()
        prev_phase, self.phase = self.phase, "submit"
        self._write()
        if self.task.answer == "locate":
            if x is None or y is None:
                x, y = self.env.controls["stageX"], self.env.controls["stageY"]
            ok, err, reasons = self.env.judge_locate(float(x), float(y), self.task.tolerance)
        else:
            if value is None:
                raise ValueError("measure tasks need value=")
            ok, err, reasons = self.env.judge_measure(float(value), self.task.tolerance)
        self._leave(self.tm.set_cost())
        self.phase = prev_phase
        t = self.t
        q = quality(err, self.task.tolerance) if ok else 0.0
        score = official_score(self.task, q, t, alarms=self.env.touch_alarms) if ok else 0.0
        self.status = "solved" if ok else "wrong"
        self.submission = {
            "correct": ok, "error": err, "q": q, "score": score, "t": t,
            "reasons": reasons, "answer": {"x": x, "y": y, "value": value},
        }
        return {"correct": ok, "reason": "correct" if ok else ";".join(reasons), "score": score,
                "attempts_left": 0, "status": self.status}

    def give_up(self) -> None:
        self._enter()
        self.status = "given-up"

    def close(self) -> None:  # sandbox API compatibility; nothing to release
        pass

    # --------------------------------------------------------------- helpers
    def _to_bits(self, img: np.ndarray) -> np.ndarray:
        img = np.asarray(img)
        if self.image_bits == 16 and img.dtype == np.uint8:
            return img.astype(np.uint16) * 257
        if self.image_bits == 8 and img.dtype == np.uint16:
            return (img // 257).astype(np.uint8)
        return img

    def _filter(self, ro: dict[str, Any]) -> dict[str, Any]:
        if self.readout_mode == "rich":
            return dict(ro)
        return {k: ro[k] for k in LIVE_READOUT_KEYS if k in ro}
