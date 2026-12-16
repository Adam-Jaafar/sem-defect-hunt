"""LabSession-compatible wrapper around one of OUR sandbox sessions, for no-submit rehearsals.

A policy written for ``lab.session.LabSession`` runs unchanged on the live sandbox:

* ``set`` / ``act`` are one action each, counted here against the task's action budget;
* ``acquire`` waits one frame time on the server (``Sandbox.acquire``) and returns the image and its
  read-outs; every frame's ``charging`` flag and ``probeCurrent`` are logged (Fable, scan_mark: charging at
  the track starts, 3 kV spot 7);
* ``t`` is the instrument clock since the start, or the wall clock if the read-outs carry no clock;
* ``submit`` and ``give_up`` NEVER reach the server: the answer the policy would give is recorded and the
  run ends with ``RunOver("rehearsal")``. Scored challenges are never opened here: the wrapper only accepts
  a session whose ``challenge`` is None.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np


def _json_default(o: Any) -> Any:
    try:
        return float(o)
    except (TypeError, ValueError):
        return str(o)

from ..session import LIVE_READOUT_KEYS, RunOver
from ..tasks import TaskInfo


class LiveLabSession:
    challenge = None

    def __init__(self, box: Any, task: TaskInfo, out: Path | None = None, save_frames: bool = True,
                 allow_scored: bool = False) -> None:
        raw = getattr(box, "raw", None) or getattr(box, "_s", None)
        if not allow_scored and raw is not None and getattr(raw, "challenge", None) is not None:
            raise RuntimeError("refusing a scored session: rehearsals run on our sandbox only")
        self.box, self.task = box, task
        self.out = Path(out) if out else None
        self.save_frames = save_frames and self.out is not None
        if self.out:
            (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self.status = "running"
        self.actions = 0
        self.phase = "start"
        self.submission: dict[str, Any] | None = None
        self.log: list[dict[str, Any]] = []
        self.controls: dict[str, Any] = dict(box.get())
        self._frame_times: dict[tuple[str, float], float] = {}
        self._t0_wall = time.time()
        self._t0_inst: float | None = None
        self._t_inst: float | None = None
        self.n_frames = 0

    # ------------------------------------------------------------------ clock
    @property
    def t(self) -> float:
        if self._t0_inst is not None and self._t_inst is not None:
            return float(self._t_inst - self._t0_inst)
        return time.time() - self._t0_wall

    @property
    def wall_t(self) -> float:
        """Wall-clock seconds since this session object was made. The score and the time budget count wall time
        minus the server's wait for the engine page, so this is an upper bound of the time that counts."""
        return time.time() - self._t0_wall

    def _clock(self, ro: dict[str, Any] | None) -> None:
        t = (ro or {}).get("t")
        if t is None:
            return
        if self._t0_inst is None:
            self._t0_inst = float(t)
        self._t_inst = float(t)

    def _require_open(self) -> None:
        if self.status != "running":
            raise RunOver(self.status)
        if self.t >= self.task.time_budget_s:
            self.status = "budget-time"
            raise RunOver(self.status)

    def _write(self) -> None:
        self._require_open()
        if self.actions >= self.task.action_budget:
            self.status = "budget-actions"
            raise RunOver(self.status)
        self.actions += 1

    def _note(self, kind: str, **kw: Any) -> None:
        self.log.append({"kind": kind, "phase": self.phase, "t": round(self.t, 2), "actions": self.actions, **kw})

    # ------------------------------------------------------------- API subset
    def set(self, **controls: Any) -> dict[str, Any]:
        self._write()
        r = self.box.set(op=f"set_{self.phase}", **controls)
        applied = (r or {}).get("applied") or {}
        self.controls.update(applied or controls)
        self._note("set", controls={k: v for k, v in controls.items()}, errors=(r or {}).get("errors"))
        return r

    def act(self, name: str) -> dict[str, Any]:
        self._write()
        r = self.box.act(name)
        self._note("act", name=name)
        return r

    press = act

    def _frame_time(self) -> float:
        key = (str(self.controls.get("res")), float(self.controls.get("dwell", 0.0) or 0.0))
        if key not in self._frame_times:
            self._frame_times[key] = float(self.box.readouts()["frameTime"])
        return self._frame_times[key]

    def acquire(self) -> tuple[np.ndarray, dict[str, Any]]:
        self._require_open()
        img, png, reply = self.box.acquire(self._frame_time())
        ro = dict(reply.get("readouts") or {})
        self.controls.update(reply.get("controls") or {})
        self._clock(ro)
        self.n_frames += 1
        name = f"{self.n_frames:03d}_{self.phase}.png"
        if self.save_frames:
            (self.out / "frames" / name).write_bytes(png)
        try:
            from ..recog.drift import parse_drift  # noqa: PLC0415

            drift = parse_drift(ro)
        except Exception:  # noqa: BLE001  (a log field only)
            drift = None
        stage = ro.get("stage") or {}
        self._note("frame", file=name, charging=ro.get("charging"), probeCurrent=ro.get("probeCurrent"),
                   mag=ro.get("mag"), hv=ro.get("hv"), spot=ro.get("spot"), drift_m=drift,
                   stage_um=[round(float(stage[k]) * 1e6, 3) for k in ("x", "y") if stage.get(k) is not None] or None,
                   focus=ro.get("focus"))
        return img, {k: ro[k] for k in LIVE_READOUT_KEYS if k in ro}

    def readouts(self) -> dict[str, Any]:
        self._require_open()
        ro = self.box.readouts()
        self._clock(ro)
        return {k: ro[k] for k in LIVE_READOUT_KEYS if k in ro}

    def get(self) -> dict[str, Any]:
        self._require_open()
        c = dict(self.box.get())
        self.controls.update(c)
        return c

    def wait(self, seconds: float) -> dict[str, Any]:
        self._require_open()
        r = self.box.wait(max(0.0, min(60.0, float(seconds))))
        self._clock((r or {}).get("readouts") or r)
        return r

    def submit(self, x: float | None = None, y: float | None = None, value: float | None = None) -> dict[str, Any]:
        """Never sent: record the answer the policy would give and end the rehearsal."""
        self._require_open()
        self.submission = {"answer": {"x": x, "y": y, "value": value}, "t": round(self.t, 2), "actions": self.actions + 1,
                           "controls": {k: self.controls.get(k) for k in ("stageX", "stageY", "mag", "focus", "stigX",
                                                                         "stigY", "hv", "spot", "detector")}}
        self._note("would_submit", **self.submission["answer"])
        self.status = "rehearsal"
        raise RunOver("rehearsal")

    def give_up(self) -> None:
        self._note("would_give_up")
        self.status = "rehearsal-gave-up"
        raise RunOver(self.status)

    def close(self) -> None:  # the sandbox context manager closes the session
        pass

    def save(self) -> None:
        if self.out:
            (self.out / "rehearsal.json").write_text(json.dumps(
                {"task": self.task.id, "status": self.status, "actions": self.actions, "t": round(self.t, 2),
                 "frames": self.n_frames, "submission": self.submission, "log": self.log,
                 "policy_log": getattr(self, "policy_log", [])}, indent=1, default=_json_default))
