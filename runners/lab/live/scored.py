"""Scored run of one challenge with a lab policy, for Prompt 5 (12-17). NEVER started without Yilong's approval.

The policy code is the one rehearsed on the sandbox (LiveLabSession); only ``submit`` differs: it is sent to the
server, and only when three things agree: the challenge id of the server session, the task the policy plays, and
the approved id given by the person who starts the run (``approved_id``; the command line also requires the
environment variable NJ_APPROVED to name the same id). ``give_up`` is never sent.

    NJ_APPROVED=hunt-pad-crack python -m lab.live.score_run --challenge hunt-pad-crack --approved hunt-pad-crack
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..session import RunOver
from ..tasks import TaskInfo
from .live_session import LiveLabSession


def challenge_id(raw: Any) -> str | None:
    c = getattr(raw, "challenge", None)
    if isinstance(c, dict):
        return c.get("id")
    return c


class ScoredLabSession(LiveLabSession):
    def __init__(self, box: Any, task: TaskInfo, approved_id: str | None, out: Path | None = None) -> None:
        raw = getattr(box, "_s", None) or getattr(box, "raw", None)
        cid = challenge_id(raw)
        if not approved_id or cid != approved_id or task.id != approved_id:
            raise RuntimeError(f"refusing to submit: session challenge {cid!r}, task {task.id!r}, approved {approved_id!r}")
        self.approved_id = approved_id
        super().__init__(box, task, out, allow_scored=True)

    def submit(self, x: float | None = None, y: float | None = None, value: float | None = None) -> dict[str, Any]:
        self._require_open()
        answer = {k: v for k, v in (("x", x), ("y", y), ("value", value)) if v is not None}
        self.submission = {"answer": answer, "t": round(self.t, 2), "actions": self.actions + 1,
                           "controls": {k: self.controls.get(k) for k in ("stageX", "stageY", "mag", "focus", "stigX",
                                                                         "stigY", "hv", "spot", "detector")}}
        self.actions += 1
        r = self.box._c.call("submit", lambda: self.box._s.submit(**answer))
        self.submission["response"] = r
        self._note("submit", **answer, response=r)
        self.status = "submitted"
        raise RunOver("submitted")

    def give_up(self) -> None:
        self._note("would_give_up")
        self.status = "stopped-without-give-up"
        raise RunOver(self.status)
