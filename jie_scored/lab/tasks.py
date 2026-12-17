"""The nine scored challenges, their budgets, tolerances and the official score.

Definitions come from ``lab/data/challenges.json``, a copy of the public
challenge descriptions (GET /v1/challenges) with the per-operator run status
removed. Only the scored ``hunt-*`` definitions are loaded; practice
challenges (``try-hunt-*``) are never used by the lab.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# not in git: save GET /v1/challenges there, or set SEM_CHALLENGES to a copy
DATA = Path(os.environ.get("SEM_CHALLENGES", Path(__file__).resolve().parent / "data" / "challenges.json"))

TASK_IDS = (
    "hunt-particle-find",
    "hunt-particle-size",
    "hunt-pad-crack",
    "hunt-track-crack",
    "hunt-track-short",
    "hunt-patch-etched",
    "hunt-patch-unetched",
    "hunt-gap-particle",
    "hunt-cone-angle",
)


@dataclass(frozen=True)
class TaskInfo:
    id: str
    title: str
    brief: str
    specimen: str
    answer: str  # "locate" or "measure"
    tolerance: float  # metres for locate, relative for measure
    time_budget_s: float
    action_budget: int
    attempts: int
    base: float
    t_ref: float
    alarm_penalty: float
    attempt_penalty: float
    locked: tuple[str, ...]
    start: dict[str, Any] = field(default_factory=dict)

    @property
    def short(self) -> str:
        return self.id.removeprefix("hunt-")


def load_tasks(path: Path = DATA) -> dict[str, TaskInfo]:
    raw = json.loads(Path(path).read_text())
    tasks: dict[str, TaskInfo] = {}
    for tid in TASK_IDS:
        c = raw[tid]
        sc = c["scoring"]
        tasks[tid] = TaskInfo(
            id=tid,
            title=c["title"],
            brief=c["brief"],
            specimen=c["specimen"],
            answer=c["answer"],
            tolerance=float(c["answer_format"]["tolerance"]),
            time_budget_s=float(c["budget"]["time"]),
            action_budget=int(c["budget"]["actions"]),
            attempts=int(c["budget"]["attempts"] or 1),
            base=float(sc["base"]),
            t_ref=float(sc["t_ref"]),
            alarm_penalty=float(sc["alarm_penalty"]),
            attempt_penalty=float(sc["attempt_penalty"]),
            locked=tuple(c["locked"]),
            start=dict(c["start"]["controls"]),
        )
    return tasks


def resolve(spec: str, tasks: dict[str, TaskInfo] | None = None) -> list[TaskInfo]:
    """``all`` or a comma list of ids; ``particle-find`` and ``hunt-particle-find`` both work."""
    tasks = tasks or load_tasks()
    if spec.strip().lower() == "all":
        return [tasks[t] for t in TASK_IDS]
    out = []
    for part in spec.split(","):
        part = part.strip()
        if part.startswith("try-"):
            raise ValueError("Practice challenges (try-hunt-*) are not part of the lab.")
        tid = part if part.startswith("hunt-") else f"hunt-{part}"
        if tid not in tasks:
            raise ValueError(f"Unknown task {part!r}. Known: {', '.join(TASK_IDS)}")
        out.append(tasks[tid])
    return out


def quality(error: float, tolerance: float) -> float:
    """Answer quality q: 1 at the target, 0.5 at the tolerance, 0 beyond it."""
    if error > tolerance:
        return 0.0
    return 1.0 - 0.5 * (error / tolerance)


def official_score(task: TaskInfo, q: float, t_s: float, alarms: int = 0, attempt: int = 1) -> float:
    """Default challenge formula; the scored hunt-* challenges have no dose term."""
    if q <= 0.0:
        return 0.0
    raw = (
        task.base * q * math.exp(-t_s / task.t_ref)
        - task.alarm_penalty * alarms
        - task.attempt_penalty * (attempt - 1)
    )
    return max(0.0, min(10.0 * task.base, raw))
