"""Reference policies that bound the scale of the results.

``oracle`` reads the hidden truth and goes straight to the answer with the
fewest calls: one write, one frame, one submission. Its score is the ceiling
the time model allows and checks the scoring pipeline end to end.
``null`` takes one frame and never answers: it checks failure accounting.
"""

from __future__ import annotations

import numpy as np

from ..session import LabSession
from ..tasks import TaskInfo


def oracle(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng, params
    truth = session.env.truth()
    target_px = 30.0  # comfortably above the 15 px acceptance limit
    size = truth.get("diameter", 1e-6)
    mag = max(session.env.controls["mag"], target_px * 0.127 / (1024.0 * size))
    session.phase = "oracle"
    session.set(stageX=truth["x"], stageY=truth["y"], mag=mag, focus=truth["focus"],
                stigX=truth["stigX"], stigY=truth["stigY"], res="1024x768")
    session.acquire()
    if task.answer == "locate":
        session.submit(x=truth["x"], y=truth["y"])
    else:
        session.submit(value=truth["diameter"])


def null(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del task, rng, params
    session.phase = "null"
    session.acquire()
