"""particle-size: locate with Adam's agent, then measure the diameter.

1. Run the locate pipeline (``adam_fsm`` with level_scan on by default). Its
   final ``submit(x, y)`` is intercepted: we keep the position, nothing is
   sent.
2. Centre on that position, keep the stage level, switch to the
   backscattered-electron detector and a magnification at which the expected
   particle (about 2 um) spans about ``target_span_px`` pixels; one write.
3. Re-focus with a short bracket if requested, acquire a full 1024x768 frame,
   and measure with ``sem_defect_hunt.metrology.particle_diameter``.
4. If the region touches the border, zoom out once and retry; if it is too
   small, zoom in once. Submit only an accepted measurement.
"""

from __future__ import annotations

import numpy as np

from ..session import LabSession
from ..tasks import TaskInfo
from . import PolicyUnsupported
from . import adam_fsm

DEFAULTS = {"target_span_px": 160.0, "expected_diameter_um": 2.0, "refocus": True, "retries": 2,
            "max_disagreement": 0.03}


class _Intercept:
    """Pass-through session that records, instead of sending, the agent's submission."""

    def __init__(self, session: LabSession) -> None:
        self._s = session
        self.answer: dict | None = None

    def __getattr__(self, name):
        return getattr(self._s, name)

    @property
    def phase(self):
        return self._s.phase

    @phase.setter
    def phase(self, value):
        self._s.phase = value

    def submit(self, **answer):
        self.answer = answer
        return {"correct": None, "reason": "intercepted", "score": 0.0, "status": "open"}


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    from sem_defect_hunt.metrology import particle_diameter  # src is on the path via adam_fsm

    if task.id != "hunt-particle-size":
        raise PolicyUnsupported("particle_size measures the particle diameter only")
    params = dict(params or {})
    own = {k: params.pop(k) for k in list(params) if k in DEFAULTS}
    p = {**DEFAULTS, **own}
    locate = {"level_scan": True, **params}
    proxy = _Intercept(session)
    adam_fsm.run(proxy, task.__class__(**{**task.__dict__, "answer": "locate"}), rng, params=locate)
    if not proxy.answer:
        return  # nothing found: do not answer
    x, y = proxy.answer["x"], proxy.answer["y"]
    mag = p["target_span_px"] * 0.127 / (1024.0 * p["expected_diameter_um"] * 1e-6)
    session.phase = "measure"
    session.set(stageX=x, stageY=y, mag=mag, res="1024x768", dwell=2e-6, detector="bse", tilt=0.0)
    for _ in range(int(p["retries"]) + 1):
        if p["refocus"]:
            from sem_defect_hunt.alignment import ColumnCalibrator

            f0 = float(session.get().get("focus", 0.010))
            ColumnCalibrator()._bracket_and_golden(session, "focus", f0 - 60e-6, f0 + 60e-6, n_bracket=3,
                                                   golden_iters=2, denoise_sigma=0.55, axis="both")
        frame, _ = session.acquire()
        pixel = 0.127 / mag / 1024.0
        res = particle_diameter(frame, pixel, bright=True, max_disagreement=float(p["max_disagreement"]))
        if res.ok:
            session.submit(value=res.diameter_m)
            return
        if res.reason == "touches_border":
            mag *= 0.6
        elif res.reason == "too_small":
            mag *= 1.8
        else:
            continue
        session.set(mag=mag)
