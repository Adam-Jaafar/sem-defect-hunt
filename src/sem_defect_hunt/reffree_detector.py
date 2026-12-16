"""Our reference-free target detectors (lab/recog) behind the DefectDetector interface (owner: Yilong).

DefectHuntAgent (agent.py) and Jie's DecisionAgent take any object with
``detect(frame, mag=, srot_rad=[, brief=]) -> (candidate, map)``. This class gives them the detectors that we
checked on live sandbox frames, without a change to a shared file:

    from sem_defect_hunt.agent import DefectHuntAgent
    from sem_defect_hunt.reffree_detector import RefFreeDetector

    agent = DefectHuntAgent(detector=RefFreeDetector("hunt-track-crack"))

Tasks: hunt-track-crack, hunt-track-short (wires), hunt-gap-particle (comb gaps), hunt-pad-crack (gold pads),
hunt-patch-etched (metalens patch), hunt-particle-find (loose particle). The snr is in noise standard deviations
of the detector; on three defect-free sandbox seeds per specimen none of them reached 8 (pads 7). Candidates that
are only a last guess (a scratch across several wires, a grain too big for a gap, a pad mark that is not a line)
get half the snr, so a search does not stop on them.

lab/ must be importable (run from the repository root, or put the root on sys.path).
"""

from __future__ import annotations

import numpy as np

from .detector import AnomalyCandidate, DefectDetector
from .kinematics import pixel_size_m, pixel_to_stage_delta

TASKS = ("hunt-track-crack", "hunt-track-short", "hunt-gap-particle", "hunt-pad-crack", "hunt-patch-etched",
         "hunt-particle-find")


def _unit(frame: np.ndarray) -> np.ndarray:
    a = np.asarray(frame)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    a = a.astype(np.float32)
    return a / 65535.0 if a.max() > 1.5 else a


class RefFreeDetector:
    """``detect`` returns the strongest candidate of lab.recog.api.find_target for one task."""

    def __init__(self, task_id: str, k_sigma: float = 5.0, weak_factor: float = 0.5) -> None:
        if task_id not in TASKS:
            raise ValueError(f"RefFreeDetector has no detector for {task_id}; tasks: {TASKS}")
        self.task_id, self.k_sigma, self.weak_factor = task_id, float(k_sigma), float(weak_factor)

    def _weak(self, c) -> bool:
        i = c.info
        return bool(i.get("scratch") or i.get("too_big") or (self.task_id == "hunt-pad-crack" and not i.get("is_line", True)))

    def candidates(self, frame: np.ndarray, mag: float, srot_rad: float = 0.0) -> list[AnomalyCandidate]:
        from lab.recog.api import find_target  # noqa: PLC0415  (lab/ lives at the repository root)

        img = _unit(frame)
        h, w = img.shape
        px = pixel_size_m(mag, image_width=w)
        kw = {} if self.task_id == "hunt-particle-find" else {"k_sigma": self.k_sigma}
        out = []
        for c in find_target(img, px, self.task_id, **kw):
            snr = float(c.info.get("snr", 10.0 * c.score))
            if self._weak(c):
                snr *= self.weak_factor
            dx, dy = pixel_to_stage_delta(float(c.u), float(c.v), mag, srot_rad, image_width=w, image_height=h)
            out.append(AnomalyCandidate(u=float(c.u), v=float(c.v), score=float(c.score), snr=snr,
                                        method=f"reffree:{c.kind}", pitch_px=None, delta_stage_x_m=dx,
                                        delta_stage_y_m=dy, approx_span_px=float(c.size_m / px) * 1024.0 / w))
        return sorted(out, key=lambda a: -a.snr)

    def detect(self, frame: np.ndarray, mag: float, srot_rad: float = 0.0, brief: str = "", **_):
        """(strongest candidate, empty map); with nothing found a zero-snr candidate at the centre."""
        h, w = np.asarray(frame).shape[:2]
        cs = self.candidates(frame, mag, srot_rad)
        if cs:
            return cs[0], np.zeros((h, w), np.float32)
        return AnomalyCandidate(u=w / 2.0, v=h / 2.0, score=0.0, snr=0.0, method="reffree:none", pitch_px=None,
                                delta_stage_x_m=0.0, delta_stage_y_m=0.0, approx_span_px=0.0), np.zeros((h, w), np.float32)


# Scale of RefFreeDetector for Jie's DecisionAgent: a real target gives 8 and more (sandbox and his WireScene),
# defect-free sandbox frames stay below 8 (pads below 7).
DECISION_SNR = {"confirm_snr": 8.0, "typical_snr": 12.0}


def detector_for_task(task_id: str):
    """RefFreeDetector where we have a checked detector, otherwise the team's DefectDetector."""
    return RefFreeDetector(task_id) if task_id in TASKS else DefectDetector()
