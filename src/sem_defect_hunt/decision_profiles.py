"""Which detector, which scores and which magnification for which task (owner: Jie). It only chooses; the detectors are unchanged.

    plan = plan_for(challenge["brief"], [DefectDetector(), VoidAndDefectDetector()])
    agent = DecisionAgent(calibrator, plan.detector, confirm_snr=plan.confirm_snr, typical_snr=plan.typical_snr, trusted=plan.trusted,
                          same_pattern=plan.same_pattern, centre_tol_m=plan.centre_tol_m, max_drift_m=plan.max_drift_m, align_at=...)
    found = agent.find(session, tiles, plan.search_mag, plan.zoom_range, brief=brief)

The scores were read off simple drawings (scripts/decision_scene.py), not off real pictures. A pair that is not in the table, or whose
scores with and without a defect are alike, is used for searching but never verifies an answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

# The calibrators sweep in fixed steps, so each one works at its own magnification. Checked on simulated mild astigmatism, 10 runs:
# DirectionalSplitCalibrator 1 to 2 right at 2000x and 4500x, 10 at 9000x. ColumnCalibrator 10 right at 2000x, 0 at 9000x.
ALIGN_MAG = {"DirectionalSplitCalibrator": 9000.0, "ColumnCalibrator": 2000.0,
             "PreparedCalibrator": 5000.0, "CoarseToFineCalibrator": 5000.0}      # below 5000x they leave the stigmators alone

# RefFreeDetector (branch nj/integration-v1), confirm and typical score as its author recommends. Checked here on 32 drawings with a defect
# per magnification, sharp and with 0.18 um blur: at least 9.3 for the particle and 69 for the others. 1152 drawings without one: below 8.
# It is made for one task at a time. patch-etched is left out: it did not find the square in our drawing, so nothing could be checked.
REF_FREE = (8.0, 12.0)


@dataclass(frozen=True)
class Task:
    words: tuple[str, ...]                                       # the first task with a word in the brief is taken
    search_mag: float
    zoom_range: tuple[float, float]
    confirm: dict[str, Any]                                      # detector class: score between "with" and "without" a defect, or
                                                                 # (that score, typical score). Best first
    same_pattern: bool = False
    tolerance_m: float = 0.6e-6                                  # allowed error of the answer, from the brief


TASKS = {
    # VoidAndDefectDetector needs the edges of the pad in the picture, so there is no zooming in. A crack is still about 100 px long.
    "pad-crack": Task(("contact pad",), 1400, (1400, 1400), {"RefFreeDetector": REF_FREE, "VoidAndDefectDetector": 10.0}, tolerance_m=1.5e-6),
    "gap-particle": Task(("between the fingers",), 5000, (5000, 8000), {"RefFreeDetector": REF_FREE, "VoidAndDefectDetector": 2.3}, True, 0.45e-6),
    "track-short": Task(("connects two", "third metal layer"), 8000, (8000, 8000),
                        {"RefFreeDetector": REF_FREE, "VoidAndDefectDetector": 3.0}, True),
    "track-crack": Task(("break in a wire", "fourth metal layer", "crack in one of the m4"), 4500, (5000, 8000),
                        {"RefFreeDetector": REF_FREE, "VoidAndDefectDetector": 3.0, "DefectDetector": 3.0}, True),
    "patch-etched": Task(("pillars are missing",), 800, (800, 2500), {"VoidAndDefectDetector": 8.0, "DefectDetector": 1.6},
                         tolerance_m=3e-6),
    "particle-find": Task(("loose particle",), 1000, (1500, 4000),
                          {"RefFreeDetector": REF_FREE, "VoidAndDefectDetector": 8.0, "DefectDetector": 2.2}, tolerance_m=2e-6),
}


@dataclass(frozen=True)
class Plan:
    task: str | None
    detector: Any
    confirm_snr: float
    typical_snr: float
    trusted: bool                                                # False: search with it, but never call an answer verified
    search_mag: float
    zoom_range: tuple[float, float]
    same_pattern: bool
    centre_tol_m: float                                          # how still the position has to be in the last picture
    max_drift_m: float = 0.45e-6                                 # largest charge drift for an answer: half the allowed error
    answer: str = "locate"                                       # "measure": a position is only the start, a measurement has to follow


def plan_for(brief: str, detectors: Iterable[Any], answer: str | None = None) -> Plan:
    """The best of the given detectors for this brief. answer: challenge["answer_format"]["type"], otherwise read from the brief.

    For a measurement the plan helps to find the object, but it is never trusted: a verified position is not a verified size."""
    given = list(detectors)
    if not given:
        raise ValueError("no detector given")
    text = " ".join(brief.lower().split())
    answer = answer or ("measure" if text.startswith("measure") else "locate")
    for name, t in TASKS.items():
        if any(w in text for w in t.words):
            # A detector that was made for another task (RefFreeDetector has a task_id) must not decide here.
            have = {type(d).__name__: d for d in given if str(getattr(d, "task_id", name)).endswith(name)}
            for cls, scores in t.confirm.items():
                if cls in have:
                    confirm, typical = scores if isinstance(scores, tuple) else (scores, scores / 1.2)
                    return Plan(name, have[cls], confirm, typical, answer == "locate", t.search_mag, t.zoom_range, t.same_pattern,
                                max(0.3e-6, t.tolerance_m / 3), t.tolerance_m / 2, answer)
            return Plan(name, next(iter(have.values()), given[0]), 8.0, 15.0, False, t.search_mag, t.zoom_range, t.same_pattern, 0.3e-6,
                        t.tolerance_m / 2, answer)
    return Plan(None, given[0], 8.0, 15.0, False, 1000, (2000, 5000), False, 0.3e-6, answer=answer)


def zoom_for(size_m: float, zoom_range: tuple[float, float], fill: float = 0.2) -> float:
    """Magnification at which a defect of this size is about `fill` of the frame width, within the range."""
    low, high = zoom_range
    return low if not size_m > 0 else max(low, min(high, fill * 0.127 / size_m))
