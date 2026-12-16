"""Which detector, which scores and which magnification for which task (owner: Jie). It only chooses; the detectors are unchanged.

    plan = plan_for(challenge["brief"], [DefectDetector(), VoidAndDefectDetector()])
    agent = DecisionAgent(calibrator, plan.detector, confirm_snr=plan.confirm_snr, typical_snr=plan.typical_snr, trusted=plan.trusted,
                          same_pattern=plan.same_pattern, centre_tol_m=plan.centre_tol_m, align_at=...)
    found = agent.find(session, tiles, plan.search_mag, plan.zoom_range, brief=brief)

The scores were read off simple drawings (scripts/decision_scene.py), not off real pictures. A pair that is not in the table, or whose
scores with and without a defect are alike, is used for searching but never verifies an answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

# The calibrators sweep in fixed steps, so each one works at its own magnification. Checked on simulated mild astigmatism, 10 runs:
# DirectionalSplitCalibrator 1 to 2 right at 2000x and 4500x, 10 at 9000x. ColumnCalibrator 10 right at 2000x, 0 at 9000x.
ALIGN_MAG = {"DirectionalSplitCalibrator": 9000.0, "ColumnCalibrator": 2000.0}


@dataclass(frozen=True)
class Task:
    words: tuple[str, ...]                                       # the first task with a word in the brief is taken
    search_mag: float
    zoom_range: tuple[float, float]
    confirm: dict[str, float]                                    # detector class: score between "with" and "without" a defect. Best first
    same_pattern: bool = False
    tolerance_m: float = 0.6e-6                                  # allowed error of the answer, from the brief


TASKS = {
    # VoidAndDefectDetector needs the edges of the pad in the picture, so there is no zooming in. A crack is still about 100 px long.
    "pad-crack": Task(("contact pad",), 1400, (1400, 1400), {"VoidAndDefectDetector": 10.0}, tolerance_m=1.5e-6),
    "gap-particle": Task(("between the fingers",), 5000, (5000, 8000), {"VoidAndDefectDetector": 2.3}, True, 0.45e-6),
    "track-short": Task(("connects two", "third metal layer"), 8000, (8000, 8000), {"VoidAndDefectDetector": 3.0}, True),
    "track-crack": Task(("break in a wire", "fourth metal layer", "crack in one of the m4"), 4500, (5000, 8000),
                        {"VoidAndDefectDetector": 3.0, "DefectDetector": 3.0}, True),
    "patch-etched": Task(("pillars are missing",), 800, (800, 2500), {"VoidAndDefectDetector": 8.0, "DefectDetector": 1.6},
                         tolerance_m=3e-6),
    "particle-find": Task(("loose particle",), 1000, (1500, 4000), {"VoidAndDefectDetector": 8.0, "DefectDetector": 2.2},
                          tolerance_m=2e-6),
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


def plan_for(brief: str, detectors: Iterable[Any]) -> Plan:
    """The best of the given detectors for this brief."""
    have = {type(d).__name__: d for d in detectors}
    if not have:
        raise ValueError("no detector given")
    text = " ".join(brief.lower().split())
    for name, t in TASKS.items():
        if any(w in text for w in t.words):
            for cls, confirm in t.confirm.items():
                if cls in have:
                    return Plan(name, have[cls], confirm, confirm / 1.2, True, t.search_mag, t.zoom_range, t.same_pattern,
                                max(0.3e-6, t.tolerance_m / 3))
            return Plan(name, next(iter(have.values())), 8.0, 15.0, False, t.search_mag, t.zoom_range, t.same_pattern, 0.3e-6)
    return Plan(None, next(iter(have.values())), 8.0, 15.0, False, 1000, (2000, 5000), False, 0.3e-6)


def zoom_for(size_m: float, zoom_range: tuple[float, float], fill: float = 0.2) -> float:
    """Magnification at which a defect of this size is about `fill` of the frame width, within the range."""
    low, high = zoom_range
    return low if not size_m > 0 else max(low, min(high, fill * 0.127 / size_m))
