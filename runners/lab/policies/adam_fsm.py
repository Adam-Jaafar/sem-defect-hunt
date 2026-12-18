"""Adapter for Adam's four-stage ``DefectHuntAgent`` (branch
feat/practice-exploration-and-fsm-benchmark), configured by default as in his
``scripts/benchmark_rl_vs_fsm.py``; every setting can be overridden through
``params`` (see ``DEFAULTS``), which is what the parameter search tunes.

The agent is run unchanged. Phases are attributed from outside: calls made
inside the column calibrator count as ``align``; other calls count as
``survey`` while the magnification is below 1000x and as ``zoom_verify``
above it. The agent handles locate tasks only.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np

from ..session import LabSession
from ..tasks import TaskInfo
from . import PolicyUnsupported

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

SURVEY_MAG_LIMIT = 1000.0


class _PhaseTagger:
    """Session proxy that labels each call's phase from the magnification."""

    def __init__(self, session: LabSession) -> None:
        self._s = session
        self._mag = float(session.env.controls["mag"])
        self.in_align = False

    def __getattr__(self, name):
        return getattr(self._s, name)

    def _tag(self) -> None:
        if self.in_align:
            self._s.phase = "align"
        else:
            self._s.phase = "survey" if self._mag < SURVEY_MAG_LIMIT else "zoom_verify"

    def set(self, **controls):
        if "mag" in controls:
            self._mag = float(controls["mag"])
        self._tag()
        return self._s.set(**controls)

    def acquire(self):
        self._tag()
        return self._s.acquire()

    def wait(self, seconds):
        self._tag()
        return self._s.wait(seconds)


DEFAULTS: dict = {
    # which column alignment to use: Adam's sweeps ("column") or Mengkun's bounded controller
    "calibrator": "column",
    # Adam's benchmark configuration
    "coarse_mag": 450.0, "mid_mag": 2000.0, "coarse_res": "512x384", "coarse_dwell_s": 0.5e-6,
    "verify_mag": 4200.0, "verify_res": "512x384", "verify_dwell_s": 2e-6, "top_k_candidates": 3,
    "min_coarse_score": 3.0, "max_search_tiles": 81, "high_mag_focus": True, "level_scan": False,
    # ColumnCalibrator
    "golden_iters": 7, "focus_span_mm": 0.45,
    # ImageControlCalibrator
    "align_max_frames": 13, "focus_step_um": 150.0, "stig_step": 0.15, "correct_stig": True,
    "fallback_focus": True,
}


def _build_agent(tagger: _PhaseTagger, p: dict):
    from sem_defect_hunt import (
        CoarseExplorer,
        ColumnCalibrator,
        DefectDetector,
        DefectHuntAgent,
        HuntConfig,
    )

    if p["calibrator"] == "image_control":
        from sem_defect_hunt.image_control_calibrator import ImageControlCalibrator

        cal = ImageControlCalibrator(fast_res="256x192", fast_dwell_s=1e-6, max_frames=int(p["align_max_frames"]),
                                     focus_step_m=float(p["focus_step_um"]) * 1e-6, stig_step=float(p["stig_step"]),
                                     correct_stig=bool(p["correct_stig"]), fallback_focus=bool(p["fallback_focus"]))
    elif p["calibrator"] == "column":
        cal = ColumnCalibrator(fast_res="256x192", fast_dwell_s=1e-6, focus_span_m=float(p["focus_span_mm"]) * 1e-3,
                               golden_iters=int(p["golden_iters"]))
    else:
        raise ValueError(f"unknown calibrator {p['calibrator']!r}")
    for meth in ("align_column", "calibrate_contrast_brightness"):
        original = getattr(cal, meth)

        @functools.wraps(original)
        def wrapped(*args, _orig=original, **kwargs):
            prev, tagger.in_align = tagger.in_align, True
            try:
                return _orig(*args, **kwargs)
            finally:
                tagger.in_align = prev

        setattr(cal, meth, wrapped)

    cfg_keys = ("coarse_mag", "mid_mag", "coarse_res", "coarse_dwell_s", "verify_mag", "verify_res",
                "verify_dwell_s", "top_k_candidates", "min_coarse_score", "max_search_tiles", "high_mag_focus",
                "level_scan")
    cfg = {k: p[k] for k in cfg_keys}
    cfg["top_k_candidates"] = int(cfg["top_k_candidates"])
    cfg["max_search_tiles"] = int(cfg["max_search_tiles"])
    return DefectHuntAgent(
        config=HuntConfig(**cfg),
        calibrator=cal,
        explorer=CoarseExplorer(overlap=0.25),
        detector=DefectDetector(min_pitch_px=4, edge_margin_px=48, smooth_sigma=12.0),
    )


def run(session: LabSession, task: TaskInfo, rng: np.random.Generator, params: dict | None = None) -> None:
    del rng
    if task.answer != "locate":
        raise PolicyUnsupported("adam_fsm has no measurement procedure")
    unknown = set(params or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown adam_fsm parameters: {sorted(unknown)}")
    p = {**DEFAULTS, **(params or {})}
    tagger = _PhaseTagger(session)
    agent = _build_agent(tagger, p)
    agent.run_locate_task(tagger, brief=task.brief)
