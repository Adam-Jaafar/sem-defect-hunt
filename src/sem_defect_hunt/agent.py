"""Stage 4 end-to-end DefectHuntAgent orchestrating alignment, search, zoom & submit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .alignment import AlignmentResult, ColumnCalibrator
from .detector import AnomalyCandidate, DefectDetector, select_detector_for_brief
from .explorer import CoarseExplorer
from .kinematics import clamp_stage, safe_wd_guard


def _image_rotation(session: Any, readouts: dict[str, Any]) -> float:
    """Rotation [rad] between stage axes and image axes: scan rotation srot + stage rotation rot.

    Both rotate the image (sandbox, mems, 2026-12-15). srot is a control, not a read-out: the
    live readouts() has no srot key, so it is read from the controls (session.get()). rot is in
    readouts()["stage"]["rot"].
    """
    if "srot" in readouts:
        srot = float(readouts["srot"])
    else:
        getter = getattr(session, "get", None)
        srot = float(getter().get("srot", 0.0)) if callable(getter) else 0.0
    rot = float((readouts.get("stage") or {}).get("rot", 0.0))
    return srot + rot


class FullSession(Protocol):
    """Protocol matching `semtwin.Client.start()` / `Client.session()`."""

    def set(self, **controls: Any) -> Any: ...
    def wait(self, seconds: float) -> Any: ...
    def acquire(self) -> tuple[np.ndarray, dict[str, Any]]: ...
    def submit(self, **kwargs: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class HuntConfig:
    """Runtime hyperparameters for the 4-stage Defect Hunt pipeline."""

    coarse_mag: float = 250.0
    coarse_res: str = "256x192"
    coarse_dwell_s: float = 1e-6
    verify_mag: float = 8000.0
    verify_res: str = "1024x768"
    verify_dwell_s: float = 2e-6
    min_snr_to_zoom: float = 3.2
    min_target_span_px: float = 18.0
    max_search_tiles: int = 36


@dataclass(frozen=True)
class HuntResult:
    """Outcome summary returned by `DefectHuntAgent.run_locate_task`."""

    submitted: bool
    stage_x_m: float
    stage_y_m: float
    alignment: AlignmentResult
    candidate: AnomalyCandidate | None
    submission_response: dict[str, Any] | None
    tiles_scanned: int


class DefectHuntAgent:
    """Unified 4-stage agent replacing locked Auto actions on the Virtual SEM."""

    def __init__(
        self,
        config: HuntConfig | None = None,
        calibrator: ColumnCalibrator | None = None,
        explorer: CoarseExplorer | None = None,
        detector: DefectDetector | None = None,
    ) -> None:
        self.config = config or HuntConfig()
        self.calibrator = calibrator or ColumnCalibrator()
        self.explorer = explorer or CoarseExplorer()
        self.detector = detector or DefectDetector()

    def run_locate_task(self, session: FullSession, brief: str = "") -> HuntResult:
        """Execute Stage 1 (Align) -> Stage 2 (Sweep) -> Stage 3 (Detect) -> Stage 4 (Zoom/Submit)."""
        det_mode = select_detector_for_brief(brief)
        session.set(detector=det_mode, mag=self.config.coarse_mag)
        frame0, ro0 = session.acquire()
        rotation = _image_rotation(session, ro0)  # the agent never changes srot or rot

        # Stage 1: Replace locked autoFocus / autoStig / autoCB
        alignment = self.calibrator.align_column(session, init_readouts=ro0)

        # Stage 2 & 3: Coarse low-dwell sweep + anomaly scoring
        session.set(
            mag=self.config.coarse_mag,
            res=self.config.coarse_res,
            dwell=self.config.coarse_dwell_s,
            focus=safe_wd_guard(alignment.focus_m),
        )
        waypoints = self.explorer.generate_spiral_waypoints(mag=self.config.coarse_mag)

        best_cand: AnomalyCandidate | None = None
        best_pos = (0.0, 0.0)
        tiles_scanned = 0

        for wp in waypoints[: self.config.max_search_tiles]:
            session.set(stageX=wp.x_m, stageY=wp.y_m)
            frame, ro = session.acquire()
            tiles_scanned += 1
            cand, _ = self.detector.detect(frame, mag=self.config.coarse_mag, srot_rad=rotation)
            if best_cand is None or cand.snr > best_cand.snr:
                best_cand = cand
                best_pos = clamp_stage(wp.x_m + cand.delta_stage_x_m, wp.y_m + cand.delta_stage_y_m)
            if cand.snr >= self.config.min_snr_to_zoom:
                break

        if best_cand is None:
            return HuntResult(
                submitted=False,
                stage_x_m=0.0,
                stage_y_m=0.0,
                alignment=alignment,
                candidate=None,
                submission_response=None,
                tiles_scanned=tiles_scanned,
            )

        # Stage 4: Center, zoom >= 15 px, fine-focus, re-center, and submit once
        cur_x, cur_y = best_pos
        session.set(
            stageX=cur_x,
            stageY=cur_y,
            mag=self.config.verify_mag,
            res=self.config.verify_res,
            dwell=self.config.verify_dwell_s,
        )
        hi_frame, hi_ro = session.acquire()
        refined, _ = self.detector.detect(hi_frame, mag=self.config.verify_mag, srot_rad=rotation)
        final_x, final_y = clamp_stage(cur_x + refined.delta_stage_x_m, cur_y + refined.delta_stage_y_m)
        session.set(stageX=final_x, stageY=final_y)

        if refined.approx_span_px < self.config.min_target_span_px and refined.snr < 2.5:
            return HuntResult(
                submitted=False,
                stage_x_m=final_x,
                stage_y_m=final_y,
                alignment=alignment,
                candidate=refined,
                submission_response=None,
                tiles_scanned=tiles_scanned,
            )

        resp = session.submit(x=final_x, y=final_y)
        return HuntResult(
            submitted=True,
            stage_x_m=final_x,
            stage_y_m=final_y,
            alignment=alignment,
            candidate=refined,
            submission_response=resp,
            tiles_scanned=tiles_scanned,
        )
