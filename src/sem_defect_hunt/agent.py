"""Stage 4 end-to-end DefectHuntAgent orchestrating search, high-mag alignment, zoom & submit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from .alignment import AlignmentResult, ColumnCalibrator
from .detector import AnomalyCandidate, DefectDetector, select_detector_for_brief
from .explorer import CoarseExplorer
from .kinematics import clamp_stage, safe_wd_guard
from .metrics import analyze_image_quality


class FullSession(Protocol):
    """Protocol matching `semtwin.Client.start()` / `Client.session()`."""

    def set(self, **controls: Any) -> Any: ...
    def wait(self, seconds: float) -> Any: ...
    def acquire(self) -> tuple[np.ndarray, dict[str, Any]]: ...
    def submit(self, **kwargs: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class HuntConfig:
    """Runtime hyperparameters for the 4-stage Defect Hunt pipeline."""

    coarse_mag: float = 450.0
    mid_mag: float = 2000.0
    coarse_res: str = "512x384"
    coarse_dwell_s: float = 0.5e-6
    verify_mag: float = 4200.0
    verify_res: str = "512x384"
    verify_dwell_s: float = 2e-6
    top_k_candidates: int = 3
    min_coarse_score: float = 3.0
    min_target_span_px: float = 15.0
    max_search_tiles: int = 81
    high_mag_focus: bool = True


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


def _choose_search_profile(brief: str, cfg: HuntConfig) -> tuple[float, str]:
    """Select Nyquist-safe magnification and resolution for expected feature size."""
    text = brief.lower()
    if any(k in text for k in ("nanocube", "100 nm", "100nm")):
        return max(cfg.coarse_mag, 1200.0), "1024x768"
    if any(k in text for k in ("resist", "grating", "0.5 um")):
        return max(cfg.coarse_mag, 650.0), "1024x768"
    return cfg.coarse_mag, cfg.coarse_res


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
        """Execute Search -> High-Mag Align -> Sub-Pixel Centering -> Safe Submit."""
        det_mode = select_detector_for_brief(brief)
        coarse_mag, coarse_res = _choose_search_profile(brief, self.config)
        session.set(
            detector=det_mode,
            mag=coarse_mag,
            res=coarse_res,
            dwell=self.config.coarse_dwell_s,
        )
        frame0, ro0 = session.acquire()
        rep0 = analyze_image_quality(frame0, crop_hud=True)

        # Stage 1 (Pre-Align): Calibrate C/B always; sweep coarse focus only when field has texture
        if rep0.std > 12.0 and rep0.tenengrad > 50.0:
            alignment = self.calibrator.align_column(session, init_readouts=ro0)
        else:
            c, b, _ = self.calibrator.calibrate_contrast_brightness(
                session,
                contrast=float(ro0.get("contrast", 50.0)),
                brightness=float(ro0.get("brightness", 0.0)),
            )
            alignment = AlignmentResult(
                focus_m=safe_wd_guard(float(ro0.get("focus", 0.010))),
                stig_x=float(ro0.get("stigX", 0.0)),
                stig_y=float(ro0.get("stigY", 0.0)),
                contrast=c,
                brightness=b,
                sharpness_score=rep0.tenengrad,
                frames_used=1,
            )

        # Stage 2 & 3: Scan full coarse grid and retain Global Top-K candidates
        session.set(
            mag=coarse_mag,
            res=coarse_res,
            dwell=self.config.coarse_dwell_s,
            focus=safe_wd_guard(alignment.focus_m),
        )
        waypoints = self.explorer.generate_spiral_waypoints(mag=coarse_mag, max_radius_m=520e-6)
        ranked: list[tuple[float, float, float, AnomalyCandidate]] = []
        fallback_ranked: list[tuple[float, float, float, AnomalyCandidate]] = []
        tiles_scanned = 0

        for wp in waypoints[: self.config.max_search_tiles]:
            session.set(stageX=wp.x_m, stageY=wp.y_m)
            frame, ro = session.acquire()
            tiles_scanned += 1
            srot = float(ro.get("srot", 0.0))
            cand, _ = self.detector.detect(frame, mag=coarse_mag, srot_rad=srot)
            px, py = clamp_stage(wp.x_m + cand.delta_stage_x_m, wp.y_m + cand.delta_stage_y_m)
            rank_val = cand.snr * min(cand.score, 80.0)
            fallback_ranked.append((rank_val, px, py, cand))
            if cand.score >= self.config.min_coarse_score:
                ranked.append((rank_val, px, py, cand))

        if not ranked:
            ranked = fallback_ranked
        if not ranked:
            return HuntResult(
                submitted=False,
                stage_x_m=0.0,
                stage_y_m=0.0,
                alignment=alignment,
                candidate=None,
                submission_response=None,
                tiles_scanned=tiles_scanned,
            )

        ranked.sort(key=lambda item: item[0], reverse=True)
        top_candidates: list[tuple[float, float, AnomalyCandidate]] = []
        for _, px, py, cand in ranked:
            if all(np.hypot(px - ux, py - uy) > 15e-6 for ux, uy, _ in top_candidates):
                top_candidates.append((px, py, cand))
            if len(top_candidates) >= self.config.top_k_candidates:
                break

        best_final: tuple[float, float, AnomalyCandidate, AlignmentResult] | None = None
        base_focus = safe_wd_guard(alignment.focus_m)
        base_sx, base_sy = alignment.stig_x, alignment.stig_y
        for cand_x, cand_y, _ in top_candidates:
            # Reset column state before trying each candidate so a blank false positive
            # cannot drift focus into subsequent candidates.
            session.set(
                stageX=cand_x,
                stageY=cand_y,
                mag=self.config.mid_mag,
                res=self.config.verify_res,
                dwell=self.config.coarse_dwell_s,
                focus=base_focus,
                stigX=base_sx,
                stigY=base_sy,
            )
            mid_frame, mid_ro = session.acquire()
            mid_cand, _ = self.detector.detect(
                mid_frame, mag=self.config.mid_mag, srot_rad=float(mid_ro.get("srot", 0.0))
            )
            cur_x, cur_y = clamp_stage(cand_x + mid_cand.delta_stage_x_m, cand_y + mid_cand.delta_stage_y_m)

            session.set(
                stageX=cur_x,
                stageY=cur_y,
                mag=self.config.verify_mag,
                res=self.config.verify_res,
                dwell=self.config.verify_dwell_s,
            )
            hi_frame, hi_ro = session.acquire()
            hi_rep = analyze_image_quality(hi_frame, crop_hud=True)
            # Use peak-to-peak dynamic spread (p99-p1) rather than whole-frame std
            # because a sub-1% area particle still shows strong peak contrast.
            if (hi_rep.p99 - hi_rep.p1) < 8.0 and hi_rep.std < 4.0:
                continue

            # Mandatory high-mag alignment directly on the centered candidate
            if self.config.high_mag_focus:
                alignment = self.calibrator.align_column(session, init_readouts=hi_ro)
                session.set(
                    mag=self.config.verify_mag,
                    res=self.config.verify_res,
                    dwell=self.config.verify_dwell_s,
                    focus=safe_wd_guard(alignment.focus_m),
                    stigX=alignment.stig_x,
                    stigY=alignment.stig_y,
                )

            hi_frame, hi_ro = session.acquire()
            refined, _ = self.detector.detect(
                hi_frame, mag=self.config.verify_mag, srot_rad=float(hi_ro.get("srot", 0.0))
            )
            final_x, final_y = clamp_stage(cur_x + refined.delta_stage_x_m, cur_y + refined.delta_stage_y_m)
            session.set(stageX=final_x, stageY=final_y)

            best_final = (final_x, final_y, refined, alignment)
            if refined.snr >= 2.8 and refined.score >= 5.0:
                break

        if best_final is None:
            return HuntResult(
                submitted=False,
                stage_x_m=0.0,
                stage_y_m=0.0,
                alignment=alignment,
                candidate=None,
                submission_response=None,
                tiles_scanned=tiles_scanned,
            )
        final_x, final_y, refined, alignment = best_final
        if refined.approx_span_px < self.config.min_target_span_px and refined.snr < 2.2:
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
