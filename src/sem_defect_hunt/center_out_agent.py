"""End-to-end CenterOutAgent subclassing DefectHuntAgent for locate, measure, and align tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from .agent import DefectHuntAgent, FullSession
from .alignment import AlignmentResult, ColumnCalibrator
from .center_out_search import (
    CenterOutExplorer,
    discover_loose_particle_waypoints,
    discover_roi_waypoints,
    image_rotation,
    pixel_to_stage_delta_rotated,
)
from .center_roi_alignment import CenterROICalibrator
from .detection_void import VoidAndDefectDetector
from .detector import AnomalyCandidate, DefectDetector
from .explorer import CoarseExplorer, Waypoint
from .kinematics import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    clamp_stage,
    pixel_size_m,
    safe_wd_guard,
)
from .metrology import MetrologyResult, measure_feature
from .metrics import analyze_image_quality, to_float_grayscale
from .session_utils import (
    RetryingSession,
    SessionCapabilities,
    compatible_detector,
    ensure_uncharged,
    extract_focus_wd,
    read_controls_and_readouts,
    safe_set,
)
from .vlm_gemini import GeminiSEMVerifier


@dataclass(frozen=True)
class CenterOutConfig:
    """Runtime hyperparameters for the 4-stage center-out pipeline."""

    coarse_mag: float = 450.0
    mid_mag: float = 2000.0
    coarse_res: str = "512x384"
    coarse_dwell_s: float = 0.5e-6
    verify_mag: float = 4200.0
    verify_res: str = "512x384"
    verify_dwell_s: float = 1.5e-6
    top_k_candidates: int = 3
    min_coarse_score: float = 3.0
    min_target_span_px: float = 15.0
    max_search_tiles: int = 49
    high_mag_focus: bool = True
    use_overview_roi: bool = True
    pre_align: bool = True
    early_stop: bool = True
    early_stop_snr: float = 6.2
    early_stop_min_score: float = 15.0
    early_stop_min_tiles: int = 2
    settle_frames: float = 1.50
    settle_margin_s: float = 0.25


@dataclass(frozen=True)
class CenterOutResult:
    """Outcome summary returned by `CenterOutAgent`."""

    submitted: bool
    answer_mode: str
    stage_x_m: float
    stage_y_m: float
    measured_value: float | None
    alignment: AlignmentResult
    candidate: AnomalyCandidate | None
    submission_response: dict[str, Any] | None
    tiles_scanned: int
    used_gemini: bool = False


def choose_search_profile(brief: str, cfg: CenterOutConfig) -> tuple[float, str, float]:
    """Select (coarse_mag, coarse_res, verify_mag) tuned to brief feature size."""
    text = brief.lower()
    if any(k in text for k in ("nanocube", "100 nm", "100nm", "smaller than 1")):
        return max(cfg.coarse_mag, 1200.0), "512x384", max(cfg.verify_mag, 12000.0)
    if any(k in text for k in ("unetched", "flat film", "pillars are missing")):
        return 250.0, "1024x768", 900.0
    if any(k in text for k in ("large loose particle",)):
        return max(cfg.coarse_mag, 450.0), cfg.coarse_res, min(cfg.verify_mag, 2400.0)
    if any(k in text for k in ("resist", "grating", "0.5 um")):
        return max(cfg.coarse_mag, 480.0), "1024x768", cfg.verify_mag
    if any(k in text for k in ("crack", "m3", "m4", "wire")):
        return max(cfg.coarse_mag, 500.0), "512x384", max(cfg.verify_mag, 6000.0)
    return cfg.coarse_mag, cfg.coarse_res, cfg.verify_mag


class CenterOutAgent(DefectHuntAgent):
    """Autonomous 4-stage SEM agent with Stage 0 reset, ROI/center-out search, and Gemini VLM."""

    def __init__(
        self,
        config: CenterOutConfig | None = None,
        calibrator: ColumnCalibrator | None = None,
        explorer: CoarseExplorer | None = None,
        detector: DefectDetector | None = None,
        vlm_verifier: GeminiSEMVerifier | None = None,
    ) -> None:
        cfg = config or CenterOutConfig()
        cal = calibrator or CenterROICalibrator()
        exp = explorer or CenterOutExplorer(overlap=0.25)
        det = detector or VoidAndDefectDetector()
        super().__init__(config=cfg, calibrator=cal, explorer=exp, detector=det)  # type: ignore[arg-type]
        self.config = cfg
        self.vlm = vlm_verifier or GeminiSEMVerifier()

    def _prepare_session_geometry(
        self,
        session: FullSession,
        caps: SessionCapabilities,
        prefer_detector: str,
        keep_tilt: bool = False,
        require_acquire: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Flatten stage/scan rotation, zero beam shift, anchor focus=wd, & clear charging."""
        controls, ro = read_controls_and_readouts(session)
        wd = extract_focus_wd(controls, ro)
        reset_vals: dict[str, Any] = {
            "focus": wd,
            "bsX": 0.0,
            "bsY": 0.0,
            "srot": 0.0,
            "rot": 0.0,
            "fastMove": False,
        }
        if caps.allowed_controls is not None:
            reset_vals["stigX"] = 0.0
            reset_vals["stigY"] = 0.0
        if not keep_tilt:
            reset_vals["tilt"] = 0.0
        safe_set(session, caps, **reset_vals)
        if require_acquire or bool(ro.get("charging", False)) or caps.allowed_controls is None:
            _, ro = session.acquire()
            ro, _ = ensure_uncharged(session, caps, ro, preferred_detector=prefer_detector)
            controls, ro = read_controls_and_readouts(session, cached_ro=ro)
        else:
            last_ctl = getattr(session, "last_controls", None)
            if isinstance(last_ctl, dict) and last_ctl:
                controls = dict(last_ctl)
        return controls, ro

    def _run_align_task(self, session: FullSession, caps: SessionCapabilities) -> CenterOutResult:
        controls, ro = self._prepare_session_geometry(
            session, caps, prefer_detector="etd", require_acquire=True
        )
        alignment = self.calibrator.align_column(session, init_readouts=ro, caps=caps)
        resp = session.submit()
        sx = float(ro.get("stage", {}).get("x", controls.get("stageX", 0.0)))
        sy = float(ro.get("stage", {}).get("y", controls.get("stageY", 0.0)))
        return CenterOutResult(
            submitted=True,
            answer_mode="align",
            stage_x_m=sx,
            stage_y_m=sy,
            measured_value=None,
            alignment=alignment,
            candidate=None,
            submission_response=resp,
            tiles_scanned=1,
            used_gemini=False,
        )

    def _run_cone_angle_task(
        self,
        session: FullSession,
        caps: SessionCapabilities,
        brief: str,
    ) -> CenterOutResult:
        """Measure pillar sidewall taper angle [rad] using tilted side-profile imaging."""
        controls, ro = self._prepare_session_geometry(session, caps, prefer_detector="etd", keep_tilt=False)
        if caps.can_set("hv"):
            safe_set(session, caps, hv=1500.0)
        safe_set(session, caps, stageX=0.0, stageY=0.0, mag=120.0, res="512x384", dwell=1e-6)
        ov_frame, _ = session.acquire()
        rotation = image_rotation(session, ro)
        wps = discover_roi_waypoints(
            ov_frame, mag_120x=120.0, brief=brief, coarse_mag=1500.0, srot_rad=rotation
        )
        tx, ty = (wps[0].x_m, wps[0].y_m) if wps else (-225e-6, 0.0)

        tilt_rad = 0.70
        safe_set(session, caps, stageX=tx, stageY=ty, tilt=tilt_rad, mag=500.0, res="512x384", dwell=1.5e-6)
        tilt500, _ = session.acquire()
        g500 = ndimage.median_filter(to_float_grayscale(tilt500, crop_hud=True), size=3)
        sm500 = ndimage.gaussian_filter(g500, sigma=1.5)
        sq_thr = 0.5 * (float(np.percentile(sm500, 25.0)) + float(np.percentile(sm500, 85.0)))
        lbl5, n5 = ndimage.label(sm500 >= sq_thr)
        best_sq: tuple[float, float, float] | None = None
        for idx in range(1, n5 + 1):
            ys5, xs5 = np.where(lbl5 == idx)
            area5 = float(len(ys5))
            if 1000.0 <= area5 <= 80000.0 and int(xs5.min()) > int(0.35 * g500.shape[1]):
                fill5 = area5 / max(1.0, float((xs5.max() - xs5.min() + 1) * (ys5.max() - ys5.min() + 1)))
                score5 = area5 * fill5
                if best_sq is None or score5 > best_sq[0]:
                    best_sq = (score5, float(xs5.mean()), float(ys5.mean()))
        if best_sq is not None:
            dx_sq, dy_sq = pixel_to_stage_delta_rotated(
                best_sq[1] * (DEFAULT_IMAGE_WIDTH / g500.shape[1]),
                best_sq[2] * (DEFAULT_IMAGE_HEIGHT / g500.shape[0]),
                mag=500.0,
                srot_rad=rotation,
            )
            tx, ty = clamp_stage(tx + dx_sq, ty + dy_sq)

        safe_set(session, caps, stageX=tx, stageY=ty, mag=2500.0, res="512x384", dwell=1.5e-6)
        tilt2k, ro_2k = session.acquire()
        ro_2k, _ = ensure_uncharged(session, caps, ro_2k, preferred_detector="etd")
        g2k = to_float_grayscale(tilt2k, crop_hud=True)
        r_e2 = ndimage.uniform_filter1d(np.std(g2k, axis=1), size=48)
        best_v2 = float(np.argmax(r_e2))
        dx_t, dy_t = pixel_to_stage_delta_rotated(
            g2k.shape[1] / 2.0,
            best_v2,
            mag=2500.0,
            srot_rad=rotation,
            image_width=g2k.shape[1],
            image_height=g2k.shape[0],
        )
        tx, ty = clamp_stage(tx + dx_t, ty + dy_t)

        safe_set(session, caps, stageX=tx, stageY=ty, mag=15000.0, res="512x384", dwell=1.5e-6)
        _, ro_15k = session.acquire()
        ro_15k, _ = ensure_uncharged(session, caps, ro_15k, preferred_detector="etd")
        tilt_cal = CenterROICalibrator(focus_span_m=0.25e-3, focus_points=7, stig_span=0.06, stig_points=3)
        alignment = tilt_cal.align_column(session, init_readouts=ro_15k, caps=caps)
        safe_set(
            session,
            caps,
            res="1024x768",
            dwell=2.0e-6,
            focus=safe_wd_guard(alignment.focus_m),
            stigX=alignment.stig_x,
            stigY=alignment.stig_y,
        )
        frame, _ = session.acquire()

        gray = to_float_grayscale(frame, crop_hud=True)
        clean = ndimage.median_filter(gray, size=3)
        sm = ndimage.gaussian_filter(clean, sigma=1.0)
        thr = 0.5 * (float(np.percentile(sm, 20.0)) + float(np.percentile(sm, 90.0)))
        col_mask = sm > thr
        row_sums = np.sum(col_mask, axis=1).astype(np.float64)
        active_rows = np.where(row_sums > max(10.0, 0.05 * sm.shape[1]))[0]
        px_m = pixel_size_m(15000.0, image_width=sm.shape[1])
        h_pillar_m = 0.6e-6
        if len(active_rows) >= 24:
            r0, r1 = int(active_rows[0]), int(active_rows[-1])
            band_h = max(12, (r1 - r0) // 4)
            top_w = float(np.median(row_sums[r0 : r0 + band_h]))
            bot_w = float(np.median(row_sums[max(r0, r1 - band_h) : r1 + 1]))
            mid_r = (r0 + r1) // 2
            n_cols = max(1, int(np.sum(np.diff(col_mask[mid_r, :].astype(int)) == 1)))
            dw_m = abs(bot_w - top_w) * px_m / float(n_cols)
        else:
            dw_m = 0.0
        angle_rad = max(0.02, min(0.65, math.atan2(0.5 * dw_m, h_pillar_m)))

        resp = session.submit(value=angle_rad)
        return CenterOutResult(
            submitted=True,
            answer_mode="measure",
            stage_x_m=tx,
            stage_y_m=ty,
            measured_value=angle_rad,
            alignment=alignment,
            candidate=None,
            submission_response=resp,
            tiles_scanned=3,
            used_gemini=False,
        )

    def _detect(self, frame: np.ndarray, mag: float, srot_rad: float, brief: str) -> tuple[AnomalyCandidate, np.ndarray]:
        if isinstance(self.detector, VoidAndDefectDetector):
            return self.detector.detect(frame, mag=mag, srot_rad=srot_rad, brief=brief)
        return self.detector.detect(frame, mag=mag, srot_rad=srot_rad)

    def run_task(self, session: FullSession, challenge_meta: dict[str, Any] | None = None) -> CenterOutResult:
        """Unified entrypoint dispatching `locate`, `measure`, or `align` tasks."""
        if (
            not isinstance(session, RetryingSession)
            and hasattr(session, "image")
            and hasattr(session, "readouts")
            and hasattr(session, "wait")
        ):
            session = RetryingSession(
                session,
                settle_frames=self.config.settle_frames,
                settle_margin_s=self.config.settle_margin_s,
            )
        meta = challenge_meta or {}
        brief = str(meta.get("brief", ""))
        specimen = str(meta.get("specimen", ""))
        answer_hint = meta.get("answer")
        caps = SessionCapabilities.from_session(session)

        plan = self.vlm.parse_brief(brief=brief, specimen=specimen, answer_hint=answer_hint)
        if plan.answer_mode == "align":
            return self._run_align_task(session, caps)
        if plan.answer_mode == "measure" and any(k in brief.lower() for k in ("taper", "sidewall", "angle")):
            return self._run_cone_angle_task(session, caps, brief)
        return self.run_locate_or_measure(
            session,
            brief=brief,
            answer_mode=plan.answer_mode,
            caps=caps,
            plan_det=plan.prefer_detector,
            plan_used_gemini=plan.used_gemini,
        )

    def run_locate_task(self, session: FullSession, brief: str = "") -> CenterOutResult:  # type: ignore[override]
        """Execute a `locate` task using the upgraded center-out pipeline."""
        if (
            not isinstance(session, RetryingSession)
            and hasattr(session, "image")
            and hasattr(session, "readouts")
            and hasattr(session, "wait")
        ):
            session = RetryingSession(
                session,
                settle_frames=self.config.settle_frames,
                settle_margin_s=self.config.settle_margin_s,
            )
        caps = SessionCapabilities.from_session(session)
        plan = self.vlm.parse_brief(brief=brief, answer_hint="locate")
        return self.run_locate_or_measure(
            session,
            brief=brief,
            answer_mode="locate",
            caps=caps,
            plan_det=plan.prefer_detector,
            plan_used_gemini=plan.used_gemini,
        )

    def run_locate_or_measure(
        self,
        session: FullSession,
        brief: str = "",
        answer_mode: str = "locate",
        caps: SessionCapabilities | None = None,
        plan_det: str = "etd",
        plan_used_gemini: bool = False,
    ) -> CenterOutResult:
        """Execute Pre-Reset -> ROI Discovery/Spiral -> Top-K + Gemini Verify -> High-Mag Align -> Submit."""
        caps = caps or SessionCapabilities.from_session(session)
        controls, ro = self._prepare_session_geometry(
            session,
            caps,
            prefer_detector=plan_det,
            require_acquire=bool(self.config.pre_align and caps.allowed_controls is None),
        )
        coarse_mag, coarse_res, verify_mag = choose_search_profile(brief, self.config)
        if caps.can_set("srot") and caps.can_set("rot") and caps.allowed_controls is not None:
            rotation = 0.0
        else:
            rotation = image_rotation(session, {**ro, "srot": controls.get("srot", ro.get("srot", 0.0))})

        wd_init = extract_focus_wd(controls, ro)
        if self.config.pre_align and caps.allowed_controls is None:
            safe_set(session, caps, mag=coarse_mag, res=coarse_res, dwell=self.config.coarse_dwell_s)
            frame0, ro = session.acquire()
            rep0 = analyze_image_quality(frame0, crop_hud=True)
            if rep0.std > 12.0 and rep0.tenengrad > 50.0:
                alignment = self.calibrator.align_column(session, init_readouts=ro, caps=caps)
            else:
                if isinstance(self.calibrator, CenterROICalibrator):
                    c, b, _ = self.calibrator.calibrate_contrast_brightness(
                        session,
                        contrast=float(controls.get("contrast", 50.0)),
                        brightness=float(controls.get("brightness", 0.0)),
                        steps=2,
                        caps=caps,
                    )
                else:
                    c, b, _ = self.calibrator.calibrate_contrast_brightness(
                        session,
                        contrast=float(controls.get("contrast", 50.0)),
                        brightness=float(controls.get("brightness", 0.0)),
                        steps=2,
                    )
                alignment = AlignmentResult(
                    focus_m=wd_init,
                    stig_x=float(controls.get("stigX", 0.0)),
                    stig_y=float(controls.get("stigY", 0.0)),
                    contrast=c,
                    brightness=b,
                    sharpness_score=rep0.tenengrad,
                    frames_used=1,
                )
        else:
            alignment = AlignmentResult(
                focus_m=wd_init,
                stig_x=0.0,
                stig_y=0.0,
                contrast=float(controls.get("contrast", 50.0)),
                brightness=float(controls.get("brightness", 0.0)),
                sharpness_score=0.0,
                frames_used=0,
            )

        waypoints: list[Waypoint] | None = None
        tiles_scanned = 0
        from_loose_screen = False
        text_low = brief.lower()
        is_loose_particle = (
            "loose particle" in text_low
            or ("particle" in text_low and "fingers" not in text_low and "wires" not in text_low and "m3" not in text_low)
        )
        if self.config.use_overview_roi and is_loose_particle and caps.allowed_controls is not None:
            waypoints = discover_loose_particle_waypoints(
                session, caps, wd=alignment.focus_m, prefer_detector=plan_det, srot_rad=rotation
            )
            tiles_scanned += 2
            if waypoints:
                from_loose_screen = True
                coarse_mag = max(coarse_mag, 650.0)
                coarse_res = "512x384"
        elif self.config.use_overview_roi:
            det_ov = compatible_detector(plan_det, low_vac=bool(ro.get("lowVac", False)))
            safe_set(
                session,
                caps,
                stageX=0.0,
                stageY=0.0,
                mag=120.0,
                res="512x384",
                dwell=0.8e-6,
                detector=det_ov,
            )
            ov_frame, ov_ro = session.acquire()
            ro, mitigated = ensure_uncharged(session, caps, ov_ro, preferred_detector=plan_det)
            if mitigated:
                ov_frame, ro = session.acquire()
            tiles_scanned += 1
            waypoints = discover_roi_waypoints(
                ov_frame, mag_120x=120.0, brief=brief, coarse_mag=coarse_mag, srot_rad=rotation
            )

        if not waypoints:
            waypoints = self.explorer.generate_spiral_waypoints(mag=coarse_mag, max_radius_m=520e-6)

        safe_set(
            session,
            caps,
            mag=coarse_mag,
            res=coarse_res,
            dwell=max(self.config.coarse_dwell_s, 1.5e-6) if coarse_mag <= 300.0 else self.config.coarse_dwell_s,
            focus=safe_wd_guard(alignment.focus_m),
            detector=compatible_detector(plan_det, low_vac=bool(ro.get("lowVac", False))),
        )

        ranked: list[tuple[float, float, float, AnomalyCandidate]] = []
        fallback_ranked: list[tuple[float, float, float, AnomalyCandidate]] = []
        prefer_large_blob = "large" in text_low and "particle" in text_low
        require_pad_crack = "crack" in text_low and "pad" in text_low
        tile_cap = min(self.config.max_search_tiles, 4) if from_loose_screen else self.config.max_search_tiles
        stage2_tiles = 0
        for wp in waypoints[:tile_cap]:
            safe_set(session, caps, stageX=wp.x_m, stageY=wp.y_m)
            frame, ro = session.acquire()
            tiles_scanned += 1
            stage2_tiles += 1
            cand, _ = self._detect(frame, mag=coarse_mag, srot_rad=rotation, brief=brief)
            px, py = clamp_stage(wp.x_m + cand.delta_stage_x_m, wp.y_m + cand.delta_stage_y_m)
            size_weight = min(3.0, max(cand.approx_span_px, 4.0) / 10.0) if prefer_large_blob else 1.0
            rank_val = cand.snr * min(cand.score, 80.0) * size_weight
            fallback_ranked.append((rank_val, px, py, cand))
            if cand.score >= self.config.min_coarse_score:
                ranked.append((rank_val, px, py, cand))

            if self.config.early_stop and len(waypoints) > 1:
                best_cand_now = max(ranked, key=lambda item: item[0])[3] if ranked else cand
                min_tiles = 1 if (from_loose_screen and not prefer_large_blob) else min(self.config.early_stop_min_tiles, tile_cap)
                pad_ok = (not require_pad_crack) or best_cand_now.method == "pad_interior_crack" or stage2_tiles >= min(3, tile_cap)
                confident = (
                    stage2_tiles >= min_tiles
                    and pad_ok
                    and best_cand_now.snr >= self.config.early_stop_snr
                    and best_cand_now.score >= self.config.early_stop_min_score
                    and best_cand_now.approx_span_px >= 5.0
                )
                if confident:
                    break

        if not ranked:
            ranked = fallback_ranked
        ranked.sort(key=lambda item: item[0], reverse=True)

        top_candidates: list[tuple[float, float, AnomalyCandidate]] = []
        for _, px, py, cand in ranked:
            if all(np.hypot(px - ux, py - uy) > 15e-6 for ux, uy, _ in top_candidates):
                top_candidates.append((px, py, cand))
            if len(top_candidates) >= self.config.top_k_candidates:
                break

        eff_mid_mag = min(self.config.mid_mag, max(600.0, 0.7 * verify_mag))
        used_gemini = plan_used_gemini
        base_focus = safe_wd_guard(alignment.focus_m)
        base_sx, base_sy = alignment.stig_x, alignment.stig_y
        if len(top_candidates) > 1 and self.vlm.available:
            crops: list[np.ndarray] = []
            for cx, cy, _ in top_candidates:
                safe_set(
                    session,
                    caps,
                    stageX=cx,
                    stageY=cy,
                    mag=eff_mid_mag,
                    res=self.config.verify_res,
                    dwell=self.config.coarse_dwell_s,
                    focus=base_focus,
                    stigX=base_sx,
                    stigY=base_sy,
                )
                crop_f, _ = session.acquire()
                crops.append(crop_f)
            choice = self.vlm.choose_best_candidate(crops, brief=brief)
            used_gemini = used_gemini or choice.used_gemini
            if 0 < choice.best_index < len(top_candidates):
                chosen = top_candidates.pop(choice.best_index)
                top_candidates.insert(0, chosen)

        best_final: tuple[float, float, AnomalyCandidate, AlignmentResult, np.ndarray] | None = None
        stage4_res = "1024x768" if verify_mag <= 3000.0 else self.config.verify_res
        stage4_mid_dwell = max(self.config.coarse_dwell_s, 1.5e-6) if verify_mag <= 3000.0 else self.config.coarse_dwell_s
        for cand_idx, (cand_x, cand_y, _) in enumerate(top_candidates):
            if verify_mag / max(coarse_mag, 1.0) > 4.0:
                safe_set(
                    session,
                    caps,
                    stageX=cand_x,
                    stageY=cand_y,
                    mag=eff_mid_mag,
                    res=stage4_res,
                    dwell=stage4_mid_dwell,
                    focus=base_focus,
                    stigX=base_sx,
                    stigY=base_sy,
                )
                mid_frame, _ = session.acquire()
                mid_cand, _ = self._detect(mid_frame, mag=eff_mid_mag, srot_rad=rotation, brief=brief)
                cur_x, cur_y = clamp_stage(cand_x + mid_cand.delta_stage_x_m, cand_y + mid_cand.delta_stage_y_m)
            else:
                cur_x, cur_y = cand_x, cand_y

            safe_set(
                session,
                caps,
                stageX=cur_x,
                stageY=cur_y,
                mag=verify_mag,
                res=stage4_res,
                dwell=self.config.verify_dwell_s,
            )
            hi_frame, hi_ro = session.acquire()
            hi_rep = analyze_image_quality(hi_frame, crop_hud=True)
            max_dn = 65535.0 if np.asarray(hi_frame).dtype == np.uint16 else 255.0
            if (hi_rep.p99 - hi_rep.p1) / max_dn < 0.03 and hi_rep.std / max_dn < 0.015 and cand_idx + 1 < len(top_candidates):
                continue
            pre_hi, _ = self._detect(hi_frame, mag=verify_mag, srot_rad=rotation, brief=brief)
            if pre_hi.snr < 1.6 and cand_idx + 1 < len(top_candidates):
                continue

            if bool(hi_ro.get("charging", False)):
                hi_ro, mitigated_hi = ensure_uncharged(session, caps, hi_ro, preferred_detector=plan_det)
                if mitigated_hi:
                    hi_frame, hi_ro = session.acquire()
                    pre_hi, _ = self._detect(hi_frame, mag=verify_mag, srot_rad=rotation, brief=brief)

            if self.config.high_mag_focus and (verify_mag >= 8000.0 or caps.allowed_controls is None):
                alignment = self.calibrator.align_column(session, init_readouts=hi_ro, caps=caps)
                safe_set(
                    session,
                    caps,
                    mag=verify_mag,
                    res=stage4_res,
                    dwell=self.config.verify_dwell_s,
                    focus=safe_wd_guard(alignment.focus_m),
                    stigX=alignment.stig_x,
                    stigY=alignment.stig_y,
                )
                hi_frame, hi_ro = session.acquire()
                refined, _ = self._detect(hi_frame, mag=verify_mag, srot_rad=rotation, brief=brief)
            else:
                refined = pre_hi

            final_x, final_y = clamp_stage(cur_x + refined.delta_stage_x_m, cur_y + refined.delta_stage_y_m)
            safe_set(session, caps, stageX=final_x, stageY=final_y)
            if answer_mode == "locate" and math.hypot(final_x - cur_x, final_y - cur_y) > 0.3e-6:
                hi_frame, hi_ro = session.acquire()
                if math.hypot(final_x - cur_x, final_y - cur_y) > 4.0e-6:
                    post_cand, _ = self._detect(hi_frame, mag=verify_mag, srot_rad=rotation, brief=brief)
                    if post_cand.snr >= 2.0 and post_cand.approx_span_px >= self.config.min_target_span_px:
                        refined = post_cand
                        nxt_x, nxt_y = clamp_stage(final_x + post_cand.delta_stage_x_m, final_y + post_cand.delta_stage_y_m)
                        if math.hypot(nxt_x - final_x, nxt_y - final_y) > 0.3e-6:
                            final_x, final_y = nxt_x, nxt_y
                            safe_set(session, caps, stageX=final_x, stageY=final_y)
                            hi_frame, hi_ro = session.acquire()

            best_final = (final_x, final_y, refined, alignment, hi_frame)
            if refined.snr >= 2.2 or len(top_candidates) == 1:
                break

        if best_final is None:
            return CenterOutResult(
                submitted=False,
                answer_mode=answer_mode,
                stage_x_m=0.0,
                stage_y_m=0.0,
                measured_value=None,
                alignment=alignment,
                candidate=None,
                submission_response=None,
                tiles_scanned=tiles_scanned,
                used_gemini=used_gemini,
            )

        final_x, final_y, refined, alignment, final_frame = best_final

        if answer_mode == "measure":
            meas_mag = verify_mag
            safe_set(session, caps, mag=meas_mag, res="1024x768", dwell=2.0e-6)
            meas_frame, _ = session.acquire()
            m_res: MetrologyResult = measure_feature(meas_frame, mag=meas_mag, brief=brief)
            if m_res.kind in ("diameter", "radius", "square_side") and m_res.pixel_span > 720.0 and meas_mag >= 600.0:
                meas_mag = max(300.0, 0.5 * meas_mag)
                safe_set(session, caps, mag=meas_mag, res="1024x768", dwell=2.0e-6)
                meas_frame, _ = session.acquire()
                m_res = measure_feature(meas_frame, mag=meas_mag, brief=brief)
            resp = session.submit(value=m_res.value_m)
            return CenterOutResult(
                submitted=True,
                answer_mode="measure",
                stage_x_m=final_x,
                stage_y_m=final_y,
                measured_value=m_res.value_m,
                alignment=alignment,
                candidate=refined,
                submission_response=resp,
                tiles_scanned=tiles_scanned,
                used_gemini=used_gemini,
            )

        if refined.approx_span_px < self.config.min_target_span_px and refined.snr < 2.2:
            return CenterOutResult(
                submitted=False,
                answer_mode="locate",
                stage_x_m=final_x,
                stage_y_m=final_y,
                measured_value=None,
                alignment=alignment,
                candidate=refined,
                submission_response=None,
                tiles_scanned=tiles_scanned,
                used_gemini=used_gemini,
            )

        resp = session.submit(x=final_x, y=final_y)
        return CenterOutResult(
            submitted=True,
            answer_mode="locate",
            stage_x_m=final_x,
            stage_y_m=final_y,
            measured_value=None,
            alignment=alignment,
            candidate=refined,
            submission_response=resp,
            tiles_scanned=tiles_scanned,
            used_gemini=used_gemini,
        )
