"""Stage 4 end-to-end DefectHuntAgent supporting locate, measure, and align tasks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy import ndimage

from .alignment import AlignmentResult, ColumnCalibrator
from .detector import AnomalyCandidate, DefectDetector
from .explorer import CoarseExplorer, Waypoint
from .kinematics import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    clamp_stage,
    pixel_size_m,
    pixel_to_stage_delta,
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


@dataclass(frozen=True)
class HuntResult:
    """Outcome summary returned by `DefectHuntAgent`."""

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


def _choose_search_profile(brief: str, cfg: HuntConfig) -> tuple[float, str, float]:
    """Select (coarse_mag, coarse_res, verify_mag) tuned to brief feature size."""
    text = brief.lower()
    if any(k in text for k in ("nanocube", "100 nm", "100nm", "smaller than 1")):
        return max(cfg.coarse_mag, 1200.0), "512x384", max(cfg.verify_mag, 12000.0)
    if any(k in text for k in ("unetched", "flat film", "pillars are missing")):
        return 250.0, "1024x768", 900.0
    if any(k in text for k in ("large loose particle",)):
        return cfg.coarse_mag, cfg.coarse_res, min(cfg.verify_mag, 2400.0)
    if any(k in text for k in ("resist", "grating", "0.5 um")):
        return max(cfg.coarse_mag, 650.0), "1024x768", cfg.verify_mag
    if any(k in text for k in ("crack", "m3", "m4", "wire")):
        return max(cfg.coarse_mag, 750.0), "512x384", max(cfg.verify_mag, 6000.0)
    return cfg.coarse_mag, cfg.coarse_res, cfg.verify_mag


def _discover_roi_waypoints(
    frame_120x: np.ndarray,
    mag_120x: float,
    brief: str,
    coarse_mag: float,
    srot_rad: float = 0.0,
) -> list[Waypoint] | None:
    """Use a 120x full-chip overview to focus waypoints onto active structures."""
    gray = to_float_grayscale(frame_120x, crop_hud=True)
    h, w = gray.shape
    text = brief.lower()

    # Local texture / contrast map suppresses uniform substrate & salt-and-pepper noise
    sm = ndimage.gaussian_filter(gray, sigma=2.0)
    local_mean = ndimage.uniform_filter(sm, size=19)
    local_sq = ndimage.uniform_filter(sm * sm, size=19)
    local_std = np.sqrt(np.maximum(0.0, local_sq - local_mean * local_mean))

    # Threshold active structured regions
    thr = max(float(np.percentile(local_std, 72.0)), float(np.median(local_std)) * 1.65)
    mask = ndimage.binary_closing(local_std >= thr, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    labels, n_lbl = ndimage.label(mask)
    if n_lbl == 0:
        return None

    comps: list[tuple[int, float, float, float, float, float, float]] = []
    for lbl in range(1, n_lbl + 1):
        ys, xs = np.where(labels == lbl)
        area = len(ys)
        if area < 400:
            continue
        xmin_c, xmax_c = float(xs.min()), float(xs.max())
        ymin_c, ymax_c = float(ys.min()), float(ys.max())
        bw, bh = xmax_c - xmin_c, ymax_c - ymin_c
        # Filter thin vertical/horizontal sample-edge border strips (e.g. metalens outer rim lines)
        if (bw < 0.08 * w and bh > 0.55 * h and (xmin_c < 0.05 * w or xmax_c > 0.95 * w)) or (
            bh < 0.08 * h and bw > 0.55 * w and (ymin_c < 0.05 * h or ymax_c > 0.95 * h)
        ):
            continue
        comps.append((area, float(xs.mean()), float(ys.mean()), xmin_c, xmax_c, ymin_c, ymax_c))

    if not comps:
        return None
    comps.sort(key=lambda c: c[0], reverse=True)

    # Target the secondary test square beside the main metalens for cone-angle tasks
    if any(k in text for k in ("test area", "taper", "sidewall", "cone")):
        interior = [
            c
            for c in comps
            if c[0] >= 1500 and 0.14 * w <= c[3] and c[4] <= 0.86 * w and 0.14 * h <= c[5] and c[6] <= 0.86 * h
        ]
        if len(interior) >= 2:
            _, cx, cy, _, _, _, _ = interior[1]
            dx, dy = pixel_to_stage_delta(
                cx * (DEFAULT_IMAGE_WIDTH / w), cy * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
            )
            sx, sy = clamp_stage(dx, dy)
            return [Waypoint(x_m=sx, y_m=sy, ring=0)]
        return [Waypoint(x_m=-225e-6, y_m=0.0, ring=0)]

    # Target the main circular metalens array cleanly: at 250x (508 um HFW) a single centered frame covers the whole metalens
    if any(k in text for k in ("metalens", "unetched", "flat film", "pillars are missing", "no pillars")):
        interior_ml = [
            c
            for c in comps
            if c[0] >= 8000 and 0.14 * w <= c[3] and c[4] <= 0.86 * w and 0.10 * h <= c[5] and c[6] <= 0.90 * h
        ]
        if interior_ml:
            _, cx, cy, _, _, _, _ = interior_ml[0]
            center_dx, center_dy = pixel_to_stage_delta(
                cx * (DEFAULT_IMAGE_WIDTH / w), cy * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
            )
            center_dx, center_dy = clamp_stage(center_dx, center_dy)
        else:
            center_dx, center_dy = 0.0, 0.0
        if coarse_mag <= 380.0:
            return [Waypoint(x_m=center_dx, y_m=center_dy, ring=0)]
        hfw_c = 0.127 / coarse_mag
        step_x, step_y = hfw_c * 0.78, (0.75 * hfw_c) * 0.78
        grid_ml: list[Waypoint] = []
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                sx, sy = clamp_stage(center_dx + ix * step_x, center_dy + iy * step_y)
                grid_ml.append(Waypoint(x_m=sx, y_m=sy, ring=max(abs(ix), abs(iy))))
        return sorted(grid_ml, key=lambda wpt: wpt.ring)

    # Target peripheral contact pads & anchor pads explicitly when brief mentions contact pads
    if any(k in text for k in ("pad", "contact pad")):
        wps: list[Waypoint] = []
        px_ov = pixel_size_m(mag_120x, image_width=w)
        # Check peripheral edge bands (left x < 0.10*w, right x > 0.90*w) plus non-shuttle components
        edge_y_fractions = (0.20, 0.34, 0.49, 0.64, 0.80)
        for edge_u in (0.025 * w, 0.975 * w):
            u_lo = max(0, int(edge_u - 0.03 * w))
            u_hi = min(w, int(edge_u + 0.03 * w))
            strip = gray[:, u_lo:u_hi]
            if float(np.std(strip)) < 5.0:
                continue
            y_list = edge_y_fractions if edge_u < 0.5 * w else (0.52,)
            for yf in y_list:
                dx, dy = pixel_to_stage_delta(
                    edge_u * (DEFAULT_IMAGE_WIDTH / w), yf * DEFAULT_IMAGE_HEIGHT, mag=mag_120x, srot_rad=srot_rad
                )
                # Step slightly outward onto pad center
                dx_out = dx + (35e-6 if abs(dx) > 50e-6 and dx > 0 else (-35e-6 if abs(dx) > 50e-6 else 0.0))
                sx, sy = clamp_stage(dx_out, dy)
                wps.append(Waypoint(x_m=sx, y_m=sy, ring=0))
        for _, px_c, py_c, x0, x1, y0, y1 in comps[1:5]:
            if (x1 - x0) * px_ov < 200e-6 and (y1 - y0) * px_ov < 200e-6:
                dx, dy = pixel_to_stage_delta(
                    px_c * (DEFAULT_IMAGE_WIDTH / w), py_c * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
                )
                sx, sy = clamp_stage(dx, dy)
                wps.append(Waypoint(x_m=sx, y_m=sy, ring=1))
        if wps:
            return wps

    # Target stepped window (ASIC) or main MEMS comb-finger banks around largest structured component
    _, cx, cy, xmin, xmax, ymin, ymax = comps[0]

    px_ov = pixel_size_m(mag_120x, image_width=w)
    box_w_m = max(120e-6, (xmax - xmin) * px_ov)
    box_h_m = max(120e-6, (ymax - ymin) * px_ov)
    center_dx, center_dy = pixel_to_stage_delta(
        cx * (DEFAULT_IMAGE_WIDTH / w), cy * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
    )

    if any(k in text for k in ("fingers", "comb")):
        # Comb fingers sit on the left and right outer thirds of the central MEMS cavity (skip solid shuttle center)
        hfw_c = 0.127 / coarse_mag
        step_y = (0.75 * hfw_c) * 0.78
        ny = max(3, min(4, int(math.ceil(0.70 * box_h_m / step_y))))
        comb_wps: list[Waypoint] = []
        for bank_sign in (-1.0, 1.0):
            bx = center_dx + bank_sign * 0.30 * box_w_m
            for iy in range(-(ny // 2), (ny + 1) // 2 + (1 if ny % 2 == 0 else 0)):
                sx, sy = clamp_stage(bx, center_dy + iy * step_y)
                comb_wps.append(Waypoint(x_m=sx, y_m=sy, ring=abs(iy)))
        return sorted(comb_wps, key=lambda wpt: wpt.ring)

    if any(k in text for k in ("stepped window", "m3", "m4")):
        box_w_m = max(210e-6, box_w_m)
        box_h_m = max(360e-6, box_h_m)

    hfw_c = 0.127 / coarse_mag
    step_x = hfw_c * 0.78
    step_y = (0.75 * hfw_c) * 0.78
    nx = max(1, min(5, int(math.ceil(box_w_m / step_x))))
    ny = max(1, min(5, int(math.ceil(box_h_m / step_y))))

    grid_wps: list[Waypoint] = []
    for ix in range(-(nx // 2), (nx + 1) // 2 + (1 if nx % 2 == 0 else 0)):
        for iy in range(-(ny // 2), (ny + 1) // 2 + (1 if ny % 2 == 0 else 0)):
            sx, sy = clamp_stage(center_dx + ix * step_x, center_dy + iy * step_y)
            grid_wps.append(Waypoint(x_m=sx, y_m=sy, ring=max(abs(ix), abs(iy))))
    # Deduplicate close points
    unique: list[Waypoint] = []
    for wp in sorted(grid_wps, key=lambda wpt: wpt.ring):
        if all(math.hypot(wp.x_m - u.x_m, wp.y_m - u.y_m) > 10e-6 for u in unique):
            unique.append(wp)
    return unique or None


def _discover_loose_particle_waypoints(
    session: FullSession,
    caps: SessionCapabilities,
    wd: float,
    prefer_detector: str = "etd",
    srot_rad: float = 0.0,
) -> list[Waypoint] | None:
    """Cover 100% of [-600, +600] um stage with two 100x frames to spot loose particles."""
    if not caps.can_set("mag"):
        return None
    det = compatible_detector(prefer_detector, low_vac=False)
    safe_set(
        session,
        caps,
        mag=100.0,
        res="1024x768",
        dwell=1.5e-6,
        focus=safe_wd_guard(wd),
        stigX=0.0,
        stigY=0.0,
        detector=det,
    )
    candidates: list[tuple[float, float, float]] = []
    for sy_ov in (180e-6, -180e-6):
        safe_set(session, caps, stageX=0.0, stageY=sy_ov)
        frame, _ = session.acquire()
        gray = to_float_grayscale(frame, crop_hud=True)
        h, w = gray.shape
        # 5x5 median suppresses 1-2 px thin alignment crosshairs & horizontal streaks while preserving >=5 um particles
        med = ndimage.median_filter(gray, size=5)
        sm = ndimage.gaussian_filter(med, sigma=1.1)
        bg = ndimage.gaussian_filter(med, sigma=11.0)
        resid = np.abs(sm - bg)

        # Suppress large structured device blocks AND circuit wires / square pads / test patterns (>600 px or long traces)
        lm = ndimage.uniform_filter(sm, size=25)
        lsq = ndimage.uniform_filter(sm * sm, size=25)
        lstd = np.sqrt(np.maximum(0.0, lsq - lm * lm))
        med_tex = max(1e-3, float(np.median(lstd)))
        tex_mask = ndimage.binary_closing(lstd > 2.2 * med_tex, iterations=3)
        lbl_t, n_t = ndimage.label(tex_mask)
        struct_mask = np.zeros_like(tex_mask)
        for idx in range(1, n_t + 1):
            pts = lbl_t == idx
            if int(np.sum(pts)) > 1800:
                struct_mask |= pts

        # Also suppress circuit lines, square contact pads, & calibration boxes on test target chips
        sm_bg = float(np.median(sm))
        mad_sm = max(1.0, float(np.median(np.abs(sm - sm_bg))) * 1.4826)
        feat_mask = np.abs(sm - sm_bg) > max(12.0, 4.0 * mad_sm)
        feat_mask = ndimage.binary_closing(feat_mask, iterations=2)
        lbl_f, n_f = ndimage.label(feat_mask)
        for idx in range(1, n_f + 1):
            ys_f, xs_f = np.where(lbl_f == idx)
            area_f = len(ys_f)
            if area_f < 25:
                continue
            bw_f = int(xs_f.max() - xs_f.min() + 1)
            bh_f = int(ys_f.max() - ys_f.min() + 1)
            if area_f > 600 or max(bw_f, bh_f) > 55:
                struct_mask |= (lbl_f == idx)

        if np.any(struct_mask):
            struct_mask = ndimage.binary_dilation(struct_mask, iterations=8)
            resid[struct_mask] = 0.0

        # Suppress pixels outside [-565, +565] um stage borders & HUD borders
        px_m = pixel_size_m(100.0, image_width=w)
        resid[:22, :] = 0.0
        resid[h - 22 :, :] = 0.0
        resid[:, :26] = 0.0
        resid[:, w - 26 :] = 0.0
        yy, xx = np.indices((h, w))
        du_px = xx - w / 2.0
        dv_px = yy - h / 2.0
        c_r, s_r = math.cos(srot_rad), math.sin(srot_rad)
        stage_x_map = (-du_px * c_r - dv_px * s_r) * px_m
        stage_y_map = sy_ov + (du_px * s_r - dv_px * c_r) * px_m
        resid[(np.abs(stage_x_map) > 565e-6) | (np.abs(stage_y_map) > 565e-6)] = 0.0

        # Extract top local compact maxima
        work = resid.copy()
        for _ in range(6):
            ay, ax = np.unravel_index(np.argmax(work), work.shape)
            peak = float(work[ay, ax])
            if peak <= 0.0:
                break
            dx, dy = pixel_to_stage_delta(
                float(ax) * (DEFAULT_IMAGE_WIDTH / w),
                float(ay) * (DEFAULT_IMAGE_HEIGHT / h),
                mag=100.0,
                srot_rad=srot_rad,
            )
            sx, sy = clamp_stage(dx, sy_ov + dy)
            # Measure local compact area around peak to downrank 1-px crosshair streaks
            y0, y1 = max(0, ay - 10), min(h, ay + 11)
            x0, x1 = max(0, ax - 10), min(w, ax + 11)
            patch = work[y0:y1, x0:x1]
            blob_px = float(np.sum(patch >= 0.4 * peak))
            compact_bonus = 1.0 if blob_px >= 6.0 else 0.45
            candidates.append((peak * compact_bonus, sx, sy))
            work[max(0, ay - 22) : min(h, ay + 23), max(0, ax - 22) : min(w, ax + 23)] = 0.0

    candidates.sort(key=lambda item: item[0], reverse=True)
    wps: list[Waypoint] = []
    for _, sx, sy in candidates:
        if all(math.hypot(sx - u.x_m, sy - u.y_m) > 45e-6 for u in wps):
            wps.append(Waypoint(x_m=sx, y_m=sy, ring=0))
        if len(wps) >= 6:
            break
    return wps or None


class DefectHuntAgent:
    """Unified 4-stage FSM+CV agent with optional Gemini VLM & charging guards."""

    def __init__(
        self,
        config: HuntConfig | None = None,
        calibrator: ColumnCalibrator | None = None,
        explorer: CoarseExplorer | None = None,
        detector: DefectDetector | None = None,
        vlm_verifier: GeminiSEMVerifier | None = None,
    ) -> None:
        self.config = config or HuntConfig()
        self.calibrator = calibrator or ColumnCalibrator()
        self.explorer = explorer or CoarseExplorer(overlap=0.25)
        self.detector = detector or DefectDetector()
        self.vlm = vlm_verifier or GeminiSEMVerifier()

    def _prepare_session_geometry(
        self,
        session: FullSession,
        caps: SessionCapabilities,
        prefer_detector: str,
        keep_tilt: bool = False,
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
        _, ro = session.acquire()
        ro, _ = ensure_uncharged(session, caps, ro, preferred_detector=prefer_detector)
        controls, ro = read_controls_and_readouts(session, cached_ro=ro)
        return controls, ro

    def _run_align_task(self, session: FullSession, caps: SessionCapabilities) -> HuntResult:
        controls, ro = self._prepare_session_geometry(session, caps, prefer_detector="etd")
        alignment = self.calibrator.align_column(session, init_readouts=ro, caps=caps)
        resp = session.submit()
        sx = float(ro.get("stage", {}).get("x", controls.get("stageX", 0.0)))
        sy = float(ro.get("stage", {}).get("y", controls.get("stageY", 0.0)))
        return HuntResult(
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
    ) -> HuntResult:
        """Measure pillar sidewall taper angle [rad] using tilted side-profile imaging."""
        controls, ro = self._prepare_session_geometry(session, caps, prefer_detector="etd", keep_tilt=False)
        # Proactive low landing energy (1.5 kV) prevents dielectric charging at high mag/tilt
        if caps.can_set("hv"):
            safe_set(session, caps, hv=1500.0)
        safe_set(session, caps, stageX=0.0, stageY=0.0, mag=120.0, res="512x384", dwell=1e-6)
        ov_frame, _ = session.acquire()
        rotation = _image_rotation(session, ro)
        wps = _discover_roi_waypoints(
            ov_frame, mag_120x=120.0, brief=brief, coarse_mag=1500.0, srot_rad=rotation
        )
        tx, ty = (wps[0].x_m, wps[0].y_m) if wps else (-225e-6, 0.0)

        # Tilt first at 500x (254 um HFW) and re-center the square directly under tilt (tilt shifts stageY & stageX)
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
            # Square at 500x is ~220x170 px (vs metalens arc touching left border)
            if 1000.0 <= area5 <= 80000.0 and int(xs5.min()) > int(0.35 * g500.shape[1]):
                fill5 = area5 / max(1.0, float((xs5.max() - xs5.min() + 1) * (ys5.max() - ys5.min() + 1)))
                score5 = area5 * fill5
                if best_sq is None or score5 > best_sq[0]:
                    best_sq = (score5, float(xs5.mean()), float(ys5.mean()))
        if best_sq is not None:
            dx_sq, dy_sq = pixel_to_stage_delta(
                best_sq[1] * (DEFAULT_IMAGE_WIDTH / g500.shape[1]),
                best_sq[2] * (DEFAULT_IMAGE_HEIGHT / g500.shape[0]),
                mag=500.0,
                srot_rad=rotation,
            )
            tx, ty = clamp_stage(tx + dx_sq, ty + dy_sq)

        # Center dense pillar rows inside tilted test square at 2500x -> 5000x
        safe_set(session, caps, stageX=tx, stageY=ty, mag=2500.0, res="512x384", dwell=1.5e-6)
        tilt2k, ro_2k = session.acquire()
        ro_2k, _ = ensure_uncharged(session, caps, ro_2k, preferred_detector="etd")
        g2k = to_float_grayscale(tilt2k, crop_hud=True)
        r_e2 = ndimage.uniform_filter1d(np.std(g2k, axis=1), size=48)
        best_v2 = float(np.argmax(r_e2))
        dx_t, dy_t = pixel_to_stage_delta(
            g2k.shape[1] / 2.0, best_v2, mag=2500.0, srot_rad=rotation, image_width=g2k.shape[1], image_height=g2k.shape[0]
        )
        tx, ty = clamp_stage(tx + dx_t, ty + dy_t)

        # Zoom to 15 kx and sweep focus +/-250 um around wd (tilt shifts focus ~100 um)
        safe_set(session, caps, stageX=tx, stageY=ty, mag=15000.0, res="512x384", dwell=1.5e-6)
        _, ro_15k = session.acquire()
        ro_15k, _ = ensure_uncharged(session, caps, ro_15k, preferred_detector="etd")
        tilt_cal = ColumnCalibrator(focus_span_m=0.25e-3, focus_points=7, stig_span=0.06, stig_points=3)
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
        # Segment bright tilted pillar silhouettes and measure top-vs-base width difference per pillar band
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
        # Full width delta = 2 * H * tan(alpha) -> tan(alpha) = (0.5 * dw_m) / H (independent of tilt foreshortening)
        angle_rad = max(0.02, min(0.65, math.atan2(0.5 * dw_m, h_pillar_m)))

        resp = session.submit(value=angle_rad)
        return HuntResult(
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

    def run_task(self, session: FullSession, challenge_meta: dict[str, Any] | None = None) -> HuntResult:
        """Unified entrypoint dispatching `locate`, `measure`, or `align` tasks."""
        if (
            not isinstance(session, RetryingSession)
            and hasattr(session, "image")
            and hasattr(session, "readouts")
            and hasattr(session, "wait")
        ):
            session = RetryingSession(session)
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
        return self.run_locate_or_measure(session, brief=brief, answer_mode=plan.answer_mode, caps=caps, plan_det=plan.prefer_detector, plan_used_gemini=plan.used_gemini)

    def run_locate_task(self, session: FullSession, brief: str = "") -> HuntResult:
        """Backward-compatible wrapper executing a `locate` task."""
        caps = SessionCapabilities.from_session(session)
        return self.run_locate_or_measure(session, brief=brief, answer_mode="locate", caps=caps)

    def run_locate_or_measure(
        self,
        session: FullSession,
        brief: str = "",
        answer_mode: str = "locate",
        caps: SessionCapabilities | None = None,
        plan_det: str = "etd",
        plan_used_gemini: bool = False,
    ) -> HuntResult:
        """Execute Pre-Reset -> ROI Discovery/Spiral -> Top-K + Gemini Verify -> High-Mag Align -> Submit."""
        caps = caps or SessionCapabilities.from_session(session)
        controls, ro = self._prepare_session_geometry(session, caps, prefer_detector=plan_det)
        coarse_mag, coarse_res, verify_mag = _choose_search_profile(brief, self.config)

        # Compute actual image rotation (srot + stage rot) after Stage 0 reset in case rot/srot are locked
        rotation = _image_rotation(session, ro)

        # Stage 1 (Skip blind pre-alignment on live server where stage.wd & stig=0 are anchored)
        wd_init = extract_focus_wd(controls, ro)
        if self.config.pre_align and caps.allowed_controls is None:
            safe_set(session, caps, mag=coarse_mag, res=coarse_res, dwell=self.config.coarse_dwell_s)
            frame0, ro = session.acquire()
            rep0 = analyze_image_quality(frame0, crop_hud=True)
            if rep0.std > 12.0 and rep0.tenengrad > 50.0:
                alignment = self.calibrator.align_column(session, init_readouts=ro, caps=caps)
            else:
                c, b, _ = self.calibrator.calibrate_contrast_brightness(
                    session,
                    caps=caps,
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

        # Stage 2: Build waypoints via 100x wide-particle screening, 120x ROI discovery, or spiral
        waypoints: list[Waypoint] | None = None
        tiles_scanned = 0
        text_low = brief.lower()
        is_loose_particle = (
            "loose particle" in text_low
            or ("particle" in text_low and "fingers" not in text_low and "wires" not in text_low and "m3" not in text_low)
        )
        if self.config.use_overview_roi and is_loose_particle and caps.allowed_controls is not None:
            waypoints = _discover_loose_particle_waypoints(
                session, caps, wd=alignment.focus_m, prefer_detector=plan_det, srot_rad=rotation
            )
            tiles_scanned += 2
            if waypoints:
                coarse_mag = max(coarse_mag, 650.0)
                coarse_res = "512x384"
        elif self.config.use_overview_roi and any(
            k in text_low for k in ("stepped window", "metalens", "contact pad", "pad", "fingers", "m3", "m4", "taper")
        ):
            safe_set(session, caps, stageX=0.0, stageY=0.0, mag=120.0, res="512x384", dwell=1e-6)
            ov_frame, _ = session.acquire()
            tiles_scanned += 1
            waypoints = _discover_roi_waypoints(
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
        for wp in waypoints[: self.config.max_search_tiles]:
            safe_set(session, caps, stageX=wp.x_m, stageY=wp.y_m)
            frame, ro = session.acquire()
            tiles_scanned += 1
            cand, _ = self.detector.detect(frame, mag=coarse_mag, srot_rad=rotation, brief=brief)
            px, py = clamp_stage(wp.x_m + cand.delta_stage_x_m, wp.y_m + cand.delta_stage_y_m)
            size_weight = min(3.0, max(cand.approx_span_px, 4.0) / 10.0) if prefer_large_blob else 1.0
            rank_val = cand.snr * min(cand.score, 80.0) * size_weight
            fallback_ranked.append((rank_val, px, py, cand))
            if cand.score >= self.config.min_coarse_score:
                ranked.append((rank_val, px, py, cand))

        if not ranked:
            ranked = fallback_ranked
        ranked.sort(key=lambda item: item[0], reverse=True)

        top_candidates: list[tuple[float, float, AnomalyCandidate]] = []
        for _, px, py, cand in ranked:
            if all(np.hypot(px - ux, py - uy) > 15e-6 for ux, uy, _ in top_candidates):
                top_candidates.append((px, py, cand))
            if len(top_candidates) >= self.config.top_k_candidates:
                break

        # Stage 3b: Gather zoomed crops for optional Gemini Vision candidate disambiguation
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

        # Stage 4: Mid-zoom center -> High-mag alignment -> Sub-pixel center -> Submit
        best_final: tuple[float, float, AnomalyCandidate, AlignmentResult, np.ndarray] | None = None
        stage4_res = "1024x768" if verify_mag <= 3000.0 else self.config.verify_res
        stage4_mid_dwell = max(self.config.coarse_dwell_s, 1.5e-6) if verify_mag <= 3000.0 else self.config.coarse_dwell_s
        for cand_idx, (cand_x, cand_y, _) in enumerate(top_candidates):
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
            mid_frame, mid_ro = session.acquire()
            mid_cand, _ = self.detector.detect(mid_frame, mag=eff_mid_mag, srot_rad=rotation, brief=brief)
            cur_x, cur_y = clamp_stage(cand_x + mid_cand.delta_stage_x_m, cand_y + mid_cand.delta_stage_y_m)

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
            pre_hi, _ = self.detector.detect(hi_frame, mag=verify_mag, srot_rad=rotation, brief=brief)
            if pre_hi.snr < 1.6 and cand_idx + 1 < len(top_candidates):
                continue

            if self.config.high_mag_focus and (verify_mag >= 8000.0 or caps.allowed_controls is None):
                alignment = self.calibrator.align_column(session, init_readouts=hi_ro, caps=caps)
                safe_set(
                    session,
                    caps,
                    mag=verify_mag,
                    res=self.config.verify_res,
                    dwell=self.config.verify_dwell_s,
                    focus=safe_wd_guard(alignment.focus_m),
                    stigX=alignment.stig_x,
                    stigY=alignment.stig_y,
                )
                hi_frame, hi_ro = session.acquire()
                refined, _ = self.detector.detect(hi_frame, mag=verify_mag, srot_rad=rotation, brief=brief)
            else:
                refined = pre_hi

            final_x, final_y = clamp_stage(cur_x + refined.delta_stage_x_m, cur_y + refined.delta_stage_y_m)
            safe_set(session, caps, stageX=final_x, stageY=final_y)
            if answer_mode == "locate" and math.hypot(final_x - cur_x, final_y - cur_y) > 0.3e-6:
                hi_frame, hi_ro = session.acquire()
                if math.hypot(final_x - cur_x, final_y - cur_y) > 4.0e-6:
                    post_cand, _ = self.detector.detect(hi_frame, mag=verify_mag, srot_rad=rotation, brief=brief)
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
            return HuntResult(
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
            # If target nearly fills or clips FOV during size measurement, zoom out once for unclipped bounds
            if m_res.kind in ("diameter", "radius", "square_side") and m_res.pixel_span > 720.0 and meas_mag >= 600.0:
                meas_mag = max(300.0, 0.5 * meas_mag)
                safe_set(session, caps, mag=meas_mag, res="1024x768", dwell=2.0e-6)
                meas_frame, _ = session.acquire()
                m_res = measure_feature(meas_frame, mag=meas_mag, brief=brief)
            resp = session.submit(value=m_res.value_m)
            return HuntResult(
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
            return HuntResult(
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
        return HuntResult(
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
