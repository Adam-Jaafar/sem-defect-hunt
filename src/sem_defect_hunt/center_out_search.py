"""Center-out stage search, overview ROI discovery, and empirical rotation compensation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage

from .explorer import CoarseExplorer, Waypoint
from .kinematics import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    STAGE_LIMIT_M,
    clamp_stage,
    pixel_size_m,
    safe_wd_guard,
)
from .metrics import to_float_grayscale
from .session_utils import SessionCapabilities, compatible_detector, safe_set


def image_rotation(session: Any, readouts: dict[str, Any]) -> float:
    """Rotation [rad] between stage axes and image axes: scan rotation srot + stage rotation rot."""
    if "srot" in readouts:
        srot = float(readouts["srot"])
    else:
        getter = getattr(session, "get", None)
        srot = float(getter().get("srot", 0.0)) if callable(getter) else 0.0
    rot = float((readouts.get("stage") or {}).get("rot", 0.0))
    return srot + rot


def pixel_to_stage_delta_rotated(
    u: float,
    v: float,
    mag: float,
    srot_rad: float = 0.0,
    image_width: int = DEFAULT_IMAGE_WIDTH,
    image_height: int = DEFAULT_IMAGE_HEIGHT,
) -> tuple[float, float]:
    """Compute (delta_stage_x, delta_stage_y) in meters using R(-(srot + rot)) compensation."""
    px = pixel_size_m(mag, image_width=image_width)
    du = u - (image_width / 2.0)
    dv = v - (image_height / 2.0)
    dx_cam = -du * px
    dy_cam = -dv * px
    if srot_rad == 0.0:
        return dx_cam, dy_cam
    cos_r = math.cos(srot_rad)
    sin_r = math.sin(srot_rad)
    return (dx_cam * cos_r + dy_cam * sin_r, -dx_cam * sin_r + dy_cam * cos_r)


def stage_delta_to_overview_pixel(
    dx_m: float,
    dy_m: float,
    mag_ov: float,
    srot_rad: float,
    w: int,
    h: int,
) -> tuple[float, float]:
    """Invert `pixel_to_stage_delta_rotated` back into overview pixel `(col, row)`."""
    px_ov = pixel_size_m(mag_ov, image_width=DEFAULT_IMAGE_WIDTH)
    cos_r, sin_r = math.cos(srot_rad), math.sin(srot_rad)
    dx_cam = dx_m * cos_r - dy_m * sin_r
    dy_cam = dx_m * sin_r + dy_m * cos_r
    u_ref = (DEFAULT_IMAGE_WIDTH / 2.0) - dx_cam / px_ov
    v_ref = (DEFAULT_IMAGE_HEIGHT / 2.0) - dy_cam / px_ov
    return u_ref * (w / float(DEFAULT_IMAGE_WIDTH)), v_ref * (h / float(DEFAULT_IMAGE_HEIGHT))


def _prioritize_and_prune_roi(
    waypoints: list[Waypoint],
    frame_ov: np.ndarray,
    mag_ov: float,
    coarse_mag: float,
    srot_rad: float,
    active_mask: np.ndarray,
    resid_ov: np.ndarray,
) -> list[Waypoint]:
    """Filter out dead background tiles and rank active tiles by overview anomaly + center proximity."""
    h, w = active_mask.shape
    fov_ov_w = (0.127 / max(coarse_mag, 1.0)) / pixel_size_m(mag_ov, image_width=w)
    half_pw = max(6.0, 0.55 * fov_ov_w)
    half_ph = max(5.0, 0.55 * 0.75 * fov_ov_w)
    med_res = max(1e-3, float(np.median(resid_ov)))

    scored: list[tuple[float, int, Waypoint]] = []
    fallback: list[tuple[float, Waypoint]] = []
    for idx, wp in enumerate(waypoints):
        cx, cy = stage_delta_to_overview_pixel(wp.x_m, wp.y_m, mag_ov=mag_ov, srot_rad=srot_rad, w=w, h=h)
        x0, x1 = max(0, int(round(cx - half_pw))), min(w, int(round(cx + half_pw)) + 1)
        y0, y1 = max(0, int(round(cy - half_ph))), min(h, int(round(cy + half_ph)) + 1)
        if x1 <= x0 or y1 <= y0:
            fallback.append((1.0 / (1.0 + wp.ring), wp))
            continue
        act_frac = float(np.mean(active_mask[y0:y1, x0:x1]))
        patch_r = resid_ov[y0:y1, x0:x1]
        anom_p97 = float(np.percentile(patch_r, 97.0)) if patch_r.size else 0.0
        prio = (anom_p97 * (0.35 + 0.65 * min(1.0, act_frac * 2.5))) / (1.0 + 0.12 * wp.ring)
        fallback.append((prio, wp))
        if act_frac >= 0.08 or anom_p97 >= 2.2 * med_res:
            scored.append((prio, idx, wp))

    if scored:
        scored.sort(key=lambda item: (item[0], -item[2].ring, -item[1]), reverse=True)
        return [item[2] for item in scored]
    fallback.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in fallback]


def discover_roi_waypoints(
    frame_120x: np.ndarray,
    mag_120x: float,
    brief: str,
    coarse_mag: float,
    srot_rad: float = 0.0,
) -> list[Waypoint] | None:
    """Use a 120x full-chip overview to focus center-out waypoints onto active structures."""
    gray = to_float_grayscale(frame_120x, crop_hud=True)
    h, w = gray.shape
    text = brief.lower()

    sm = ndimage.gaussian_filter(gray, sigma=1.6)
    local_mean = ndimage.uniform_filter(sm, size=19)
    local_sq = ndimage.uniform_filter(sm * sm, size=19)
    local_std = np.sqrt(np.maximum(0.0, local_sq - local_mean * local_mean))

    thr = max(float(np.percentile(local_std, 72.0)), float(np.median(local_std)) * 1.65)
    mask = ndimage.binary_closing(local_std >= thr, iterations=3)
    mask = ndimage.binary_fill_holes(mask)
    labels, n_lbl = ndimage.label(mask)
    if n_lbl == 0:
        return None

    bg_ov = ndimage.gaussian_filter(sm, sigma=10.0)
    mask_dil = ndimage.binary_dilation(mask, iterations=10)
    resid_ov = np.abs(sm - bg_ov) * mask_dil.astype(np.float64)
    resid_ov[:14, :] = 0.0
    resid_ov[h - 14 :, :] = 0.0
    resid_ov[:, :16] = 0.0
    resid_ov[:, w - 16 :] = 0.0

    comps: list[tuple[int, float, float, float, float, float, float]] = []
    for lbl in range(1, n_lbl + 1):
        ys, xs = np.where(labels == lbl)
        area = len(ys)
        if area < 400:
            continue
        xmin_c, xmax_c = float(xs.min()), float(xs.max())
        ymin_c, ymax_c = float(ys.min()), float(ys.max())
        bw, bh = xmax_c - xmin_c, ymax_c - ymin_c
        # Filter thin vertical/horizontal sample-edge border strips.
        if (bw < 0.08 * w and bh > 0.55 * h and (xmin_c < 0.05 * w or xmax_c > 0.95 * w)) or (
            bh < 0.08 * h and bw > 0.55 * w and (ymin_c < 0.05 * h or ymax_c > 0.95 * h)
        ):
            continue
        comps.append((area, float(xs.mean()), float(ys.mean()), xmin_c, xmax_c, ymin_c, ymax_c))

    if not comps:
        return None
    comps.sort(key=lambda c: c[0], reverse=True)

    # Target the secondary test square beside the main metalens for cone-angle tasks.
    if any(k in text for k in ("test area", "taper", "sidewall", "cone")):
        interior = [
            c
            for c in comps
            if c[0] >= 1500 and 0.14 * w <= c[3] and c[4] <= 0.86 * w and 0.14 * h <= c[5] and c[6] <= 0.86 * h
        ]
        if len(interior) >= 2:
            _, cx, cy, _, _, _, _ = interior[1]
            dx, dy = pixel_to_stage_delta_rotated(
                cx * (DEFAULT_IMAGE_WIDTH / w), cy * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
            )
            sx, sy = clamp_stage(dx, dy)
            return [Waypoint(x_m=sx, y_m=sy, ring=0)]
        return [Waypoint(x_m=-225e-6, y_m=0.0, ring=0)]

    # Target the main circular metalens array: at 250x a single centered frame covers the whole lens.
    if any(k in text for k in ("metalens", "unetched", "flat film", "pillars are missing", "no pillars")):
        interior_ml = [
            c
            for c in comps
            if c[0] >= 8000 and 0.14 * w <= c[3] and c[4] <= 0.86 * w and 0.10 * h <= c[5] and c[6] <= 0.90 * h
        ]
        if interior_ml:
            _, cx, cy, _, _, _, _ = interior_ml[0]
            center_dx, center_dy = pixel_to_stage_delta_rotated(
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

    # Target peripheral contact pads & anchor pads explicitly when brief mentions contact pads.
    if any(k in text for k in ("pad", "contact pad")):
        wps: list[Waypoint] = []
        px_ov = pixel_size_m(mag_120x, image_width=w)
        edge_y_fractions = (0.20, 0.34, 0.49, 0.64, 0.80)
        for edge_u in (0.025 * w, 0.975 * w):
            u_lo = max(0, int(edge_u - 0.03 * w))
            u_hi = min(w, int(edge_u + 0.03 * w))
            strip = gray[:, u_lo:u_hi]
            if float(np.std(strip)) < 5.0:
                continue
            y_list = edge_y_fractions if edge_u < 0.5 * w else (0.52,)
            for yf in y_list:
                dx, dy = pixel_to_stage_delta_rotated(
                    edge_u * (DEFAULT_IMAGE_WIDTH / w), yf * DEFAULT_IMAGE_HEIGHT, mag=mag_120x, srot_rad=srot_rad
                )
                dx_out = dx + (35e-6 if abs(dx) > 50e-6 and dx > 0 else (-35e-6 if abs(dx) > 50e-6 else 0.0))
                sx, sy = clamp_stage(dx_out, dy)
                wps.append(Waypoint(x_m=sx, y_m=sy, ring=0))
        for _, px_c, py_c, x0, x1, y0, y1 in comps[1:5]:
            if (x1 - x0) * px_ov < 200e-6 and (y1 - y0) * px_ov < 200e-6:
                dx, dy = pixel_to_stage_delta_rotated(
                    px_c * (DEFAULT_IMAGE_WIDTH / w), py_c * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
                )
                sx, sy = clamp_stage(dx, dy)
                wps.append(Waypoint(x_m=sx, y_m=sy, ring=1))
        if wps:
            return wps

    _, cx, cy, xmin, xmax, ymin, ymax = comps[0]
    px_ov = pixel_size_m(mag_120x, image_width=w)
    box_w_m = max(120e-6, (xmax - xmin) * px_ov)
    box_h_m = max(120e-6, (ymax - ymin) * px_ov)
    center_dx, center_dy = pixel_to_stage_delta_rotated(
        cx * (DEFAULT_IMAGE_WIDTH / w), cy * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
    )

    if any(k in text for k in ("fingers", "comb")):
        hfw_c = 0.127 / coarse_mag
        step_y = (0.75 * hfw_c) * 0.78
        ny = max(3, min(4, int(math.ceil(0.70 * box_h_m / step_y))))
        comb_wps: list[Waypoint] = []
        for bank_sign in (-1.0, 1.0):
            bx = center_dx + bank_sign * 0.30 * box_w_m
            for iy in range(-(ny // 2), (ny + 1) // 2 + (1 if ny % 2 == 0 else 0)):
                sx, sy = clamp_stage(bx, center_dy + iy * step_y)
                comb_wps.append(Waypoint(x_m=sx, y_m=sy, ring=abs(iy)))
        comb_sorted = sorted(comb_wps, key=lambda wpt: wpt.ring)
        return _prioritize_and_prune_roi(
            comb_sorted, gray, mag_ov=mag_120x, coarse_mag=coarse_mag, srot_rad=srot_rad, active_mask=mask_dil, resid_ov=resid_ov
        )

    is_stepped = any(k in text for k in ("stepped window", "m3", "m4"))
    if is_stepped:
        box_w_m = max(210e-6, box_w_m)
        box_h_m = max(360e-6, box_h_m)

    hfw_c = 0.127 / coarse_mag
    step_x = hfw_c * 0.78
    step_y = (0.75 * hfw_c) * 0.78
    nx = max(1, min(5, int(math.ceil(box_w_m / step_x))))
    ny = max(1, min(5, int(math.ceil(box_h_m / step_y))))

    grid_wps: list[Waypoint] = []
    # Seed centers of secondary interior active blocks first so split dies aren't missed.
    if not is_stepped:
        for area_i, cx_i, cy_i, x0_i, x1_i, y0_i, y1_i in comps[1:5]:
            if area_i >= 1200 and 0.08 * w <= x0_i and x1_i <= 0.92 * w and 0.08 * h <= y0_i and y1_i <= 0.92 * h:
                dx_i, dy_i = pixel_to_stage_delta_rotated(
                    cx_i * (DEFAULT_IMAGE_WIDTH / w), cy_i * (DEFAULT_IMAGE_HEIGHT / h), mag=mag_120x, srot_rad=srot_rad
                )
                sx_i, sy_i = clamp_stage(dx_i, dy_i)
                grid_wps.append(Waypoint(x_m=sx_i, y_m=sy_i, ring=0))

    for ix_i in range(nx):
        dx_off = (ix_i - 0.5 * (nx - 1)) * step_x
        for iy_i in range(ny):
            dy_off = (iy_i - 0.5 * (ny - 1)) * step_y
            sx, sy = clamp_stage(center_dx + dx_off, center_dy + dy_off)
            ring = max(abs(ix_i - nx // 2), abs(iy_i - ny // 2))
            grid_wps.append(Waypoint(x_m=sx, y_m=sy, ring=ring))
    unique: list[Waypoint] = []
    for wp in sorted(grid_wps, key=lambda wpt: wpt.ring):
        if all(math.hypot(wp.x_m - u.x_m, wp.y_m - u.y_m) > 10e-6 for u in unique):
            unique.append(wp)
    if not unique:
        return None
    return _prioritize_and_prune_roi(
        unique, gray, mag_ov=mag_120x, coarse_mag=coarse_mag, srot_rad=srot_rad, active_mask=mask_dil, resid_ov=resid_ov
    )


def discover_loose_particle_waypoints(
    session: Any,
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
        dwell=0.8e-6,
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
        med = ndimage.median_filter(gray, size=5)
        sm = ndimage.gaussian_filter(med, sigma=1.1)
        bg = ndimage.gaussian_filter(med, sigma=11.0)
        resid = np.abs(sm - bg)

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
                struct_mask |= lbl_f == idx

        if np.any(struct_mask):
            struct_mask = ndimage.binary_dilation(struct_mask, iterations=8)
            resid[struct_mask] = 0.0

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
        resid[(np.abs(stage_x_map) > 580e-6) | (np.abs(stage_y_map) > 580e-6)] = 0.0

        work = resid.copy()
        for _ in range(6):
            ay, ax = np.unravel_index(np.argmax(work), work.shape)
            peak = float(work[ay, ax])
            if peak <= 0.0:
                break
            dx, dy = pixel_to_stage_delta_rotated(
                float(ax) * (DEFAULT_IMAGE_WIDTH / w),
                float(ay) * (DEFAULT_IMAGE_HEIGHT / h),
                mag=100.0,
                srot_rad=srot_rad,
            )
            sx, sy = clamp_stage(dx, sy_ov + dy)
            y0, y1 = max(0, ay - 10), min(h, ay + 11)
            x0, x1 = max(0, ax - 10), min(w, ax + 11)
            patch = work[y0:y1, x0:x1]
            blob_px = float(np.sum(patch >= 0.4 * peak))
            size_score = min(2.8, math.sqrt(max(blob_px, 1.0) / 8.0)) if blob_px >= 6.0 else 0.45
            candidates.append((peak * size_score, sx, sy))
            work[max(0, ay - 22) : min(h, ay + 23), max(0, ax - 22) : min(w, ax + 23)] = 0.0

    candidates.sort(key=lambda item: item[0], reverse=True)
    wps: list[Waypoint] = []
    for _, sx, sy in candidates:
        if all(math.hypot(sx - u.x_m, sy - u.y_m) > 45e-6 for u in wps):
            wps.append(Waypoint(x_m=sx, y_m=sy, ring=0))
        if len(wps) >= 4:
            break
    return wps or None


class CenterOutExplorer(CoarseExplorer):
    """Center-out spiral explorer augmented with overview ROI and loose-particle screening."""

    def __init__(self, overlap: float = 0.25, stage_limit_m: float = STAGE_LIMIT_M) -> None:
        super().__init__(overlap=overlap, stage_limit_m=stage_limit_m)

    def discover_roi(
        self,
        frame_120x: np.ndarray,
        mag_120x: float,
        brief: str,
        coarse_mag: float,
        srot_rad: float = 0.0,
    ) -> list[Waypoint] | None:
        return discover_roi_waypoints(
            frame_120x, mag_120x=mag_120x, brief=brief, coarse_mag=coarse_mag, srot_rad=srot_rad
        )

    def discover_loose_particles(
        self,
        session: Any,
        caps: SessionCapabilities,
        wd: float,
        prefer_detector: str = "etd",
        srot_rad: float = 0.0,
    ) -> list[Waypoint] | None:
        return discover_loose_particle_waypoints(
            session, caps=caps, wd=wd, prefer_detector=prefer_detector, srot_rad=srot_rad
        )
