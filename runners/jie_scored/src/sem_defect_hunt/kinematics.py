"""Stage, magnification, scan-time, and touch-safety kinematics for the Virtual SEM."""

from __future__ import annotations

import math

HFW_CONSTANT_M = 0.127
DEFAULT_IMAGE_WIDTH = 1024
DEFAULT_IMAGE_HEIGHT = 768
STAGE_LIMIT_M = 600e-6
WD_TOUCH_LIMIT_M = 3.00e-3
WD_MIN_SAFE_M = 3.05e-3
WD_MAX_M = 40.0e-3


def hfw_from_mag(mag: float) -> float:
    """Return horizontal field width in meters for a given magnification."""
    if mag <= 0:
        raise ValueError(f"Magnification must be positive, got {mag}")
    return HFW_CONSTANT_M / float(mag)


def pixel_size_m(mag: float, image_width: int = DEFAULT_IMAGE_WIDTH) -> float:
    """Return physical pixel pitch in meters at full 1024-px sensor reference."""
    if image_width <= 0:
        raise ValueError(f"image_width must be positive, got {image_width}")
    return hfw_from_mag(mag) / float(image_width)


def pixel_to_stage_delta(
    u: float,
    v: float,
    mag: float,
    srot_rad: float = 0.0,
    image_width: int = DEFAULT_IMAGE_WIDTH,
    image_height: int = DEFAULT_IMAGE_HEIGHT,
) -> tuple[float, float]:
    """Compute (delta_stage_x, delta_stage_y) in meters to center pixel (u, v).

    In the simulator frame (row 0 top, col 0 left), increasing stageX moves image
    content right and increasing stageY moves image content down. With scan rotation
    srot_rad == 0 and no tilt, centering pixel (u, v) requires:
        dX = -(u - cx) * px, dY = -(v - cy) * px.
    """
    px = pixel_size_m(mag, image_width=image_width)
    du = u - (image_width / 2.0)
    dv = v - (image_height / 2.0)
    dx_cam = -du * px
    dy_cam = -dv * px
    if srot_rad == 0.0:
        return dx_cam, dy_cam
    cos_r = math.cos(srot_rad)
    sin_r = math.sin(srot_rad)
    # Measured in the sandbox (mems, 2026-12-15): a stage step D moves the image content by
    # R(a) D / pixel with a = srot + stage rot and R(a) = [[cos a, -sin a], [sin a, cos a]] in
    # (u right, v down) pixel axes. Centring therefore needs D = R(-a) applied to the unrotated
    # offset. Pass srot_rad = srot + rot (see agent._image_rotation).
    return (dx_cam * cos_r + dy_cam * sin_r, -dx_cam * sin_r + dy_cam * cos_r)


def stage_to_pixel(
    target_x_m: float,
    target_y_m: float,
    stage_x_m: float,
    stage_y_m: float,
    mag: float,
    image_width: int = DEFAULT_IMAGE_WIDTH,
    image_height: int = DEFAULT_IMAGE_HEIGHT,
) -> tuple[float, float]:
    """Invert stage offset to pixel coordinates (u, v) assuming srot=0, tilt=0."""
    px = pixel_size_m(mag, image_width=image_width)
    u = (image_width / 2.0) - (target_x_m - stage_x_m) / px
    v = (image_height / 2.0) - (target_y_m - stage_y_m) / px
    return u, v


def clamp_stage(x_m: float, y_m: float, limit_m: float = STAGE_LIMIT_M) -> tuple[float, float]:
    """Clamp stage coordinates within [-600 um, +600 um]."""
    return (
        max(-limit_m, min(limit_m, float(x_m))),
        max(-limit_m, min(limit_m, float(y_m))),
    )


def safe_wd_guard(wd_m: float, min_safe_m: float = WD_MIN_SAFE_M, max_m: float = WD_MAX_M) -> float:
    """Keep working distance strictly above the 3.00 mm touch alarm threshold."""
    return max(min_safe_m, min(max_m, float(wd_m)))


def estimate_active_scan_time_s(width: int, height: int, dwell_s: float) -> float:
    """Return active pixel dwell integration time (excluding turnaround overhead)."""
    if width <= 0 or height <= 0 or dwell_s <= 0:
        raise ValueError("Scan dimensions and dwell time must be positive.")
    return float(width) * float(height) * float(dwell_s)


def default_score(
    q: float,
    t_s: float,
    base: float = 1000.0,
    t_ref_s: float = 300.0,
    charge_c: float = 0.0,
    dose_ref_c: float | None = None,
    touch_alarms: int = 0,
    alarm_penalty: float = 50.0,
    attempt: int = 1,
    attempt_penalty: float = 100.0,
) -> float:
    """Evaluate the default Virtual SEM challenge scoring equation."""
    dose_factor = 1.0 if not dose_ref_c else math.exp(-charge_c / dose_ref_c)
    raw = (
        base * q * math.exp(-t_s / t_ref_s) * dose_factor
        - alarm_penalty * touch_alarms
        - attempt_penalty * max(0, attempt - 1)
    )
    return round(max(0.0, min(10.0 * base, raw)), 2)
