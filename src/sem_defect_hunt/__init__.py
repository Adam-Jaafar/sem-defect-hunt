"""Autonomous 4-stage SEM Defect Hunt prototype package."""

from .agent import DefectHuntAgent, HuntConfig, HuntResult
from .alignment import ColumnCalibrator, DirectionalSplitCalibrator, align_directional
from .detector import AnomalyCandidate, DefectDetector
from .explorer import CoarseExplorer, Waypoint
from .kinematics import (
    DEFAULT_IMAGE_HEIGHT,
    DEFAULT_IMAGE_WIDTH,
    HFW_CONSTANT_M,
    STAGE_LIMIT_M,
    WD_MIN_SAFE_M,
    hfw_from_mag,
    pixel_size_m,
    pixel_to_stage_delta,
    safe_wd_guard,
    stage_to_pixel,
)
from .metrics import (
    ImageQualityReport,
    analyze_image_quality,
    compute_fft_anisotropy,
    compute_hf_fft_fraction,
    compute_tenengrad,
    load_sem_grayscale,
)

__all__ = [
    "AnomalyCandidate",
    "CoarseExplorer",
    "ColumnCalibrator",
    "DEFAULT_IMAGE_HEIGHT",
    "DEFAULT_IMAGE_WIDTH",
    "DefectDetector",
    "DefectHuntAgent",
    "DirectionalSplitCalibrator",
    "HFW_CONSTANT_M",
    "HuntConfig",
    "HuntResult",
    "ImageQualityReport",
    "STAGE_LIMIT_M",
    "WD_MIN_SAFE_M",
    "Waypoint",
    "align_directional",
    "analyze_image_quality",
    "compute_fft_anisotropy",
    "compute_hf_fft_fraction",
    "compute_tenengrad",
    "hfw_from_mag",
    "load_sem_grayscale",
    "pixel_size_m",
    "pixel_to_stage_delta",
    "safe_wd_guard",
    "stage_to_pixel",
]
