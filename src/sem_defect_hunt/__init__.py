"""Autonomous 4-stage SEM Defect Hunt prototype package."""

from .agent import DefectHuntAgent, HuntConfig, HuntResult
from .alignment import ColumnCalibrator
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
from .line_operators import AnalyticLineBank, compute_line_response_map
from .metrology import MetrologyResult, measure_feature
from .metrics import (
    ImageQualityReport,
    analyze_image_quality,
    compute_fft_anisotropy,
    compute_hf_fft_fraction,
    compute_tenengrad,
    load_sem_grayscale,
)
from .session_utils import SessionCapabilities, ensure_uncharged, safe_set
from .vlm_gemini import GeminiSEMVerifier

__all__ = [
    "AnalyticLineBank",
    "AnomalyCandidate",
    "CoarseExplorer",
    "ColumnCalibrator",
    "DEFAULT_IMAGE_HEIGHT",
    "DEFAULT_IMAGE_WIDTH",
    "DefectDetector",
    "DefectHuntAgent",
    "GeminiSEMVerifier",
    "HFW_CONSTANT_M",
    "HuntConfig",
    "HuntResult",
    "ImageQualityReport",
    "MetrologyResult",
    "STAGE_LIMIT_M",
    "SessionCapabilities",
    "WD_MIN_SAFE_M",
    "Waypoint",
    "analyze_image_quality",
    "compute_fft_anisotropy",
    "compute_hf_fft_fraction",
    "compute_line_response_map",
    "compute_tenengrad",
    "ensure_uncharged",
    "hfw_from_mag",
    "load_sem_grayscale",
    "measure_feature",
    "pixel_size_m",
    "pixel_to_stage_delta",
    "safe_set",
    "safe_wd_guard",
    "stage_to_pixel",
]
