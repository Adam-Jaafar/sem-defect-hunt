"""Image-quality, autofocus, stigmation anisotropy, and SNR metrics for SEM frames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class ImageQualityReport:
    """Summary statistics and no-reference sharpness/anisotropy metrics."""

    mean: float
    std: float
    p1: float
    p50: float
    p99: float
    saturated_pct: float
    zero_pct: float
    tenengrad: float
    laplacian_var: float
    hf_fft_fraction: float
    fft_quadrupole_anisotropy: float
    grad_p95: float


def to_float_grayscale(frame: np.ndarray, crop_hud: bool = True) -> np.ndarray:
    """Convert a 2D uint16/uint8 or RGBA/RGB simulator PNG array into float64 grayscale.

    Handles both raw `semtwin` 2D arrays `(H, W)` and downloaded simulator PNGs
    where an 832x1024 RGBA image appends a 64-px black HUD banner below row 768.
    """
    arr = np.asarray(frame)
    if arr.ndim == 3:
        # Exclude alpha channel if RGBA so alpha=255 does not bias intensity.
        arr = arr[:, :, :3].mean(axis=2)
    gray = arr.astype(np.float64)
    if crop_hud and gray.shape[0] > 768 and np.all(gray[768, :100] == 0):
        gray = gray[:768, :]
    return gray


def load_sem_grayscale(path: str | Path, crop_hud: bool = True) -> np.ndarray:
    """Load an SEM image from disk as a 2D float64 array without HUD banner."""
    with Image.open(path) as im:
        return to_float_grayscale(np.asarray(im), crop_hud=crop_hud)


def compute_tenengrad(gray: np.ndarray) -> tuple[float, float]:
    """Return (mean Sobel energy, 95th-percentile gradient magnitude)."""
    gx = ndimage.sobel(gray, axis=1)
    gy = ndimage.sobel(gray, axis=0)
    g2 = gx * gx + gy * gy
    return float(np.mean(g2)), float(np.percentile(np.sqrt(g2), 95))


def _fft_power_grid(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    centered = gray - float(np.mean(gray))
    mag2 = np.abs(np.fft.fftshift(np.fft.fft2(centered))) ** 2
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    r = np.hypot(yy - cy, xx - cx)
    ang_deg = np.degrees(np.arctan2(yy - cy, xx - cx)) % 180.0
    return mag2, r, ang_deg


def compute_hf_fft_fraction(
    gray: np.ndarray,
    r_min: float = 20.0,
    r_max: float = 180.0,
) -> float:
    """Return fraction of non-DC 2D FFT power in mid-to-high spatial frequencies."""
    mag2, r, _ = _fft_power_grid(gray)
    scale = min(gray.shape) / 768.0
    lo = max(4.0, r_min * scale)
    hi = max(lo + 4.0, r_max * scale)
    total = float(mag2[r >= 1.0].sum())
    if total <= 0.0:
        return 0.0
    band = float(mag2[(r >= lo) & (r <= hi)].sum())
    return band / total


def compute_fft_anisotropy(gray: np.ndarray) -> tuple[float, dict[str, float]]:
    """Measure directional asymmetry across 0, 45, 90, 135 deg axes for stigmation."""
    mag2, r, ang = _fft_power_grid(gray)
    scale = min(gray.shape) / 768.0
    ring = (r >= max(6.0, 15.0 * scale)) & (r <= max(20.0, 120.0 * scale))
    sectors = {
        "deg0": float(mag2[ring & ((ang < 22.5) | (ang >= 157.5))].mean()),
        "deg45": float(mag2[ring & (ang >= 22.5) & (ang < 67.5)].mean()),
        "deg90": float(mag2[ring & (ang >= 67.5) & (ang < 112.5)].mean()),
        "deg135": float(mag2[ring & (ang >= 112.5) & (ang < 157.5)].mean()),
    }
    hv_ratio = abs(sectors["deg0"] - sectors["deg90"]) / (sectors["deg0"] + sectors["deg90"] + 1e-9)
    diag_ratio = abs(sectors["deg45"] - sectors["deg135"]) / (sectors["deg45"] + sectors["deg135"] + 1e-9)
    return float(max(hv_ratio, diag_ratio)), sectors


def analyze_image_quality(frame: np.ndarray, crop_hud: bool = True) -> ImageQualityReport:
    """Compute brightness/clipping and sharpness/astigmatism quality metrics."""
    gray = to_float_grayscale(frame, crop_hud=crop_hud)
    max_val = 65535.0 if np.asarray(frame).dtype == np.uint16 else 255.0
    sat_thresh = 0.985 * max_val
    zero_thresh = 0.012 * max_val

    tenengrad, grad_p95 = compute_tenengrad(gray)
    lap_var = float(np.var(ndimage.laplace(gray)))
    hf_frac = compute_hf_fft_fraction(gray)
    aniso, _ = compute_fft_anisotropy(gray)
    p1, p50, p99 = np.percentile(gray, [1.0, 50.0, 99.0])

    return ImageQualityReport(
        mean=float(np.mean(gray)),
        std=float(np.std(gray)),
        p1=float(p1),
        p50=float(p50),
        p99=float(p99),
        saturated_pct=float(100.0 * np.mean(gray >= sat_thresh)),
        zero_pct=float(100.0 * np.mean(gray <= zero_thresh)),
        tenengrad=tenengrad,
        laplacian_var=lap_var,
        hf_fft_fraction=hf_frac,
        fft_quadrupole_anisotropy=aniso,
        grad_p95=grad_p95,
    )
