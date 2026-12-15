"""Offline physics-consistent Virtual SEM practice environment for benchmarking.

Models the documented Bracara Photonics SEM digital twin kinematics,
defocus/astigmatism PSF blur, ETD/BSE contrast, shot noise, stage bounds
(+/-600 um), WD touch alarm (<3.00 mm), and exact competition scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from .kinematics import (
    STAGE_LIMIT_M,
    WD_TOUCH_LIMIT_M,
    clamp_stage,
    default_score,
    hfw_from_mag,
)


@dataclass(frozen=True)
class TaskSpec:
    """Randomized practice episode ground truth (kept hidden from agents)."""

    specimen_kind: str  # "periodic_grating" | "cpu_grid" | "isolated_particle"
    target_x_m: float
    target_y_m: float
    defect_radius_m: float
    true_focus_m: float
    true_stig_x: float
    true_stig_y: float
    tolerance_m: float = 4.0e-6
    brief: str = "Locate the defect on the specimen."


class OfflinePracticeSession:
    """Drop-in local practice session matching `semtwin` session API."""

    def __init__(self, spec: TaskSpec, seed: int = 0) -> None:
        self.spec = spec
        self.rng = np.random.default_rng(seed)

        # Misaligned unknown start matching Challenge Card 3.2 description
        self.controls: dict[str, Any] = {
            "mag": float(self.rng.uniform(220.0, 400.0)),
            "focus": float(spec.true_focus_m + self.rng.choice([-1.0, 1.0]) * self.rng.uniform(0.14e-3, 0.34e-3)),
            "stigX": float(self.rng.uniform(-0.75, 0.75)),
            "stigY": float(self.rng.uniform(-0.75, 0.75)),
            "contrast": float(self.rng.uniform(38.0, 62.0)),
            "brightness": float(self.rng.uniform(-12.0, 12.0)),
            "stageX": float(self.rng.uniform(-220e-6, 220e-6)),
            "stageY": float(self.rng.uniform(-220e-6, 220e-6)),
            "detector": "etd",
            "res": "256x192",
            "dwell": 1.0e-6,
            "srot": 0.0,
        }
        self.sim_time_s = 0.0
        self.actions = 0
        self.frames = 0
        self.touch_alarms = 0
        self.attempts = 0
        self.done = False

    def set(self, **controls: Any) -> None:
        for k, v in controls.items():
            if k in ("stageX", "stageY"):
                self.controls[k] = max(-STAGE_LIMIT_M, min(STAGE_LIMIT_M, float(v)))
            elif k == "focus":
                f_val = float(v)
                if f_val < WD_TOUCH_LIMIT_M:
                    self.touch_alarms += 1
                    f_val = WD_TOUCH_LIMIT_M
                self.controls[k] = f_val
            elif k == "mag":
                self.controls[k] = max(100.0, min(500000.0, float(v)))
            else:
                self.controls[k] = v
            self.actions += 1

    def wait(self, seconds: float) -> None:
        self.sim_time_s += max(0.0, float(seconds))

    def _parse_res(self) -> tuple[int, int]:
        res = str(self.controls.get("res", "256x192"))
        w_s, h_s = res.split("x")
        return int(w_s), int(h_s)

    def acquire(self) -> tuple[np.ndarray, dict[str, Any]]:
        w, h = self._parse_res()
        dwell = float(self.controls.get("dwell", 1.0e-6))
        # Realistic frame time: dwell integration + line/frame turnaround
        frame_time = w * h * dwell + 0.035 * (h / 192.0)
        self.sim_time_s += frame_time
        self.frames += 1

        mag = float(self.controls["mag"])
        hfw = hfw_from_mag(mag)
        px = hfw / float(w)
        sx = float(self.controls["stageX"])
        sy = float(self.controls["stageY"])

        # Physical world coordinates for every pixel in the field of view
        u = np.arange(w, dtype=np.float64)[None, :]
        v = np.arange(h, dtype=np.float64)[:, None]
        wx = sx - (u - w / 2.0) * px
        wy = sy - (v - h / 2.0) * px

        det = str(self.controls.get("detector", "etd")).lower()
        kind = self.spec.specimen_kind

        if kind == "periodic_grating":
            # Crisp 1.0 um pitch resist lines/spaces + sharp break/bridge defect
            pitch_m = 1.0e-6
            wave = np.cos(2.0 * np.pi * wx / pitch_m)
            base_tex = 155.0 + 75.0 * np.tanh(3.5 * wave)
            # Subtle litho grain along lines
            grain = 10.0 * np.sin(2.0 * np.pi * wx / 0.14e-6) * np.cos(2.0 * np.pi * wy / 0.18e-6)
            base_tex = base_tex + grain
            dx = wx - self.spec.target_x_m
            dy = wy - self.spec.target_y_m
            r = np.hypot(dx, dy)
            mask = 0.5 * (1.0 - np.tanh((r - self.spec.defect_radius_m) / 0.05e-6))
            img = base_tex * (1.0 - mask) + 235.0 * mask
        elif kind == "cpu_grid":
            # Crisp orthogonal M1/M2 interconnect trenches + Cu grain boundaries + bridge defect
            gx = np.tanh(4.0 * np.cos(2.0 * np.pi * wx / 8.0e-6))
            gy = np.tanh(4.0 * np.cos(2.0 * np.pi * wy / 8.0e-6))
            grain = 14.0 * np.sin(2.0 * np.pi * (wx + wy) / 0.35e-6) * np.cos(2.0 * np.pi * (wx - wy) / 0.28e-6)
            base_tex = 128.0 + 62.0 * np.maximum(gx, gy) + grain
            dx = wx - self.spec.target_x_m
            dy = wy - self.spec.target_y_m
            r = np.hypot(dx, dy)
            mask = 0.5 * (1.0 - np.tanh((r - self.spec.defect_radius_m) / 0.06e-6))
            img = base_tex + 105.0 * mask
        else:
            # Crisp step-edge high-Z Au particle/ring with polycrystalline grain texture
            base_tex = np.full((h, w), 8.0 if det == "etd" else 14.0, dtype=np.float64)
            dx = wx - self.spec.target_x_m
            dy = wy - self.spec.target_y_m
            r = np.hypot(dx, dy)
            mask = 0.5 * (1.0 - np.tanh((r - self.spec.defect_radius_m) / 0.04e-6))
            grain = 22.0 * np.sin(2.0 * np.pi * wx / 0.16e-6) * np.cos(2.0 * np.pi * wy / 0.16e-6)
            amp = (205.0 if det == "bse" else 192.0) + grain
            img = base_tex + amp * mask

        # Defocus & anisotropic astigmatism PSF blur (use OpenCV if available for speed)
        df_mm = abs(float(self.controls["focus"]) - self.spec.true_focus_m) * 1000.0
        dsx = abs(float(self.controls["stigX"]) - self.spec.true_stig_x)
        dsy = abs(float(self.controls["stigY"]) - self.spec.true_stig_y)
        scale_res = w / 1024.0
        sigma_x = max(0.25, (0.35 + 14.0 * df_mm + 4.0 * dsx) * scale_res)
        sigma_y = max(0.25, (0.35 + 14.0 * df_mm + 4.0 * dsy) * scale_res)
        try:
            import cv2
            img = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma_x, sigmaY=sigma_y)
        except ImportError:
            img = ndimage.gaussian_filter(img, sigma=(sigma_y, sigma_x))

        # Contrast / brightness + shot noise (higher noise for BSD or low dwell)
        c_gain = float(self.controls["contrast"]) / 50.0
        b_shift = float(self.controls["brightness"]) * 1.6
        img = (img - 128.0) * c_gain + 128.0 + b_shift

        noise_sigma = (2.8 if det == "bse" else 1.4) / max(0.4, np.sqrt(dwell / 1.0e-6))
        img = img + self.rng.normal(0.0, noise_sigma, size=img.shape)
        frame = np.clip(img, 0.0, 255.0).astype(np.uint8)

        ro = {
            "t": self.sim_time_s,
            "mag": mag,
            "hfw": hfw,
            "pixel": px,
            "focus": float(self.controls["focus"]),
            "stigX": float(self.controls["stigX"]),
            "stigY": float(self.controls["stigY"]),
            "contrast": float(self.controls["contrast"]),
            "brightness": float(self.controls["brightness"]),
            "detector": det,
            "srot": 0.0,
            "touchAlarm": self.touch_alarms > 0,
            "stage": {
                "x": sx,
                "y": sy,
                "wd": float(self.controls["focus"]),
                "tilt": 0.0,
                "rot": 0.0,
            },
            "scan": {"frameTime": frame_time, "frame": self.frames},
        }
        return frame, ro

    def submit(self, x: float | None = None, y: float | None = None, value: float | None = None) -> dict[str, Any]:
        del value
        self.attempts += 1
        self.actions += 1
        sx = float(self.controls["stageX"]) if x is None else float(x)
        sy = float(self.controls["stageY"]) if y is None else float(y)
        sx, sy = clamp_stage(sx, sy)

        err_m = float(np.hypot(sx - self.spec.target_x_m, sy - self.spec.target_y_m))
        mag = float(self.controls["mag"])
        px_1024 = hfw_from_mag(mag) / 1024.0
        target_px_across = (2.0 * self.spec.defect_radius_m) / px_1024
        hfw = hfw_from_mag(mag)
        in_view = (abs(sx - self.spec.target_x_m) <= 0.5 * hfw) and (
            abs(sy - self.spec.target_y_m) <= 0.375 * hfw
        )
        df_mm = abs(float(self.controls["focus"]) - self.spec.true_focus_m) * 1000.0
        dstig = float(
            np.hypot(
                float(self.controls["stigX"]) - self.spec.true_stig_x,
                float(self.controls["stigY"]) - self.spec.true_stig_y,
            )
        )
        sharp = df_mm <= 0.06 and dstig <= 0.35

        correct = (err_m <= self.spec.tolerance_m) and in_view and (target_px_across >= 15.0) and sharp
        if correct:
            q = 1.0 - 0.5 * (err_m / self.spec.tolerance_m)
            score = default_score(
                q=q,
                t_s=self.sim_time_s,
                touch_alarms=self.touch_alarms,
                attempt=self.attempts,
            )
            reason = "ok"
            self.done = True
        else:
            q = 0.0
            score = 0.0
            reasons = []
            if err_m > self.spec.tolerance_m:
                reasons.append(f"off_target({err_m*1e6:.2f}um)")
            if target_px_across < 15.0:
                reasons.append(f"too_small({target_px_across:.1f}px)")
            if not sharp:
                reasons.append(f"unsharp(df={df_mm:.3f}mm,dstig={dstig:.2f})")
            reason = ",".join(reasons) or "rejected"

        return {
            "correct": correct,
            "reason": reason,
            "score": score,
            "q": q,
            "error_m": err_m,
            "target_px": target_px_across,
            "t_s": self.sim_time_s,
            "frames": self.frames,
            "actions": self.actions,
            "attempts_left": max(0, 1 - self.attempts),
        }


def sample_random_task(rng: np.random.Generator, kind: str | None = None) -> TaskSpec:
    """Sample a randomized practice defect task across 3 specimen archetypes."""
    kinds = ("periodic_grating", "cpu_grid", "isolated_particle")
    chosen = kind or str(rng.choice(kinds))
    if chosen == "periodic_grating":
        radius = float(rng.uniform(0.6e-6, 1.1e-6))
        brief = "Locate the resist grating bridge/break defect."
    elif chosen == "cpu_grid":
        radius = float(rng.uniform(0.9e-6, 1.8e-6))
        brief = "Locate the short circuit metal bridge defect."
    else:
        radius = float(rng.uniform(0.6e-6, 1.3e-6))
        brief = "Locate the hidden gold particle on the sample."

    return TaskSpec(
        specimen_kind=chosen,
        target_x_m=float(rng.uniform(-420e-6, 420e-6)),
        target_y_m=float(rng.uniform(-420e-6, 420e-6)),
        defect_radius_m=radius,
        true_focus_m=float(rng.uniform(9.85e-3, 10.15e-3)),
        true_stig_x=float(rng.uniform(-0.25, 0.25)),
        true_stig_y=float(rng.uniform(-0.25, 0.25)),
        tolerance_m=4.5e-6,
        brief=brief,
    )
