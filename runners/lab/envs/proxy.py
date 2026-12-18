"""Proxy offline environment for the nine tasks.

It reuses the three texture archetypes of Adam's ``OfflinePracticeSession``
(periodic grating, CPU-like grid, isolated particle) and adds what that
environment lacked for our purposes:

* each scored task is mapped to the closest archetype with a task-like target
  size; tasks with no faithful archetype (patch-etched, patch-unetched,
  cone-angle) raise ``EnvUnsupported`` instead of being silently faked;
* scan rotation srot and stage rotation rot both rotate the pixel-to-stage
  mapping as measured in the sandbox (stage step D moves content by
  R(srot) T(tilt) R(rot) D / pixel);
* ``start="challenge"`` draws the misaligned start from the distribution seen
  in the challenge definitions (mag 800-1360, full-resolution frames,
  |srot| up to 1.3 rad, focus 0.3-0.6 mm off); ``start="easy"`` reproduces
  Adam's original start (mag 220-400, srot 0, 256x192);
* acceptance follows the challenge wording: within tolerance, target in view
  at submission, at least 15 px across, sharp.

Image appearance, stigmator scale and tilt are NOT realistic yet; the sandbox
calibration replaces them. Treat absolute success rates from this environment
as a smoke test of the pipeline, not as a prediction.
"""

from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np
from scipy import ndimage

from ..tasks import TaskInfo

STAGE_LIMIT_M = 600e-6
WD_TOUCH_LIMIT_M = 3.0e-3
MIN_TARGET_PX = 15.0

# task id -> (archetype, target radius range [m], what the radius means)
PROXY: dict[str, tuple[str, tuple[float, float]]] = {
    # gold sphere, saturated in backscattered-electron contrast; the public example says 4-9 um,
    # the scored brief says "large"; sandbox particles are 12-29 um: 4-30 um diameter. Bright irregular debris as distractors.
    "hunt-particle-find": ("gold_particle", (2.0e-6, 15.0e-6)),
    "hunt-particle-size": ("gold_particle", (2.0e-6, 15.0e-6)),
    "hunt-gap-particle": ("isolated_particle", (0.15e-6, 0.45e-6)),  # "smaller than 1 um"
    "hunt-track-short": ("cpu_grid", (0.9e-6, 1.8e-6)),
    "hunt-track-crack": ("periodic_grating", (0.6e-6, 1.1e-6)),
    "hunt-pad-crack": ("periodic_grating", (0.6e-6, 1.1e-6)),
}


class EnvUnsupported(Exception):
    """The proxy environment has no faithful stand-in for this task."""


def _parse_res(res: str) -> tuple[int, int]:
    w, h = str(res).split("x")
    return int(w), int(h)


# Optical model of the proxy. All values are placeholders until the sandbox calibration
# (results/calibration/*_focus_stig.json) provides the real focus and stigmator response.
OPTICS_DEFAULTS = {
    # Start and optimum stigmator values. Scored challenge starts have stigX/Y within +-0.045
    # (materials/api/challenges.json); the optimum is unknown there (sandbox mems: -0.006, 0.297).
    "stig_start_spread": 0.045,  # start stigX/Y drawn uniformly in +-spread
    "true_stig_spread": 0.30,    # optimum stigX/Y drawn uniformly in +-spread
    # Blur in metres, fitted to sandbox focus / stigmator sweeps (mems, 3000x, 2026-12-15):
    # Gaussian sigma = blur_rad * |defocus| + blur_m_per_stig * |stigmator error| per axis.
    "blur_rad": 1.5e-3,
    "blur_m_per_stig": 3.5e-7,
    # Acceptance of "sharp" by the judge (assumed; the server criterion is not published).
    "sharp_defocus_um": 50.0,    # |focus error| below this
    "sharp_stig": 0.20,          # stigmator error norm below this
    # Optimum focus - wd, drawn uniformly (sandbox mems: -85 um; start_probe measures the spread).
    "focus_offset_min_um": -200.0,
    "focus_offset_max_um": 50.0,
    # Where the target lies: [x0, x1, y0, y1] in um. A hunt brief names a region ("the stepped window",
    # "the gaps between the fingers"); a policy that knows the region surveys only that box.
    "target_box_um": None,       # None: anywhere in +-420 um
    # Defocus translates the whole image (sandbox mems, 500x and 1500x, both detectors: about 1.1 um for
    # 300 um of defocus, image offset direction (+0.74, -0.67) in (u right, v down)); linearity assumed.
    "defocus_shift_nm_per_um": 3.7,
}


class ProxyEnv:
    def __init__(self, task: TaskInfo, rng: np.random.Generator, start: str = "challenge",
                 optics: dict | None = None) -> None:
        unknown = set(optics or {}) - set(OPTICS_DEFAULTS)
        if unknown:
            raise ValueError(f"unknown optics options {sorted(unknown)}")
        self.optics = {**OPTICS_DEFAULTS, **(optics or {})}
        o = self.optics
        if task.id not in PROXY:
            raise EnvUnsupported(task.id)
        self.task = task
        self.rng = rng
        self.kind, (rlo, rhi) = PROXY[task.id]
        self.radius = float(rng.uniform(rlo, rhi))
        x0, x1, y0, y1 = (o["target_box_um"] or (-420.0, 420.0, -420.0, 420.0))
        self.target = (float(rng.uniform(x0, x1)) * 1e-6, float(rng.uniform(y0, y1)) * 1e-6)
        # distractors as in sandbox mems BSE at 150x: gold pads and line ends as bright as the particle
        # (rectangles, fill 0.93, aspect 1-3, aligned with the specimen axes) and dimmer dust, smaller than the
        # "large loose particle" of the brief
        self.debris = []
        if self.kind == "gold_particle":
            for _ in range(int(rng.integers(2, 9))):
                bright = rng.random() < 0.7
                self.debris.append((float(rng.uniform(-560e-6, 560e-6)), float(rng.uniform(-560e-6, 560e-6)),
                                    float(rng.uniform(6e-6, 14.5e-6)) if bright
                                    else float(rng.uniform(1.5e-6, max(2.0e-6, 0.8 * self.radius))),
                                    float(rng.uniform(1.0, 3.0)),
                                    float(rng.normal(0.0, 0.03)) if bright else float(rng.uniform(0, math.pi)),
                                    float(rng.uniform(240.0, 255.0)) if bright else float(rng.uniform(150.0, 230.0)),
                                    10.0 if bright else 3.0))
        ts = o["true_stig_spread"]
        self.true_stig = (float(rng.uniform(-ts, ts)), float(rng.uniform(-ts, ts)))
        self.sim_t = 0.0
        self.frames = 0
        self.touch_alarms = 0
        s = task.start
        if start == "challenge":
            wd = float(rng.uniform(9.1e-3, 11.8e-3))
            self.true_focus = wd + 1e-6 * float(rng.uniform(o["focus_offset_min_um"], o["focus_offset_max_um"]))
            focus = self.true_focus + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.3e-3, 0.6e-3))
            self.controls: dict[str, Any] = {
                "mag": float(rng.uniform(800.0, 1360.0)),
                "srot": float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 1.32)),  # scored starts: |srot| 0.45-1.31
                "res": "1024x768",
                "dwell": float(s.get("dwell", 1e-6)),
                "detector": str(s.get("detector", "etd")),
                "contrast": float(s.get("contrast", 50.0)),
                "brightness": float(s.get("brightness", 8.0)),
                "stageX": float(rng.uniform(-420e-6, 420e-6)),
                "stageY": float(rng.uniform(-420e-6, 420e-6)),
                "wd": wd,
                "tilt": float(rng.uniform(0.38, 0.59)),
                "rot": float(rng.uniform(0.0, 2 * math.pi)),
            }
        elif start == "easy":
            self.true_focus = float(rng.uniform(9.85e-3, 10.15e-3))
            focus = self.true_focus + float(rng.choice([-1.0, 1.0]) * rng.uniform(0.14e-3, 0.34e-3))
            self.controls = {
                "mag": float(rng.uniform(220.0, 400.0)),
                "srot": 0.0,
                "res": "256x192",
                "dwell": 1.0e-6,
                "detector": "etd",
                "contrast": float(rng.uniform(38.0, 62.0)),
                "brightness": float(rng.uniform(-12.0, 12.0)),
                "stageX": float(rng.uniform(-220e-6, 220e-6)),
                "stageY": float(rng.uniform(-220e-6, 220e-6)),
                "wd": self.true_focus,
                "tilt": 0.0,
                "rot": 0.0,
            }
        else:
            raise ValueError(f"start must be 'challenge' or 'easy', got {start!r}")
        self.controls["focus"] = focus
        ss = o["stig_start_spread"]
        self.controls["stigX"] = float(rng.uniform(-ss, ss))
        self.controls["stigY"] = float(rng.uniform(-ss, ss))
        # The sandbox is deterministic: the same state gives the same frame, noise included (identical
        # md5 sums of repeated mosaic frames, 2026-12-15). The noise is drawn from the state.
        self.noise_seed = int(rng.integers(2**31))

    # ---------------------------------------------------------------- control
    def set(self, **controls: Any) -> None:
        for k, v in controls.items():
            if k in ("stageX", "stageY"):
                self.controls[k] = max(-STAGE_LIMIT_M, min(STAGE_LIMIT_M, float(v)))
            elif k == "mag":
                self.controls[k] = max(20.0, min(500000.0, float(v)))
            elif k == "wd":
                if float(v) < WD_TOUCH_LIMIT_M:
                    self.touch_alarms += 1
                self.controls[k] = max(WD_TOUCH_LIMIT_M, float(v))
            else:
                self.controls[k] = v

    def act(self, name: str) -> None:
        del name

    def wait(self, seconds: float) -> None:
        self.sim_t += seconds

    def resolution(self) -> tuple[int, int]:
        return _parse_res(self.controls["res"])

    # ---------------------------------------------------------------- imaging
    def _pixel_m(self, width: int) -> float:
        return 0.127 / float(self.controls["mag"]) / float(width)

    def render(self) -> tuple[np.ndarray, dict[str, Any]]:
        c = self.controls
        w, h = self.resolution()
        dwell = float(c["dwell"])
        frame_time = w * h * (dwell + 0.63e-6)  # sandbox frameTime: 1.30 s at 1024x768, 1 us
        self.sim_t += frame_time
        self.frames += 1
        px = self._pixel_m(w)
        u = np.arange(w, dtype=np.float64)[None, :]
        v = np.arange(h, dtype=np.float64)[:, None]
        ox = -(u - w / 2.0) * px
        oy = -(v - h / 2.0) * px
        dsh = self.optics["defocus_shift_nm_per_um"] * 1e-9 * (float(c["focus"]) - self.true_focus) * 1e6
        ox = ox + 0.74 * dsh   # content moved by +d pixels: pixel u shows what was at u - d
        oy = oy - 0.67 * dsh
        # A stage step D moves the content by M D / pixel with M = R(srot) T(tilt) R(rot), so the pixel
        # at image offset o shows world = stage + M^-1 o. Measured in the sandbox (2026-12-15):
        # R(srot) and R(rot) with this sign (docs/image_rotation_check.md), and the tilt foreshortening
        # of stage Y by cos(tilt) at srot = rot = 0. The place of T between the rotations is assumed.
        wx, wy = self._image_to_world(ox, oy)
        det = str(c.get("detector", "etd")).lower()
        tx, ty = self.target
        r = np.hypot(wx - tx, wy - ty)

        if self.kind == "periodic_grating":
            base = 155.0 + 75.0 * np.tanh(3.5 * np.cos(2.0 * np.pi * wx / 1.0e-6))
            base = base + 10.0 * np.sin(2.0 * np.pi * wx / 0.14e-6) * np.cos(2.0 * np.pi * wy / 0.18e-6)
            mask = 0.5 * (1.0 - np.tanh((r - self.radius) / 0.05e-6))
            img = base * (1.0 - mask) + 235.0 * mask
        elif self.kind == "cpu_grid":
            gx = np.tanh(4.0 * np.cos(2.0 * np.pi * wx / 8.0e-6))
            gy = np.tanh(4.0 * np.cos(2.0 * np.pi * wy / 8.0e-6))
            grain = 14.0 * np.sin(2.0 * np.pi * (wx + wy) / 0.35e-6) * np.cos(2.0 * np.pi * (wx - wy) / 0.28e-6)
            mask = 0.5 * (1.0 - np.tanh((r - self.radius) / 0.06e-6))
            img = 128.0 + 62.0 * np.maximum(gx, gy) + grain + 105.0 * mask
        elif self.kind == "gold_particle":
            img = np.full((h, w), 30.0 if det == "etd" else 60.0)
            img = img + 6.0 * np.sin(2.0 * np.pi * wx / 23e-6) * np.cos(2.0 * np.pi * wy / 31e-6)
            for dx0, dy0, a, asp, ang, val, pw in self.debris:
                ca, sa = math.cos(ang), math.sin(ang)
                px_ = (wx - dx0) * ca + (wy - dy0) * sa
                py_ = (-(wx - dx0) * sa + (wy - dy0) * ca) * asp
                # superellipse: power 10 is a pad with rounded corners, power 3 an irregular piece
                rr = (np.abs(px_) ** pw + np.abs(py_) ** pw) ** (1 / pw) / a
                img = np.where(rr < 1.0, val * (1.0 if det == "bse" else 0.8), img)
            mask = 0.5 * (1.0 - np.tanh((r - self.radius) / 0.04e-6))
            img = img * (1.0 - mask) + (255.0 if det == "bse" else 200.0) * mask
        else:
            base = np.full((h, w), 8.0 if det == "etd" else 14.0)
            mask = 0.5 * (1.0 - np.tanh((r - self.radius) / 0.04e-6))
            grain = 22.0 * np.sin(2.0 * np.pi * wx / 0.16e-6) * np.cos(2.0 * np.pi * wy / 0.16e-6)
            img = base + ((205.0 if det == "bse" else 192.0) + grain) * mask

        df_mm, dsx, dsy = self._misalignment()
        o = self.optics
        blur_m = o["blur_rad"] * df_mm * 1e-3
        sig_x = max(0.25, 0.35 * w / 1024.0 + (blur_m + o["blur_m_per_stig"] * dsx) / px)
        sig_y = max(0.25, 0.35 * w / 1024.0 + (blur_m + o["blur_m_per_stig"] * dsy) / px)
        img = ndimage.gaussian_filter(img, sigma=(sig_y, sig_x))
        img = (img - 128.0) * (float(c["contrast"]) / 50.0) + 128.0 + float(c["brightness"]) * 1.6
        noise = (2.8 if det == "bse" else 1.4) / max(0.4, math.sqrt(dwell / 1.0e-6))
        state = tuple(sorted((k, round(v, 12) if isinstance(v, float) else str(v)) for k, v in c.items()))
        nrng = np.random.default_rng([self.noise_seed, zlib.crc32(repr(state).encode())])
        img = img + nrng.normal(0.0, noise, size=img.shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8), self.readouts(frame_time=frame_time)

    def _misalignment(self) -> tuple[float, float, float]:
        c = self.controls
        df_mm = abs(float(c["focus"]) - self.true_focus) * 1000.0
        return df_mm, abs(float(c["stigX"]) - self.true_stig[0]), abs(float(c["stigY"]) - self.true_stig[1])

    def readouts(self, frame_time: float | None = None) -> dict[str, Any]:
        c = self.controls
        w, h = self.resolution()
        mag = float(c["mag"])
        return {
            "t": self.sim_t,
            "vacuum": "ready",
            "beam": True,
            "mag": mag,
            "hfw": 0.127 / mag,
            "pixel": 0.127 / mag / w,
            "focus": float(c["focus"]),
            "dwell": float(c["dwell"]),
            "hv": float(c.get("hv", 5000.0)),
            "spot": float(c.get("spot", 5.0)),
            "frameTime": frame_time if frame_time is not None else w * h * float(c["dwell"]),
            "stage": {"x": float(c["stageX"]), "y": float(c["stageY"]), "wd": float(c["wd"]),
                      "tilt": float(c["tilt"]), "rot": float(c["rot"])},
            "touchAlarm": self.touch_alarms > 0,
            "charging": False,
            "scan": {"frame": self.frames, "progress": 1.0, "tv": False, "frozen": False},
            "detector": c.get("detector"),
            # Not in live read-outs; LabSession drops them unless readout_mode="rich".
            "contrast": float(c["contrast"]),
            "brightness": float(c["brightness"]), "stigX": float(c["stigX"]),
            "stigY": float(c["stigY"]), "srot": float(c["srot"]),
        }

    # -------------------------------------------------------------- judgement
    def _mapping(self) -> tuple[float, float, float, float]:
        """M = R(srot) T(tilt) R(rot): stage displacement -> image content displacement [m]."""
        c = self.controls
        a, b = float(c["srot"]), float(c.get("rot", 0.0))
        ct = math.cos(float(c.get("tilt", 0.0)))
        ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
        # T R(rot) = [[cb, -sb], [ct sb, ct cb]]
        t11, t12, t21, t22 = cb, -sb, ct * sb, ct * cb
        return (ca * t11 - sa * t21, ca * t12 - sa * t22, sa * t11 + ca * t21, sa * t12 + ca * t22)

    def _image_to_world(self, ox, oy):
        m11, m12, m21, m22 = self._mapping()
        det = m11 * m22 - m12 * m21
        c = self.controls
        return (float(c["stageX"]) + (m22 * ox - m12 * oy) / det,
                float(c["stageY"]) + (-m21 * ox + m11 * oy) / det)

    def target_pixel(self) -> tuple[float, float]:
        """Full-frame (1024x768) pixel of the target at the current stage."""
        c = self.controls
        px = self._pixel_m(1024)
        dx, dy = self.target[0] - float(c["stageX"]), self.target[1] - float(c["stageY"])
        m11, m12, m21, m22 = self._mapping()
        ox, oy = m11 * dx + m12 * dy, m21 * dx + m22 * dy
        return 512.0 - ox / px, 384.0 - oy / px

    def judge_locate(self, x: float, y: float, tol: float) -> tuple[bool, float, list[str]]:
        err = math.hypot(x - self.target[0], y - self.target[1])
        reasons = []
        if err > tol:
            reasons.append("not_at_target")
        u, v = self.target_pixel()
        if not (0.0 <= u < 1024.0 and 0.0 <= v < 768.0):
            reasons.append("target_not_in_view")
        if 2.0 * self.radius / self._pixel_m(1024) < MIN_TARGET_PX:
            reasons.append("target_too_small")
        df_mm, dsx, dsy = self._misalignment()
        if df_mm * 1e3 > self.optics["sharp_defocus_um"] or math.hypot(dsx, dsy) > self.optics["sharp_stig"]:
            reasons.append("target_not_sharp")
        return (not reasons), err, reasons

    def judge_measure(self, value: float, tol: float) -> tuple[bool, float, list[str]]:
        truth = 2.0 * self.radius  # only particle-size is a measure task with a proxy
        rel = abs(value - truth) / truth
        return rel <= tol, rel, ([] if rel <= tol else ["value_out_of_tolerance"])

    def truth(self) -> dict[str, Any]:
        """Ground truth, for the oracle policy and diagnostics only."""
        return {"x": self.target[0], "y": self.target[1], "diameter": 2.0 * self.radius,
                "focus": self.true_focus, "stigX": self.true_stig[0], "stigY": self.true_stig[1]}


    def final_state(self) -> dict[str, float]:
        """Column state at the end of a trial, for diagnostics."""
        df_mm, dsx, dsy = self._misalignment()
        return {"final_defocus_um": round(df_mm * 1e3, 2), "final_stig_err": round(math.hypot(dsx, dsy), 4)}


def make_env(name: str, task: TaskInfo, rng: np.random.Generator, start: str,
             optics: dict | None = None) -> ProxyEnv:
    if name != "proxy":
        raise ValueError(f"Unknown environment {name!r}; available: proxy")
    return ProxyEnv(task, rng, start=start, optics=optics)
