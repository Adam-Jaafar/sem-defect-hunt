"""Specimen preparation before column alignment (v2.2): exposure, charging guard, structure finder.

Why: the live sandbox specimen atlas (report/alignment/sandbox/README.md, section 6) showed that
11 of 12 specimens charge at 10,000x and that on three of them the stage centre carries no
structure at all. No focus metric can work on a saturated or empty field, so these two checks run
before the alignment itself.

* `expose`: brightness / contrast feedback on the current scan (the built-in autoCB is disabled in
  scored runs).
* `charging_guard`: coat the specimen (vent, Au, pump, beam on) only when charging actually spoils
  the image - the field stays saturated after exposure correction, or the image drifts. Coating
  costs about 10.5 s of simulated time, i.e. about 3.4 % of the score under exp(-t / 300 s), so it
  is not done on a mere `charging` read-out (which is on for 11 of 12 specimens, most of them
  still alignable). Order of remedies, per the team's rule: coat, then low vacuum, then a smaller
  spot, then lower kV.
* `find_structure`: survey at low magnification, pick the nearest block with real texture and
  centre it with the stage, so that the alignment has something to work on.

All functions take a `LiveAlignmentSession`-like object (`set`, `acquire`, `get`, `wait`, and
`.session.act` / `.session.readouts`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .image_control import Settings, _expose, quality

STAGE_LIMIT_M = 600e-6
COAT_MATERIAL = "au"


@dataclass
class PrepLog:
    steps: list[dict] = field(default_factory=list)

    def add(self, **kw: Any) -> None:
        self.steps.append(kw)


def _settings(live) -> Settings:
    c = live.get()
    return Settings(focus_m=float(c["focus"]), brightness=float(c["brightness"]), contrast=float(c["contrast"]),
                    stig_x=float(c["stigX"]), stig_y=float(c["stigY"]))


def expose(live, max_steps: int = 4, log: PrepLog | None = None) -> tuple[np.ndarray, Any]:
    """Brightness / contrast feedback until the exposure is usable or `max_steps` frames are used."""
    img, _ = live.acquire()
    q = quality(img)
    for _ in range(max_steps):
        if q.usable_exposure:
            break
        s = _settings(live)
        n = _expose(s, q)
        if (n.brightness, n.contrast) == (s.brightness, s.contrast):
            break
        live.set(brightness=n.brightness, contrast=n.contrast)
        img, _ = live.acquire()
        q = quality(img)
    if log:
        log.add(step="expose", median=q.median, high_clip=q.high_clip, low_clip=q.low_clip, usable=q.usable_exposure)
    return img, q


VENT_S, PUMP_S = 3.0, 7.0  # sandbox durations (scripts/sandbox_coat_timing.py)


def _wait_until(live, cond, limit_s: float, step_s: float = 0.25, first_s: float | None = None) -> float:
    """Wait until `cond(readouts)`; the first wait is `first_s` (the known duration) so that a vent
    or pump-down costs one request instead of one per 0.25 s: the scored runs probably charge wall
    time, about 0.4 s per request."""
    t0 = float(live.session.readouts()["t"])
    step = first_s if first_s else step_s
    while True:
        w = live.wait(step)
        step = step_s
        t = float(w["readouts"]["t"])
        if cond(w["readouts"]) or t - t0 > limit_s:
            return t - t0


def coat(live, material: str = COAT_MATERIAL) -> dict:
    """Vent, sputter-coat with the sample loaded, pump, beam on (sandbox: 10.5 s in 4 writes)."""
    t = {}
    live.session.act("vent")
    t["vent_s"] = _wait_until(live, lambda r: r.get("vacuum") == "vented", 120.0, first_s=VENT_S)
    try:
        live.set(coat=material)
        t["coat_s"] = _wait_until(live, lambda r: r.get("coat") == material, 30.0)
    except Exception:
        # Refused (locked in the task): restore vacuum and beam before reporting it.
        live.session.act("pump")
        _wait_until(live, lambda r: r.get("vacuum") == "vac", 120.0, first_s=PUMP_S)
        live.session.act("beamOn")
        _wait_until(live, lambda r: bool(r.get("beam")), 30.0)
        live._dirty = live._scan_dirty = True
        raise
    live.session.act("pump")
    t["pump_s"] = _wait_until(live, lambda r: r.get("vacuum") == "vac", 120.0, first_s=PUMP_S)
    live.session.act("beamOn")
    t["beam_s"] = _wait_until(live, lambda r: bool(r.get("beam")), 30.0)
    live._dirty = live._scan_dirty = True  # the image is rebuilt after the beam comes back
    return t


def low_vacuum(live, pres_pa: float = 60.0, detector: str | None = "lvd") -> dict:
    """Low vacuum (gas neutralises the surface charge), with the low-vacuum detector by default."""
    controls: dict[str, Any] = {"lowVac": True, "pres": pres_pa}
    if detector:
        controls["detector"] = detector
    live.set(**controls)
    t = _wait_until(live, lambda r: bool(r.get("lowVac", True)), 60.0, step_s=0.5)
    return {"pres_pa": pres_pa, "detector": detector, "settle_s": t}


def charging_guard(live, *, sat_limit: float = 0.20, drift_limit_px: float | None = None, remedy: str = "coat",
                   lowvac_detector: str | None = "lvd", log: PrepLog | None = None) -> str:
    """Coat when charging spoils the image. Returns 'not_needed', 'coated', 'low_vacuum' or 'failed'.

    Spoiled = more than `sat_limit` of the field clipped white (or black) even after exposure
    correction. One frame decides when it is not clipped (the usual case); the exposure loop runs
    only to confirm a clipped frame, because every frame costs about 1.3 s of wall time (3 requests).
    `drift_limit_px` (off by default) adds a drift test between two consecutive frames; live, the
    drift between them was 0.4 px even on charging cpu, so it does not decide anything.
    `remedy="lowvac"` skips the coat (coating locked, e.g. the cone-angle task); a refused coat
    also falls back to low vacuum. Beam voltage and spot are never changed here.
    """
    log = log or PrepLog()
    rd = live.session.readouts()
    if rd.get("coat") not in (None, "none"):
        log.add(step="charging_guard", decision="already coated")
        return "not_needed"
    img, _ = live.acquire()
    q = quality(img)
    if max(q.high_clip, q.low_clip) > sat_limit:  # clipped: is it the exposure or the specimen?
        img, q = expose(live, log=log)
    drift = (0.0, 0.0)
    if drift_limit_px is not None:
        drift = _shift_px(img, live.acquire()[0])
    spoiled = max(q.high_clip, q.low_clip) > sat_limit or (drift_limit_px is not None
                                                           and np.hypot(*drift) > drift_limit_px)
    log.add(step="charging_guard", charging=rd.get("charging"), high_clip=q.high_clip, low_clip=q.low_clip,
            drift_px=drift, spoiled=bool(spoiled))
    if not spoiled:
        return "not_needed"
    if remedy == "coat":
        try:
            log.add(step="coat", **coat(live))
            expose(live, log=log)
            return "coated"
        except Exception as exc:  # refused: the next remedy in the team's order is low vacuum
            log.add(step="coat", error=f"{type(exc).__name__}: {exc}")
    try:
        log.add(step="low_vacuum", **low_vacuum(live, detector=lowvac_detector))
    except Exception as exc2:
        log.add(step="low_vacuum", error=f"{type(exc2).__name__}: {exc2}")
        return "failed"
    expose(live, log=log)
    return "low_vacuum"


def _shift_px(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a, b = a.astype(float), b.astype(float)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    r = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    c = np.fft.fftshift(np.abs(np.fft.ifft2(r / np.maximum(np.abs(r), 1e-12))))
    ky, kx = np.unravel_index(int(np.argmax(c)), c.shape)
    return float(-(kx - c.shape[1] // 2)), float(-(ky - c.shape[0] // 2))


def _blocks(x: np.ndarray, block: int) -> np.ndarray:
    h, w = (x.shape[0] // block) * block, (x.shape[1] // block) * block
    return x[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3))


def texture_map(img: np.ndarray, block: int = 32, isotropy: bool = False) -> np.ndarray:
    """Per-block structure score: gradient energy of the smoothed block over the frame's noise power.

    With `isotropy`, the energy is weighted by 2 sqrt(r) / (1 + r), r = ratio of the block's
    structure-tensor eigenvalues (1 for texture in all directions, 0 for a single straight edge):
    a stigmator error is invisible along a single edge direction (live mems: stig sharpness drop
    33 % against 76-86 % on isotropic fields), so the stigmators need an isotropic patch.
    """
    e, r = block_structure(img, block)
    return e * 2 * np.sqrt(r) / (1 + r) if isotropy else e


def block_structure(img: np.ndarray, block: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Per block: gradient energy over the frame's noise power, and the structure-tensor eigenvalue
    ratio (1 = texture in all directions, 0 = one straight edge)."""
    a = img.astype(float)
    a = (a - np.percentile(a, 1)) / max(np.percentile(a, 99) - np.percentile(a, 1), 1.0)
    noise = np.median(np.abs(np.diff(np.diff(a, axis=0), axis=1))) / 1.349
    s = ndi.gaussian_filter(a, 1.0)
    gx, gy = ndi.sobel(s, 1), ndi.sobel(s, 0)
    xx, yy, xy = _blocks(gx * gx, block), _blocks(gy * gy, block), _blocks(gx * gy, block)
    gap = np.hypot(xx - yy, 2 * xy)
    r = np.maximum(xx + yy - gap, 0) / np.maximum(xx + yy + gap, 1e-16)
    return (xx + yy) / max(noise ** 2, 1e-12), r


def find_structure(live, *, survey_mag: float = 500.0, target_mag: float | None = None,
                   min_gain: float = 3.0, isotropy: bool = True, log: PrepLog | None = None) -> dict:
    """Move the stage so that the best nearby block of a low-magnification survey sits at the
    field centre. Returns the move made (zero if the centre is already among the best).

    Best = most textured (and, with `isotropy`, textured in all directions; see `texture_map`).
    At 500x the focus curve is about 2.4 mm wide, so the survey shows texture even at a start
    several hundred micrometres out of focus. The live probes found the best focus and the
    stigmator optimum the same within 11 um and 0.003 over +-200 um of stage travel, so an
    alignment made on the chosen patch transfers back to the original field.

    Stage kinematics (sandbox, README): a feature at pixel (u, v) of a W x H frame is centred by
    stageX += -(u - W/2) * pixel and stageY += -(v - H/2) * pixel.
    """
    log = log or PrepLog()
    c0 = live.get()
    mag0 = float(c0["mag"]) if target_mag is None else float(target_mag)
    live.set(mag=survey_mag)
    img, rd = expose(live, log=log)
    energy, ratio = block_structure(img)
    tm = energy * 2 * np.sqrt(ratio) / (1 + ratio) if isotropy else energy
    gy, gx = np.indices(tm.shape)
    cy, cx = (tm.shape[0] - 1) / 2, (tm.shape[1] - 1) / 2
    dist = np.hypot(gy - cy, gx - cx) / max(cy, cx)
    centre = float(np.median(tm[int(cy) - 1:int(cy) + 2, int(cx) - 1:int(cx) + 2]))
    score = tm / (1 + 0.5 * dist)  # prefer near blocks, about half the weight at the frame edge
    k = np.unravel_index(int(np.argmax(score)), tm.shape)
    best = float(tm[k])
    pixel = 0.127 / survey_mag / img.shape[1]  # HFW = 127 mm / mag, over the frame width
    ic, jc = int(round(cy)), int(round(cx))
    move = {"dx_um": 0.0, "dy_um": 0.0, "centre_texture": centre, "best_texture": best,
            "patch_ratio": float(ratio[ic, jc])}
    if best > min_gain * max(centre, 1e-12):
        move["patch_ratio"] = float(ratio[k])
        block = img.shape[1] // tm.shape[1]
        u, v = (k[1] + 0.5) * block, (k[0] + 0.5) * block
        dx, dy = -(u - img.shape[1] / 2) * pixel, -(v - img.shape[0] / 2) * pixel
        sx = float(np.clip(float(c0["stageX"]) + dx, -STAGE_LIMIT_M, STAGE_LIMIT_M))
        sy = float(np.clip(float(c0["stageY"]) + dy, -STAGE_LIMIT_M, STAGE_LIMIT_M))
        live.set(stageX=sx, stageY=sy)
        move.update(dx_um=(sx - float(c0["stageX"])) * 1e6, dy_um=(sy - float(c0["stageY"])) * 1e6)
    live.set(mag=mag0)
    log.add(step="find_structure", survey_mag=survey_mag, **move)
    return move
