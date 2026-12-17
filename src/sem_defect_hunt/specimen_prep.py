"""Specimen preparation before column alignment (v2.2): exposure, charging guard, structure finder.

Why: the live sandbox specimen atlas (report/alignment/sandbox/README.md, section 6) showed that
11 of 12 specimens charge at 10,000x and that on three of them the stage centre carries no
structure at all. No focus metric can work on a saturated or empty field, so these two checks run
before the alignment itself.

* `expose`: brightness / contrast feedback on the current scan (the built-in autoCB is disabled in
  scored runs).
* `charging_guard`: coat the specimen (vent, Au, pump, beam on) only when charging actually spoils
  the image - the field stays saturated after exposure correction, or charging streaks change
  between two frames. A coat costs about 8 requests (about 3.5 s of wall time; the 10.5 s of engine
  time is not charged), so it is not done on a mere `charging` read-out (on for 11 of 12 specimens,
  most of them still alignable). v2.2.1: after a remedy the streaks are measured again. Order of
  remedies, per the team's rule: coat, then low vacuum.
* `streak_check`: is a frame spoiled by charging streaks? Used by v2.2.1 before reporting "ready".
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
from .kinematics import pixel_to_stage_delta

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


GUN_KEYS = ("gtX", "gtY", "gsX", "gsY")


def align_gun(live, *, min_transmission: float = 0.95, step: float = 0.3, log: PrepLog | None = None) -> dict:
    """Source tilt / shift alignment on the `gunTransmission` read-out: no images, about 12 writes.

    The practice runs start with the gun misaligned (`autoSource` locked): on try-hunt-track-short the
    transmission was 0.036 and the probe current 1.2 pA at spot 7, and every frame was noise. Measured
    there, the transmission is exactly Gaussian and separable, T = exp(-sum k (x - x*)^2) over gtX,
    gtY (k = 16.7) and gsX, gsY (k = 10): 0.1 off the optimum gives 0.846 and 0.905. So for each axis
    the vertex of the parabola in log T through three settings is that axis's optimum, whatever the
    other axes and k are: one round of 3 writes per axis. 0.036 -> 1.000, current 1.2 -> 32.7 pA. Skipped (one read-out, no
    write) when T is already >= `min_transmission` (sandbox sessions: 1.0).
    """
    call = getattr(live, "_call", lambda fn: fn())  # LiveAlignmentSession retries busy / timed-out requests

    def transmission() -> float:
        return float(call(live.session.readouts).get("gunTransmission", 1.0))

    t = transmission()
    out = {"step": "align_gun", "T0": t, "writes": 0}
    if t >= min_transmission:
        out.update(skipped=True, T=t)
        if log is not None:
            log.add(**out)
        return out
    c = live.get()
    for key in GUN_KEYS:
        x0 = float(c[key])
        pts = {x0: t}
        for x in (x0 - step, x0 + step):
            x = float(np.clip(x, -1.0, 1.0))
            if x not in pts:
                live.set(**{key: x})
                out["writes"] += 1
                pts[x] = transmission()
        if len(pts) == 3 and min(pts.values()) > 0:
            (a, ya), (b, yb), (cc, yc) = sorted((x, np.log(y)) for x, y in pts.items())
            den = (b - a) * (yb - yc) - (b - cc) * (yb - ya)
            if den < 0 or den > 0:
                v = float(np.clip(b - 0.5 * ((b - a) ** 2 * (yb - yc) - (b - cc) ** 2 * (yb - ya)) / den, -1, 1))
                if all(abs(v - x) > 1e-6 for x in pts):
                    live.set(**{key: v})
                    out["writes"] += 1
                    pts[v] = transmission()
        best = max(pts, key=pts.get)
        if best != next(iter(reversed(pts))):  # the instrument is not at the best setting yet
            live.set(**{key: best})
            out["writes"] += 1
        t = pts[best]
        out[key] = best
    out["T"] = t
    if log is not None:
        log.add(**out)
    return out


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


def _req(live, fn, *args, **kwargs):
    """A raw session request through `LiveAlignmentSession._call` when there is one (it retries HTTP 429 /
    503 and transport errors). Sandbox pic: a 503 "server busy" on a chamber action escaped un-retried
    and the guard fell back to low vacuum on a specimen that was already coated."""
    call = getattr(live, "_call", None)
    return call(fn, *args, **kwargs) if call else fn(*args, **kwargs)


def _wait_until(live, cond, limit_s: float, step_s: float = 0.25, first_s: float | None = None) -> float:
    """Wait until `cond(readouts)`; the first wait is `first_s` (the known duration) so that a vent
    or pump-down costs one request instead of one per 0.25 s: the scored runs probably charge wall
    time, about 0.4 s per request."""
    t0 = float(_req(live, live.session.readouts)["t"])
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
    _req(live, live.session.act, "vent")
    t["vent_s"] = _wait_until(live, lambda r: r.get("vacuum") == "vented", 120.0, first_s=VENT_S)
    try:
        live.set(coat=material)
        t["coat_s"] = _wait_until(live, lambda r: r.get("coat") == material, 30.0)
    except Exception:
        # Refused (locked in the task): restore vacuum and beam before reporting it.
        restore_column(live)
        raise
    t.update(restore_column(live))
    return t


def restore_column(live) -> dict:
    """Pump (unless in vacuum) and switch the beam on (unless on): the end of a coat cycle, and the
    clean-up after a coat that failed half-way."""
    t = {}
    rd = _req(live, live.session.readouts)
    if rd.get("vacuum") not in (None, "vac"):
        _req(live, live.session.act, "pump")
        t["pump_s"] = _wait_until(live, lambda r: r.get("vacuum") == "vac", 120.0, first_s=PUMP_S)
    if rd.get("beam") is not True or t:
        _req(live, live.session.act, "beamOn")
        t["beam_s"] = _wait_until(live, lambda r: bool(r.get("beam")), 30.0)
    live._dirty = live._scan_dirty = True  # the image is rebuilt after the beam comes back
    return t


def low_vacuum(live, pres_pa: float = 60.0, detector: str | None = "lvd") -> dict:
    """Low vacuum (gas neutralises the surface charge), with the low-vacuum detector by default."""
    controls: dict[str, Any] = {"lowVac": True, "pres": pres_pa}
    if detector:
        controls["detector"] = detector
    live.set(**controls)
    # Wait for the pressure, not only the flag: practice cone-angle, frames right after the switch
    # still showed charging streaks; the chamber reads `pressure` (60.0 Pa once settled).
    t = _wait_until(live, lambda r: bool(r.get("lowVac", True))
                    and float(r.get("pressure", pres_pa)) >= 0.9 * pres_pa, 60.0, step_s=0.5)
    return {"pres_pa": pres_pa, "detector": detector, "settle_s": t}


def streak_rows(img: np.ndarray, k: float = 6.0, min_step: float = 0.04) -> np.ndarray:
    """Rows that stand out as bright lines: per-row 75th percentile of the frame scaled to its 1-99 %
    range, minus a 9-row running median; a flagged row exceeds it by k robust sigmas and `min_step`."""
    a = np.asarray(img, dtype=float)
    if a.ndim != 2 or a.shape[0] < 16:
        return np.zeros(a.shape[:1], dtype=bool)
    lo, hi = np.percentile(a, [1, 99])
    a = (a - lo) / max(hi - lo, 1e-9)
    r = np.percentile(a, 75, axis=1)
    d = r - ndi.median_filter(r, size=9, mode="nearest")
    mad = float(np.median(np.abs(d - np.median(d)))) + 1e-6
    return (d > k * 1.4826 * mad) & (d > min_step)


def streak_fraction(img: np.ndarray, img2: np.ndarray | None = None) -> float:
    """Fraction of rows that are charging streaks (practice runs: line streaks on asic, soimems and
    metalens that the clipped-pixel test misses).

    One frame: the fraction of bright-line rows. Periodic horizontal structure also counts (sandbox
    mems at 500x: 0.11 in both frames of a pair). With a second frame at the same settings, only rows
    that change between the frames count (half the symmetric difference), so structure drops out and
    the random streaks of charging remain.
    """
    m1 = streak_rows(img)
    if img2 is None:
        return float(np.mean(m1)) if m1.size else 0.0
    m2 = streak_rows(img2)
    if m1.shape != m2.shape or not m1.size:
        return 0.0
    return float(np.mean(m1 ^ m2)) / 2.0


def streak_check(live, img: np.ndarray, *, screen: float = 0.10, limit: float = 0.06,
                 charging: Any = None) -> dict:
    """Is `img` spoiled by charging streaks? Free unless more than `screen` of its rows are bright lines
    and the instrument does not report `charging: False`; then one more frame at the same settings
    decides (rows that change between the two frames, as in `charging_guard`).

    Practice cone-angle re-test: after the switch to low vacuum the streaks stayed (19 to 29 % of the
    rows) and v2.2 reported "ready" on frames of pure streaks."""
    rows = streak_fraction(img)
    out: dict[str, Any] = {"line_rows": rows, "streaks": 0.0, "streaky": False}
    if rows <= screen:
        return out
    if charging is None:
        charging = _req(live, live.session.readouts).get("charging")
    if charging is False:
        return out
    streaks = streak_fraction(img, live.acquire()[0])
    out.update(streaks=streaks, streaky=bool(streaks > limit), frames=1)
    return out


def apply_remedy(live, remedy: str = "coat", lowvac_detector: str | None = "lvd",
                 log: PrepLog | None = None) -> str:
    """Coat (vent, Au, pump, beam on); if coating is locked (`remedy="lowvac"`) or refused, low vacuum.
    Returns 'coated', 'low_vacuum' or 'failed'. Ends with an exposure correction."""
    log = log or PrepLog()
    if remedy == "coat":
        try:
            log.add(step="coat", **coat(live))
            expose(live, log=log)
            return "coated"
        except Exception as exc:
            log.add(step="coat", error=f"{type(exc).__name__}: {exc}")
            # An error is not a refusal: the coat may have gone through (sandbox pic: 503 after the
            # coat, then low vacuum on a coated specimen and a hold). Finish the cycle in that case.
            try:
                coated = _req(live, live.session.readouts).get("coat") not in (None, "none")
                log.add(step="restore_column", coated=coated, **restore_column(live))
            except Exception as exc3:
                log.add(step="restore_column", error=f"{type(exc3).__name__}: {exc3}")
                return "failed"
            if coated:
                expose(live, log=log)
                return "coated"
            # refused: the next remedy in the team's order is low vacuum
    try:
        log.add(step="low_vacuum", **low_vacuum(live, detector=lowvac_detector))
    except Exception as exc2:
        log.add(step="low_vacuum", error=f"{type(exc2).__name__}: {exc2}")
        return "failed"
    expose(live, log=log)
    return "low_vacuum"


def charging_guard(live, *, sat_limit: float = 0.20, drift_limit_px: float | None = None, remedy: str = "coat",
                   lowvac_detector: str | None = "lvd", streak_screen: float | None = 0.10,
                   streak_limit: float = 0.06, log: PrepLog | None = None) -> str:
    """Coat when charging spoils the image. Returns 'not_needed', 'coated', 'low_vacuum' or 'failed'.

    Spoiled = more than `sat_limit` of the field clipped white (or black) even after exposure
    correction. One frame decides when it is not clipped (the usual case); the exposure loop runs
    only to confirm a clipped frame, because every frame costs about 1.3 s of wall time (3 requests).
    `drift_limit_px` (off by default) adds a drift test between two consecutive frames; live, the
    drift between them was 0.4 px even on charging cpu, so it does not decide anything.
    `remedy="lowvac"` skips the coat (coating locked, e.g. the cone-angle task); a refused coat
    also falls back to low vacuum. Beam voltage and spot are never changed here.

    Charging streaks also spoil a frame (practice cone-angle, metalens: line streaks over the whole
    frame, 0 % clipped, and the focus search ran to the end of its range). When more than
    `streak_screen` of the rows are bright lines, a second frame decides: rows that change between
    the two frames are streaks, fixed rows are structure (sandbox mems at 500x: 0.11 in one frame, 0.00
    across two). Spoiled above `streak_limit`. Measured across two frames: metalens 0.07 to 0.17,
    soimems 0 to 0.09, cpu 0.12 (charging), clean frames 0.00. `streak_screen=None` turns this off.
    """
    log = log or PrepLog()
    rd = _req(live, live.session.readouts)
    if rd.get("coat") not in (None, "none"):
        log.add(step="charging_guard", decision="already coated")
        return "not_needed"
    if rd.get("lowVac") is True:
        log.add(step="charging_guard", decision="already in low vacuum")
        return "not_needed"
    img, _ = live.acquire()
    q = quality(img)
    if max(q.high_clip, q.low_clip) > sat_limit:  # clipped: is it the exposure or the specimen?
        img, q = expose(live, log=log)
    drift = (0.0, 0.0)
    if drift_limit_px is not None:
        drift = _shift_px(img, live.acquire()[0])
    rows = streak_fraction(img)
    streaks = 0.0
    if streak_screen is not None and rows > streak_screen and rd.get("charging") is not False:
        streaks = streak_fraction(img, live.acquire()[0])
    spoiled = (max(q.high_clip, q.low_clip) > sat_limit
               or (drift_limit_px is not None and np.hypot(*drift) > drift_limit_px)
               or streaks > streak_limit)
    log.add(step="charging_guard", charging=rd.get("charging"), high_clip=q.high_clip, low_clip=q.low_clip,
            drift_px=drift, line_rows=rows, streaks=streaks, spoiled=bool(spoiled))
    if not spoiled:
        return "not_needed"
    out = apply_remedy(live, remedy, lowvac_detector, log=log)
    if streaks > streak_limit and out != "failed":
        # v2.2.1: did the remedy stop the streaks? (practice cone-angle: low vacuum did not)
        img2, _ = live.acquire()
        after = streak_fraction(img2, live.acquire()[0])
        log.add(step="remedy_check", remedy=out, streaks_after=after, worked=bool(after <= streak_limit))
    return out


def _shift_px(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    a, b = a.astype(float), b.astype(float)
    w = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    r = np.fft.fft2((a - a.mean()) * w) * np.conj(np.fft.fft2((b - b.mean()) * w))
    c = np.fft.fftshift(np.abs(np.fft.ifft2(r / np.maximum(np.abs(r), 1e-12))))
    ky, kx = np.unravel_index(int(np.argmax(c)), c.shape)
    return float(-(kx - c.shape[1] // 2)), float(-(ky - c.shape[0] // 2))


def align_aperture(live, *, wobble_m: float, step: float = 0.1, min_shift_px: float = 1.5, max_steps: int = 2,
                   log: PrepLog | None = None) -> dict:
    """Objective-aperture alignment on the image shift of a focus wobble (8 to 10 frames).

    A misaligned aperture makes the image move when the focus changes, so frames of a focus search show
    different parts of the specimen. Practice cone-angle: between WD - 90 um and WD - 1 mm at 2000x a
    different part of the field came into view, and the search ended at the window edge. Sandbox
    metalens at 2000x, focus F* -+ 150 um: 5 px of shift at the start aperture, 24 px with apY + 0.1.

    The shift s between the frames at F - wobble and F + wobble is linear in (apX, apY): s = s0 + J d.
    Three wobbles (start, apX + step, apY + step) give J; the aperture moves by d = -J^-1 s, and each
    move is kept only if the shift fell (at most `max_steps` moves, 2 frames each). Skipped when
    |s0| < `min_shift_px` (one wobble, 2 frames).
    The focus is restored at the end.
    """
    c = live.get()
    f0, ax0, ay0 = float(c["focus"]), float(c.get("apX", 0.0)), float(c.get("apY", 0.0))
    out: dict[str, Any] = {"step": "align_aperture", "apX0": ax0, "apY0": ay0, "frames": 0}

    def wobble(ax: float, ay: float) -> np.ndarray:
        live.set(apX=ax, apY=ay, focus=f0 - wobble_m)
        a, _ = live.acquire()
        live.set(focus=f0 + wobble_m)
        b, _ = live.acquire()
        out["frames"] += 2
        return np.array(_shift_px(a, b))

    s0 = wobble(ax0, ay0)
    out["shift0_px"] = s0.tolist()
    best = (float(np.hypot(*s0)), ax0, ay0)
    if best[0] >= min_shift_px:
        sx, sy = wobble(ax0 + step, ay0), wobble(ax0, ay0 + step)
        jac = np.column_stack([(sx - s0) / step, (sy - s0) / step])
        if abs(np.linalg.det(jac)) > 1e-6:
            s_cur, ax_cur, ay_cur = s0, ax0, ay0
            for k in range(max_steps):  # Newton steps with the same J (integer-pixel shifts limit one step)
                d = -np.linalg.solve(jac, s_cur)
                ax1, ay1 = float(np.clip(ax_cur + d[0], -1, 1)), float(np.clip(ay_cur + d[1], -1, 1))
                s1 = wobble(ax1, ay1)
                out[f"shift{k + 1}_px"] = s1.tolist()
                if float(np.hypot(*s1)) >= best[0]:
                    break
                best = (float(np.hypot(*s1)), ax1, ay1)
                s_cur, ax_cur, ay_cur = s1, ax1, ay1
                if best[0] < min_shift_px:
                    break
        else:
            out["error"] = "singular response"
    else:
        out["skipped"] = True
    live.set(apX=best[1], apY=best[2], focus=f0)
    out.update(apX=best[1], apY=best[2], shift_px=best[0])
    if log is not None:
        log.add(**out)
    return out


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

    Stage kinematics: `kinematics.pixel_to_stage_delta` with the scan rotation plus the stage
    rotation (srot + rot). Without rotation a feature at pixel (u, v) of a W x H frame is centred by
    stageX += -(u - W/2) * pixel and stageY += -(v - H/2) * pixel (sandbox). The practice runs start
    rotated (gap-particle: srot 0.45 + rot 4.89 rad), and the unrotated move went about 250 um
    away from the chosen patch.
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
    ic, jc = int(round(cy)), int(round(cx))
    move = {"dx_um": 0.0, "dy_um": 0.0, "centre_texture": centre, "best_texture": best,
            "patch_ratio": float(ratio[ic, jc])}
    if best > min_gain * max(centre, 1e-12):
        move["patch_ratio"] = float(ratio[k])
        block = img.shape[1] // tm.shape[1]
        u, v = (k[1] + 0.5) * block, (k[0] + 0.5) * block
        rot = float(c0.get("srot", 0.0)) + float(c0.get("rot", 0.0))
        dx, dy = pixel_to_stage_delta(u, v, survey_mag, srot_rad=rot, image_width=img.shape[1],
                                      image_height=img.shape[0])
        sx = float(np.clip(float(c0["stageX"]) + dx, -STAGE_LIMIT_M, STAGE_LIMIT_M))
        sy = float(np.clip(float(c0["stageY"]) + dy, -STAGE_LIMIT_M, STAGE_LIMIT_M))
        live.set(stageX=sx, stageY=sy)
        move.update(dx_um=(sx - float(c0["stageX"])) * 1e6, dy_um=(sy - float(c0["stageY"])) * 1e6)
    live.set(mag=mag0)
    log.add(step="find_structure", survey_mag=survey_mag, **move)
    return move
