"""Image checks used before an answer is called verified (owner: Jie). No microscope calls in this file.

There is no absolute number for "sharp": edge energy depends on the pattern. Three comparisons do work:
  * five pictures of one place with edges in both directions give the rest of the blur in um (optics_error);
  * the same place at three values of one control, focus or a stigmator (peak_verdict);
  * different places with the SAME pattern at one focus value (edge_energy, for wires or pillar arrays).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage


# Weakest edge energy that counts as a signal. The weakest real frame has 2.6e-5; a slow brightness ramp has less than 2e-8. Without this
# guard three constant frames were called sharp: energy and noise are both 0 there, and every comparison with 0 went the wrong way.
MIN_EDGE = 1e-7


def edge_energy(frame: np.ndarray, sigma: float = 2.5) -> tuple[float, float, float]:
    """Edge energy along x and along y with the share of pixel noise removed, and that noise share.

    The median over three rows removes the bright and dark flashes of the server, which are exactly one row high.
    """
    a = np.asarray(frame)
    scale = np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0
    a = a.astype(float)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=-1)
    a = ndimage.median_filter(a / scale, size=(3, 1))
    noise = (np.median(np.abs(np.diff(a, 2, axis=1))) / 0.6745) ** 2 / 6 / (8 * np.pi * sigma**4)
    b = ndimage.gaussian_filter(a, sigma)[8:-8, 8:-8]
    gx, gy = (b[1:-1, 2:] - b[1:-1, :-2]) / 2, (b[2:, 1:-1] - b[:-2, 1:-1]) / 2
    return max(0.0, float((gx**2).mean() - noise)), max(0.0, float((gy**2).mean() - noise)), float(noise)


def peak_verdict(below: np.ndarray, centre: np.ndarray, above: np.ndarray) -> tuple[str, int]:
    """Is the middle one of three control values the sharpest? Returns (verdict, number of edge directions judged).

    sharp    every direction that has edges is sharpest in the middle
    blurred  one direction is clearly sharper at another value. With astigmatism the two directions disagree about the focus.
             On edges in one direction only, trying the focus is not enough: in practice track-crack the best focus still gave
             blurred wires. So the stigmators have to be tried too
    flat     the three frames do not differ, so nothing is proven
    """
    e = np.array([edge_energy(f) for f in (below, centre, above)])
    total, judged, flat = e[1, :2].max(), 0, 0
    for k in (0, 1):
        low, mid, high = e[:, k]
        if max(low, mid, high) < max(MIN_EDGE, 0.05 * total, 2 * e[1, 2]):
            continue                                             # no edges in this direction
        judged += 1
        if max(low, high) > 1.04 * mid:
            return "blurred", judged
        flat += min(low, high) > 0.97 * mid
    return ("flat" if not judged or flat == judged else "sharp"), judged


BLUR_PER_UM = 0.0054                        # blur radius per distance from focus, sandbox focus series of 15 December
SHARP, DEFOCUS, ASTIGMATISM, EXPOSURE, CHANGED, NO_SIGNAL, UNKNOWN, CHARGING = (
    "sharp", "defocus", "astigmatism", "exposure", "changed", "no_signal", "unknown", "charging")


@dataclass(frozen=True)
class Optics:
    """What is left to correct, as distances from focus [um], and the blur radius that this gives."""

    focus_um: float = math.nan
    split_um: float = math.nan              # half the distance between the foci of the two edge directions
    cross_um: float = math.nan              # the part of the astigmatism that these two directions do not show as a split
    blur_um: float = math.inf               # infinite: not calculated, see why
    directions: int = 2                     # 2: everything was measured. 1: the split is unknown. 0: no edges, nothing is known
    why: str = ""                           # when blur_um is infinite: the diagnosis
    side: int = 0                           # far out of focus: +1 or -1, where the focus lies
    retry: float = 1.0                      # not 1: the stigmator trial was too small or too large to tell anything, repeat it this much larger


def exposed(frame: np.ndarray, most: float = 0.6) -> bool:
    """False when most pixels sit at one end of the range: then neither sharpness nor the absence of a defect can be judged."""
    a = np.asarray(frame)
    top = np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0
    return max(float((a <= 0.003 * top).mean()), float((a >= 0.997 * top).mean())) <= most


def charged(frame: np.ndarray, readouts: dict) -> bool:
    """Has charge made this picture useless? Either it is nearly all white, or the server reports charging and the contrast is washed out.

    The flag alone is not enough to give up, and no flag does not prove that all is well. In our sandbox pictures of the metalens it was
    set in three; two were 84 and 100 % white and one was grey with a range of less than 0.3."""
    a = np.asarray(frame)
    a = a / (np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0)
    low, high = np.percentile(a, (1, 99))
    return float((a >= 0.997).mean()) > 0.6 or (bool(readouts.get("charging")) and float(high - low) < 0.3)


def signal(frame: np.ndarray) -> tuple[bool, str]:
    """Is there enough to align on: not dark, not white, and edges well above the noise? A coated specimen can lose its charge and be black."""
    a = np.asarray(frame)
    a = a / (np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0)
    black, white = float((a <= 0.003).mean()), float((a >= 0.997).mean())
    e = _energies([frame], 0.0, 4.5 * a.shape[1] / 1024)[0]
    edges = float(e[:2].max() / max(e[2], MIN_EDGE))
    why = "dark" if black > 0.4 else "white" if white > 0.2 else "featureless" if edges < 10 else ""
    return not why, f"{why or 'good'} (black {100 * black:.0f} %, white {100 * white:.0f} %, edges {edges:.0f} x noise)"


def charge_drift_um(readouts: dict) -> float:
    """How far charge shifts the whole picture, as the server writes it in the status text of the stage. 0 when it says nothing."""
    text = str((readouts.get("panel") or {}).get("stageMeta", ""))
    m = re.search(r"charge drift\s*([0-9.]+(?:e[-+]?[0-9]+)?)\s*(nm|[uµμ]m|mm)", text, re.IGNORECASE)
    return float(m[1]) * {"n": 1e-3, "m": 1e3}.get(m[2][0].lower(), 1.0) if m else 0.0


def _gradients(frame: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray, float]:
    a = np.asarray(frame)
    a = ndimage.median_filter(a.astype(float) / (np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0), size=(3, 1))
    noise = (np.median(np.abs(np.diff(a, 2, axis=1))) / 0.6745) ** 2 / 6 / (8 * np.pi * sigma**4)
    b = ndimage.gaussian_filter(a, sigma)[8:-8, 8:-8]
    return (b[1:-1, 2:] - b[1:-1, :-2]) / 2, (b[2:, 1:-1] - b[:-2, 1:-1]) / 2, float(noise)


def pattern_angle(frames: list, sigma: float = 4.5) -> float:
    """Direction [rad, -45 to 45 degrees] across one set of the wires, the other set being perpendicular. The sample may be turned."""
    best = max((_gradients(f, sigma) for f in frames), key=lambda g: float((g[0] ** 2 + g[1] ** 2).mean()))
    w = (best[0] + 1j * best[1]) ** 4
    return float(np.angle((w / np.maximum(np.abs(w), 1e-30) ** 0.5).sum()) / 4)


def _energies(frames: list, angle: float, sigma: float) -> np.ndarray:
    """Rows: frames. Columns: edge energy across the two directions without noise, and the noise."""
    c, s, out = math.cos(angle), math.sin(angle), []
    for f in frames:
        gx, gy, noise = _gradients(f, sigma)
        out.append([max(0.0, float((q**2).mean()) - noise) for q in (c * gx + s * gy, c * gy - s * gx)] + [noise])
    return np.array(out)


def _expected_bend(frame: np.ndarray, angle: float, sigma: float, pixel_um: float, step_um: float) -> float:
    """c of the focus curve in 1/steps^2 that belongs to the fineness of the pattern across `angle`. Fine wires blur sooner."""
    gx, gy, noise = _gradients(frame, sigma)
    c, s = math.cos(angle), math.sin(angle)
    g = c * gx + s * gy
    first = float((g**2).mean()) - noise
    h = c * (g[1:-1, 2:] - g[1:-1, :-2]) / 2 + s * (g[2:, 1:-1] - g[:-2, 1:-1]) / 2
    second = float((h**2).mean()) - 1.5 * noise / sigma**2
    if first <= 0 or second <= 0:
        return math.nan
    return (BLUR_PER_UM * step_um / (2 * pixel_um)) ** 2 * second / first


MAX_TRIAL_UM = 55.0                         # a stigmator trial that moves the beam further than this is repeated smaller


def _offset(low: float, mid: float, high: float) -> tuple[float, float] | None:
    """Edge energy falls like exp(-c z^2). Returns (distance from the peak in trial steps, c in 1/steps^2), None without a peak."""
    if min(low, mid, high) <= 0:
        return None
    a, b, c = math.log(low), math.log(mid), math.log(high)
    bend = 2 * b - a - c
    return None if bend < 0.02 else ((c - a) / (2 * bend), bend / 2)


def same_pattern(a: np.ndarray, b: np.ndarray) -> float:
    """Do two pictures show the same pattern? 1: yes, about 0: no. Compares the spectra, so the position of the pattern does not matter.

    Edge energy alone cannot tell wires from blotchy noise. Wires gave 0.75 and more here, also blurred and noisy; noise at most 0.4."""
    out = []
    for f in (a, b):
        q = np.asarray(f, float)
        q = ndimage.median_filter(q, size=(3, 1))
        h, w = q.shape
        power = np.abs(np.fft.rfft2((q - q.mean()) * np.outer(np.hanning(h), np.hanning(w))))
        r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None])
        band = (r > 0.015) & (r < 0.12)
        power, ring = ndimage.uniform_filter(power, 3)[band], (r[band] * 200).astype(int)
        mean = np.bincount(ring, power) / np.maximum(np.bincount(ring), 1)
        out.append(power / np.maximum(mean[ring], 1e-30) - 1)    # without the general fall towards fine detail
    return float((out[0] * out[1]).sum() / max(math.sqrt((out[0] ** 2).sum() * (out[1] ** 2).sum()), 1e-30))


def _far_off(e: np.ndarray, use: list) -> Optics:
    """The trial focus values were much better than the setting. Plain defocus: both edge directions want the same side.
    Astigmatism: they want opposite sides, or one is in focus while the other is far away."""
    want = [0 if max(e[1, k], e[2, k]) < 1.04 * e[0, k] else (1 if e[2, k] > e[1, k] else -1) for k in use]
    same = len(set(want)) == 1
    return Optics(directions=len(use), why=DEFOCUS if same and want[0] else ASTIGMATISM, side=want[0] if same else 0)


def optics_error(shots: list, again: np.ndarray, step_um: float, angle: float | None = None, sigma: float = 4.5,
                 pixel_um: float = 0.127e6 / 5000 / 512) -> Optics:
    """shots: the picture at the settings, then with the focus below and above, then (optional) with the stigmators at
    trial_stig(angle, -d) and trial_stig(angle, +d). again: the settings of the first picture once more. step_um: the focus step.

    The two edge directions have their peaks at focus + split and focus - split. How far the stigmators move the beam is not known
    beforehand; the curvature of the focus curve gives the scale. The second picture at the same settings shows whether brightness,
    charging or position changed meanwhile: a slow change is taken out, a large one makes the series worthless."""
    frames = [*shots, again]
    if not all(exposed(f) for f in (shots[0], again)):
        return Optics(directions=0, why=EXPOSURE)
    angle = pattern_angle(frames, sigma) if angle is None else angle
    e = _energies(frames, angle, sigma)
    best = e[:, :2].max()
    use = [k for k in (0, 1) if e[:, k].max() >= max(MIN_EDGE, 0.05 * best, 2 * e[:, 2].max())]
    if not use:
        return Optics(directions=0, why=NO_SIGNAL)
    if same_pattern(shots[0], again) < 0.5:
        # Very blurred wires may be gone in the first picture but clear in a trial; then the trial says what is wrong.
        strong = max(range(1, 3), key=lambda j: e[j, :2].max()) if len(shots) > 2 else 0
        if e[strong, :2].max() < 4 * max(e[0, :2].max(), e[-1, :2].max(), e[:, 2].max()):
            return Optics(directions=0, why=CHANGED)
    n = len(frames) - 1
    for k in use:
        if e[0, k] > 2 * e[0, 2] or e[n, k] > 2 * e[n, 2]:
            ratio = max(e[n, k], MIN_EDGE) / max(e[0, k], MIN_EDGE)
            if not 1 / 1.35 < ratio < 1.35:
                return Optics(directions=0, why=CHANGED)
            e[:, k] *= ratio ** (-np.arange(n + 1) / n)
    if len(shots) < 5:
        return _far_off(e, use)
    z, d, retry = [], [], []
    for k in use:
        q = _offset(e[1, k], e[0, k], e[2, k])
        if q is None or abs(q[0]) > 1.2:                         # too far away: the curve is no longer simple there
            return _far_off(e, use)
        # About 90 um out of focus fine wires show a second, false peak (contrast reversal). It is 8 times as narrow as a real one.
        want = _expected_bend(frames[int(np.argmax(e[:, k]))], angle + k * math.pi / 2, sigma, pixel_um, step_um)
        if not 0.35 < q[1] / want < 2.5:
            return Optics(directions=len(use), why=ASTIGMATISM)
        z.append(q[0] * step_um)
        c = q[1] / step_um**2                                    # per um^2
        # The stigmator trial has to leave a mark, or a missing effect would pass for "no astigmatism".
        low, mid, high = e[3, k], e[0, k], e[4, k]
        if min(low, high) < 0.03 * mid and max(low, high) < 0.2 * mid:
            retry.append(0.35)
            continue
        p = _offset(low, mid, high)
        moved = math.sqrt(p[1] / c) if p is not None else 0.0    # how far the trial moved the beam, as a focus change [um]
        if moved > MAX_TRIAL_UM:                                 # too large: the curve is no longer simple there
            retry.append(step_um / moved)
        elif p is not None and 2 * p[1] >= 0.08 and abs(p[0]) <= 1.5:
            d.append(p[0] * moved)
        elif max(low, high) > 1.3 * mid:
            return Optics(directions=len(use), why=ASTIGMATISM)
        else:
            retry.append(2.5)
    mean, split = (z[0] + z[-1]) / 2, (z[0] - z[-1]) / 2
    # The trial moves the cross part of one direction up and that of the other by the same amount, so both measure the same thing.
    if not d:
        return Optics(mean, split, directions=1, why=UNKNOWN, retry=retry[0])
    cross = max(abs(q) for q in d)
    return Optics(mean, split, cross, BLUR_PER_UM * math.sqrt(mean**2 + split**2 + cross**2), len(z))


def focus_shift(shots: list, step_um: float, angle: float, o: Optics, pixel_um: float, sigma: float = 4.5) -> tuple[float, float, float, float] | None:
    """How much the best focus at another place differs from the one found where o was measured [um]. None: too few edges to tell.
    Also the edge energy at the settings, the bend of the focus curve per um^2, and where these edges are sharpest at align_at [um].

    shots: at the settings, then with the focus below and above. One direction of edges is enough here, because the split is known."""
    e = _energies(shots, angle, sigma)
    out = []
    for k, z in ((0, o.focus_um + o.split_um), (1, o.focus_um - o.split_um)):
        top = int(np.argmax(e[:, k]))
        # Wherever there was a pattern it gave 20 times the noise and more. On bare film 2 to 8 times noise gave false shifts of up to 90 um.
        if e[top, k] < max(MIN_EDGE, 0.05 * e[:, :2].max(), 10 * e[:, 2].max()):
            continue
        want = _expected_bend(shots[top], angle + k * math.pi / 2, sigma, pixel_um, step_um)
        q = _offset(e[1, k], e[0, k], e[2, k])
        if q is not None and abs(q[0]) <= 2.5 and 0.35 < q[1] / want < 2.5:      # the result is measured again, so a wide range will do
            out.append((float(e[top, k]), q[0] * step_um - z, float(e[0, k]), want / step_um**2, z))
        elif top and e[top, k] > 1.2 * e[0, k]:
            out.append((float(e[top, k]), (-1 if top == 1 else 1) * 1.7 * step_um - z, float(e[0, k]), want / step_um**2, z))     # further away than the trial reached
    return max(out)[1:] if out else None                          # the direction with the stronger edges


def edge_strength(frame: np.ndarray, angle: float, pixel_um: float, sigma_um: float = 0.1) -> np.ndarray:
    """Edge energy per um^2 across the two directions, comparable between pictures of one pattern at different magnifications."""
    return _energies([frame], angle, sigma_um / pixel_um)[0, :2] / pixel_um**2


def focus_proven(before: float, after: float, bend: float, z: float, moved: float) -> bool:
    """Did the edge energy change as it should when the focus was moved by this much [um]? At least half of it, in the logarithm.

    These edges are sharpest z away from the right focus, so with astigmatism one direction may well become less sharp."""
    want = bend * (min((z + moved) ** 2, 70.0**2) - z**2)
    got = math.log(max(after, 1e-30) / max(before, 1e-30))
    return got > 0.5 * want - 0.05 if want > 0 else 1.5 * want - 0.05 < got < 0.5 * want + 0.05


def trial_stig(angle: float, size: float) -> tuple[float, float]:
    """Change of (stigX, stigY) that a pattern turned by this angle does not show as a split. Upright wires: stigY alone.

    Assumes that the scan is not rotated (srot = 0) and that stigX acts along the axes of the picture, as in the sandbox model."""
    return -size * math.sin(2 * angle), size * math.cos(2 * angle)


def diagnose(o: Optics | None, max_blur_um: float) -> str:
    """Why is the picture not good enough, or is it?

    sharp        the beam is fine. If nothing was found here, there is nothing here: go to the next region
    defocus      moving the focus is enough: do that
    astigmatism  no focus value helps, the stigmators have to be corrected: calibrate
    exposure     most of the picture is black or white: contrast and brightness first
    charging     the picture is white or washed out by charge: no optical check makes sense before the recovery procedure
    changed      the same settings gave another picture: charging or movement. Try again at another place
    no_signal    no edges at the place of the check, so nothing can be said about the beam: try another place
    unknown      not checked, or edges in one direction only, where defocus and astigmatism look alike: try another place
    """
    if o is None:
        return UNKNOWN
    if o.directions == 0:
        return o.why
    if o.directions == 1:
        return UNKNOWN
    if math.isinf(o.blur_um):
        return o.why
    if BLUR_PER_UM * math.hypot(o.split_um, o.cross_um) > max_blur_um:
        return ASTIGMATISM
    return DEFOCUS if o.blur_um > max_blur_um else SHARP
