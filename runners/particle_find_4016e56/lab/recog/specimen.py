"""Which specimen is in view (the particle hunts say "specimen: varies").

From one levelled overview at about 100x, taken at stage (0, 0):

* metalens: the lens disc is found (lens.find_lens) and no stored layout fits;
* mems, asic, soimems: the edge map of the frame is compared with stored edge maps of our own overviews
  (request 01, hunt settings, both detectors). The layout lies at the same stage coordinates for every
  seed, so only a small displacement is searched.

The stored maps are in data/specimen_refs.npz (8 um per pixel, built by fable/work/build_specimen_refs.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .core import as_float, destreak, native_step
from .square import remove_row_offsets

REF_PIXEL_M = 8.0e-6
REF_FILE = Path(__file__).resolve().parent / "data" / "specimen_refs.npz"
_cache: dict = {}


def edge_map(frame: np.ndarray, pixel_m: float, out_pixel_m: float = REF_PIXEL_M) -> np.ndarray:
    """Edge strength of the frame at ``out_pixel_m`` per pixel: gradient of the smoothed frame, limited at
    its 99th percentile so that one strong edge does not decide, in units of that percentile."""
    a = as_float(frame)
    a = remove_row_offsets(destreak(a, native_step(a)))
    g = ndi.gaussian_filter(a, max(1.0, 0.75 * out_pixel_m / pixel_m))
    z = pixel_m / out_pixel_m
    g = ndi.zoom(g, z, order=1) if abs(z - 1.0) > 1e-6 else g
    e = np.hypot(ndi.sobel(g, axis=0), ndi.sobel(g, axis=1))
    top = float(np.percentile(e, 99.0)) + 1e-9
    return np.clip(e / top, 0.0, 1.0).astype(np.float32)


def _ncc_peak(a: np.ndarray, b: np.ndarray, max_shift: int) -> tuple[float, int, int]:
    """Largest normalised cross-correlation of two maps of equal shape over displacements up to
    ``max_shift`` pixels (circular; the maps are mostly empty at their borders), and the displacement."""
    a = a - a.mean()
    b = b - b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum())) + 1e-12
    c = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape) / den
    c = np.fft.fftshift(c)
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    w = c[cy - max_shift: cy + max_shift + 1, cx - max_shift: cx + max_shift + 1]
    iy, ix = np.unravel_index(int(np.argmax(w)), w.shape)
    return float(w[iy, ix]), int(ix - max_shift), int(iy - max_shift)


def load_refs(path: Path | str | None = None) -> dict[str, np.ndarray]:
    p = Path(path) if path else REF_FILE
    if p not in _cache:
        with np.load(p) as z:
            _cache[p] = {k: z[k].astype(np.float32) for k in z.files}
    return _cache[p]


def identify_specimen(frame: np.ndarray, pixel_m: float, refs: dict[str, np.ndarray] | None = None,
                      max_shift_m: float = 120e-6) -> tuple[str, float, dict]:
    """(name, confidence, info) with name "mems", "asic", "soimems", "metalens" or "unknown".

    ``frame``: levelled overview (scan rotation = -stage rotation, tilt 0) at stage (0, 0), 80x to 200x.
    confidence in [0, 1]: for a stored layout it grows with the best correlation and with its lead over
    the second specimen; below 0.3 the name is "unknown" (use no mask then).
    info: scores (best correlation per specimen), shift_um (displacement of the frame against the stored
    map), lens (u, v, radius in pixels, or None).
    """
    from .lens import find_lens

    refs = load_refs() if refs is None else refs
    e = edge_map(frame, pixel_m)
    scores: dict[str, float] = {}
    shifts: dict[str, tuple[float, float]] = {}
    for key, ref in refs.items():
        name = key.split("__")[0]
        # common field of view about the centre of both maps
        h, w = min(e.shape[0], ref.shape[0]), min(e.shape[1], ref.shape[1])
        def crop(m):
            y0, x0 = (m.shape[0] - h) // 2, (m.shape[1] - w) // 2
            return m[y0:y0 + h, x0:x0 + w]
        s, dx, dy = _ncc_peak(crop(e), crop(ref), int(round(max_shift_m / REF_PIXEL_M)))
        if s > scores.get(name, -1.0):
            scores[name] = s
            shifts[name] = (dx * REF_PIXEL_M * 1e6, dy * REF_PIXEL_M * 1e6)
    lens = find_lens(frame, pixel_m)
    order = sorted(scores, key=lambda k: -scores[k])
    best = order[0] if order else None
    s1 = scores[best] if best else 0.0
    s2 = scores[order[1]] if len(order) > 1 else 0.0
    info = {"scores": scores, "shift_um": shifts.get(best), "lens": lens}
    conf = float(np.clip((s1 - 0.15) / 0.35, 0.0, 1.0) * np.clip((s1 - s2) / 0.15, 0.0, 1.0))
    if lens is not None and conf < 0.5:
        return "metalens", 0.9 if s1 < 0.3 else 0.6, info
    if conf < 0.3:
        return "unknown", conf, info
    return best, conf, info
