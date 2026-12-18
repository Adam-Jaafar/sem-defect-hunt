"""Find and verify defects. propose() works on survey frames, verify() on a zoomed frame."""
import math

import cv2
import numpy as np

from .regions import deflash
from .spec import Candidate


def residual(img, defect):
    """Image with the regular pattern removed; the defect is positive."""
    a = cv2.GaussianBlur(deflash(img).astype(np.float32) / 65535.0, (0, 0), 1.0)   # flashes are not defects
    if defect == 'particle':
        return a - np.median(a, axis=1, keepdims=True)
    return np.median(a, axis=1, keepdims=True) - a             # break in horizontal lines: dark where a line should be


def blobs(img, ro, spec, k=6.0, frac=0.4):
    r = residual(img, spec.defect)
    sigma = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
    peak = float(np.percentile(r, 99.99))
    m = (r > max(k * sigma, frac * peak)).astype(np.uint8)
    n, _, st, ce = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area < 3 or x < 3 or y < 3 or x + w > img.shape[1] - 3 or y + h > img.shape[0] - 3:
            continue
        size = (2 * math.sqrt(area / math.pi) if spec.defect == 'particle' else w) * ro['pixel']
        u, v = ce[i]
        strength = float(r[y:y + h, x:x + w].max() / sigma)
        level = float(r[y:y + h, x:x + w].max())
        out.append(dict(level=level, u=u, v=v, size=size, px=max(w, h), compact=area / (w * h) * min(w, h) / max(w, h), snr=strength))
    return out


def to_stage(u, v, ro):
    return ro['stage']['x'] - (u - 512) * ro['pixel'], ro['stage']['y'] - (v - 384) * ro['pixel']


def size_match(size, spec, slack):
    lo, hi = spec.size[0] / slack, spec.size[1] * slack
    if lo <= size <= hi:
        return 1.0
    return math.exp(-3 * abs(math.log(size / (lo if size < lo else hi))))


def lookalikes(b, all_):
    """How many objects of the frame look like b. A defect is rare; a feature that repeats belongs to the design."""
    return sum(abs(math.log(o['size'] / b['size'])) < 0.3 and abs(math.log(o['level'] / b['level'])) < 0.2 for o in all_)


def propose(img, ro, spec, rarity=True):
    """Candidates of a survey frame. Generous on size: a few pixels cannot measure it."""
    out = []
    found = blobs(img, ro, spec)
    for b in found:
        p = 0.6 * size_match(b['size'], spec, 1.8) * min(1.0, b['snr'] / 12)
        if spec.defect == 'particle':
            p *= min(1.0, 0.3 + b['compact'])
        if rarity:
            p /= max(1, lookalikes(b, found) / 8) ** 1.5         # a few dust grains look alike too; a crowd is the pattern
        if p > 0.02:
            out.append(Candidate(*to_stage(b['u'], b['v'], ro), b['size'], p))
    return sorted(out, key=lambda c: -c.p)[:12]


def verify(img, ro, spec):
    """The object nearest the centre of a zoomed frame, with a strict belief. None if nothing is there."""
    frac = 0.6 if spec.defect == 'particle' else 0.4            # cuts a bright particle free from the line it lies on
    near = [b for b in blobs(img, ro, spec, frac=frac) if math.hypot(b['u'] - 512, b['v'] - 384) < 260 and b['px'] >= 10]
    if not near:
        return None
    b = max(near, key=lambda b: b['px'] - 0.1 * math.hypot(b['u'] - 512, b['v'] - 384))
    p = 0.97 * size_match(b['size'], spec, 1.12)
    if spec.defect == 'particle' and b['compact'] < 0.5:
        p *= 0.2
    return Candidate(*to_stage(b['u'], b['v'], ro), b['size'], p, True, f"{b['size'] * 1e6:.1f} um, {b['px']:.0f} px")
