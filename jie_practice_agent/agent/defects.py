"""The defects of the tasks beyond the loose particle, in level BSE frames.

    find(task, img, ro, regions) -> list of Found, best first. Positions are stage positions [m] that centre the defect.

Idea for all of them: remove what is regular (wires, rings, flat gold), then look for what is left, with the sign and shape that the
brief describes. Developed on real frames with defects painted in. The real defects have not been seen yet.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

from .regions import deflash


@dataclass
class Found:
    x: float                 # [m]
    y: float
    size: float              # largest extent, or the side of a square [m]
    snr: float               # peak over the noise of the cleaned frame
    ok: bool                 # shape agrees with the brief
    err: float = 0.          # uncertainty of the size [m]
    zoomed: bool = False     # position from a zoomed frame

    def __post_init__(self):
        self.x, self.y, self.size, self.snr, self.ok = float(self.x), float(self.y), float(self.size), float(self.snr), bool(self.ok)


def norm(img, s=1.0):
    return cv2.GaussianBlur(deflash(img).astype(np.float32) / 65535, (0, 0), s)


def mad(a):
    return 1.4826 * float(np.median(np.abs(a - np.median(a)))) + 1e-6


def clip_box(box, ro, shape, margin=0):
    """Stage box -> pixel box inside the frame, or None when they do not overlap."""
    px, s = ro['pixel'], ro['stage']
    u0, u1 = 512 - (box[2] - s['x']) / px, 512 - (box[0] - s['x']) / px
    v0, v1 = 384 - (box[3] - s['y']) / px, 384 - (box[1] - s['y']) / px
    u0, u1, v0, v1 = max(0, u0 + margin), min(shape[1], u1 - margin), max(0, v0 + margin), min(shape[0], v1 - margin)
    return None if u1 - u0 < 20 or v1 - v0 < 20 else (int(u0), int(v0), int(u1), int(v1))


def stage(u, v, ro):
    return ro['stage']['x'] - (u - 512) * ro['pixel'], ro['stage']['y'] - (v - 384) * ro['pixel']


def components(m, min_px):
    n, lab, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    return [(i, *[int(q) for q in st[i]], ce[i]) for i in range(1, n) if st[i][4] >= min_px], lab


# ---------------------------------------------------------------- crack in a gold pad

def pad_crack(img, ro, _):
    """Thin dark line inside gold: best response of a short line at any angle."""
    a, px = norm(img, .8), ro['pixel']
    g = cv2.GaussianBlur(a, (0, 0), 3)
    lo, hi = np.percentile(g, (5, 97))
    gold = (g > (lo + hi) / 2).astype(np.uint8)
    k = int(8e-6 / px) | 1
    gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))     # a crack must not cut the pad in two
    gold = cv2.morphologyEx(gold, cv2.MORPH_OPEN, np.ones((int(30e-6 / px),) * 2, np.uint8))         # drops the wires
    e = int(2.5e-6 / px) | 1
    inner = cv2.erode(gold, np.ones((e, e), np.uint8), borderValue=1) > 0
    if inner.sum() < 2000:
        return []
    flat = np.where(inner, a, np.median(a[inner])).astype(np.float32)
    flat = cv2.blur(flat, (61, 61)) - flat                                       # dark is positive
    n, best = 25, None
    for t in np.arange(0, 180, 10):
        line = np.zeros((n, n), np.float32)
        c, d = n // 2, np.array([math.cos(math.radians(t)), math.sin(math.radians(t))]) * n
        cv2.line(line, tuple(np.int32(np.round(c - d))), tuple(np.int32(np.round(c + d))), 1, 1)
        r = cv2.filter2D(flat, -1, line / line.sum())
        best = r if best is None else np.maximum(best, r)
    best[~inner] = 0
    q = best[inner]
    s = mad(q)
    z = (best - np.median(q)) / s
    parts, lab = components((z > 6) & inner, 25)
    out = []
    for i, x, y, w, h, k, _c in parts:
        v, u = np.nonzero(lab == i)
        wgt = np.clip(z[v, u], 0, None)
        mean = np.array([np.average(u, weights=wgt), np.average(v, weights=wgt)])
        axis = np.linalg.svd(np.c_[u, v] - mean, full_matrices=False)[2][0]
        along = (np.c_[u, v] - mean) @ axis
        mid = (np.percentile(along, 1) + np.percentile(along, 99)) / 2
        near = np.abs(along - mid) < 4
        if not near.any():
            continue
        cu, cv = np.average(u[near], weights=wgt[near]), np.average(v[near], weights=wgt[near])
        length = (np.percentile(along, 99) - np.percentile(along, 1)) * px
        width = k * px / max(length / px, 1) * px
        out.append(Found(*stage(cu, cv, ro), length, float(z[v, u].max()), length > 3e-6 and length > 2.5 * width))
    return sorted(out, key=lambda f: -f.snr * f.size)


# ---------------------------------------------------------------- wires

def wires(img, ro, box, vertical, sign):
    """Subtract the wire pattern (median along the wires) and scan-line drift, smooth, return a signed residual in sigmas."""
    b = clip_box(box, ro, img.shape, 6)
    if b is None:
        return None
    u0, v0, u1, v1 = b
    a = norm(img, .7)[v0:v1, u0:u1]
    for _ in range(2):
        a = a - np.median(a, axis=1, keepdims=True)
        a = a - np.median(a, axis=0, keepdims=True)
    s, along = max(1.0, .12e-6 / ro['pixel']), max(1.0, .25e-6 / ro['pixel'])
    r = sign * cv2.GaussianBlur(a, (0, 0), sigmaX=s, sigmaY=along if sign < 0 else s)      # a break is as wide as its wire
    return r / mad(r), u0, v0


def wire_defect(img, ro, box, vertical, sign, pitch, lo, hi):
    w = wires(img, ro, box, vertical, sign)
    if w is None:
        return []
    z, u0, v0 = w
    out = []
    # Real break at 1200x: 7.9 to 9.3 in four frames; strongest noise in twelve frames 8.2, 7.7, then 7.0 and less.
    # So weak hits are reported too. The decision to zoom in on them is made in policy.py.
    parts, lab = components(z > 6, 4)
    for i, x, y, w, h, k, _c in parts:
        v, u = np.nonzero(lab == i)
        g = z[v, u]
        across, along = (w, h) if vertical else (h, w)
        across, along = across * ro['pixel'], along * ro['pixel']
        size = max(across, along)
        out.append(Found(*stage(u0 + np.average(u, weights=g), v0 + np.average(v, weights=g), ro), size, float(g.max()),
                         lo < size < hi and across < 1.4 * pitch))
    return sorted(out, key=lambda f: (-f.ok, -f.snr))


def track_crack(img, ro, r):
    """A dark gap in ONE vertical M4 wire. A scratch crosses several wires and is refused by the width across them."""
    return wire_defect(img, ro, r['m4'], True, -1, 1.58e-6, .25e-6, 6e-6)


def track_short(img, ro, r):
    """A bright grain between two horizontal M3 wires."""
    # the real one (17 December) was 1.4 um, and 2.4 um when out of focus; the old limits refused it in every zoomed picture
    return wire_defect(img, ro, r['m3'], False, 1, .73e-6 * 3, .2e-6, 4e-6)


# ---------------------------------------------------------------- particle between the fingers

def gap_particle(img, ro, r):
    """Bright grain below 1 um: what an opening with a window narrower than a finger removes."""
    a, px, out = norm(img, .8), ro['pixel'], []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(1.9e-6 / px) | 1,) * 2)
    top = cv2.GaussianBlur(a - cv2.morphologyEx(a, cv2.MORPH_OPEN, k), (0, 0), 1.0)
    for box in r['combs']:
        b = clip_box(box, ro, img.shape, int(2e-6 / px))
        if b is None:
            continue
        u0, v0, u1, v1 = b
        t = top[v0:v1, u0:u1]
        z = (t - np.median(t)) / mad(t)
        parts, lab = components(z > 8, 4)
        for i, x, y, w, h, n, _c in parts:
            v, u = np.nonzero(lab == i)
            g = z[v, u]
            size = max(w, h) * px
            out.append(Found(*stage(u0 + np.average(u, weights=g), v0 + np.average(v, weights=g), ro), size, float(g.max()),
                             size < 1.6e-6 and max(w, h) < 2.5 * min(w, h)))
    return sorted(out, key=lambda f: (-f.ok, -f.snr))


# ---------------------------------------------------------------- squares on the metalens

def edge_pair(p, i0, i1):
    """Sub-pixel positions where a profile crosses half height near i0 and i1."""
    n = len(p)
    inside = np.median(p[(3 * i0 + i1) // 4:(i0 + 3 * i1) // 4 + 1])
    d = max(4, (i1 - i0) // 3)
    out = []
    for i, step in ((i0, 1), (i1, -1)):
        o = p[max(0, i - d):max(1, i - d // 3)] if step == 1 else p[min(n - 1, i + d // 3):min(n, i + d)]
        half = (inside + np.median(o)) / 2 if len(o) else inside / 2
        js = range(max(1, i - d // 2), min(n - 1, i + d // 2))
        c = [j + (half - p[j]) / (p[j + 1] - p[j]) for j in js if (p[j] - half) * (p[j + 1] - half) <= 0 and p[j] != p[j + 1]]
        if not c:
            return None
        out.append(min(c, key=lambda q: abs(q - i)))
    return out


def lens_square(img, ro, r, sign):
    """Square that differs from the ring at the same radius. sign -1: darker (etched away), +1: brighter (film left)."""
    px = ro['pixel']
    b = r['lens']
    cx, cy, rad = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0] + b[3] - b[1]) / 4
    uu, vv = np.meshgrid(np.arange(img.shape[1]), np.arange(img.shape[0]))
    x, y = stage(uu, vv, ro)
    rr = np.hypot(x - cx, y - cy)
    lens = rr < rad - 3e-6
    if lens.sum() < 3000:
        return []
    a = norm(img, 1.0)
    for _ in range(2):                                                           # scan-line drift: rows, inside the lens only
        m = np.ma.median(np.ma.array(a, mask=~lens), axis=1)
        m = np.ma.filled(m, float(np.ma.median(m)))
        smooth = cv2.blur(m.astype(np.float32)[None], (101, 1))[0]
        a = a - (m - smooth)[:, None].astype(np.float32)
    bins = (rr / max(px, .25e-6)).astype(int)
    order = np.argsort(bins[lens], kind='stable')
    bl, al = bins[lens][order], a[lens][order]
    cut = np.flatnonzero(np.diff(bl)) + 1
    med = np.zeros(bins.max() + 1, np.float32)
    for g, q in zip(np.split(bl, cut), np.split(al, cut)):
        med[g[0]] = np.median(q)
    ring = med[bins]
    if sign < 0:                                                                 # a square at the centre fills whole rings there.
        ring = np.where(rr < 30e-6, float(np.median(a[lens])), ring)             # Bare ground is darker than any ring, so this is safe
    d = np.where(lens, sign * (a - ring), 0).astype(np.float32)
    s = cv2.GaussianBlur(d, (0, 0), max(1.5, 2.2e-6 / px))
    noise = mad(s[lens])
    peak = float(np.percentile(s[lens], 99.9))
    m = cv2.morphologyEx(((s > max(4.5 * noise, .5 * peak)) & lens).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    out = []
    for i, u, v, w, h, k, _c in components(m, 60)[0]:
        if not (.75 < w / h < 1.33 and k / (w * h) > .75 and w * px > 4e-6):
            continue
        q = cv2.GaussianBlur(d, (0, 0), 1.0)
        c = h // 5
        pu, pv = q[v + c:v + h - c].mean(axis=0), q[:, u + c:u + w - c].mean(axis=1)
        eu, ev = edge_pair(pu, u, u + w), edge_pair(pv, v, v + h)
        if eu is None or ev is None:
            continue
        su, sv = eu[1] - eu[0], ev[1] - ev[0]
        out.append(Found(*stage(sum(eu) / 2, sum(ev) / 2, ro), (su + sv) / 2 * px, float(s[v:v + h, u:u + w].max() / noise),
                         abs(su - sv) < .06 * (su + sv), abs(su - sv) / 2 * px + .3 * px))
    return sorted(out, key=lambda f: (-f.ok, -f.snr))


FINDERS = {
    'pad-crack': pad_crack, 'track-crack': track_crack, 'track-short': track_short, 'gap-particle': gap_particle,
    'patch-etched': lambda i, ro, r: lens_square(i, ro, r, -1), 'patch-unetched': lambda i, ro, r: lens_square(i, ro, r, 1),
}


def find(task, img, ro, regions):
    return FINDERS[task](img, ro, regions)
