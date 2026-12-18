# Copied unchanged from Jie Fan, branch jie-hackathon3-practice-agent 90eb904, jie_practice_agent/size.py (only the imports
# are made relative). Used by lab/policies/nj_particle.py (param remeasure="jie") for particle-size.
"""Measure the particle again, after an agent has found it and before anything is sent (particle-size only).

As few pictures as possible: on 17 December 30 pictures of one particle charged the chip so much that the last ones showed no particle at all.
So focus and stigmators come from column.py, measured elsewhere on the chip. Only without them is there a short focus series here.

On 17 December the answer 10.85 um was "out of tolerance". That picture was taken with the start settings (secondary electrons), where the
rim was white over 14 % of the radius. A clipped rim moves the steepest edge outwards. So here: the backscattered-electron detector, the
contrast lowered until nothing is clipped, focus and both stigmators set on the rim of the particle itself, then the edge diameter of lab/recog/particle.py.
"""
import math

import numpy as np
from scipy import ndimage as nd

from ..col_align import BEAM
from ..recog.particle import particle_size
from .streaks import clean

PX = .127 / 1024


def grey(a):
    a = np.asarray(a)
    return a.astype('f') / (np.iinfo(a.dtype).max if a.dtype.kind == 'u' else 1.)


def clipped(a, r):
    """Share of directions in which the rim (0.8 to 1.1 of the radius r) has white pixels, for a particle near the middle of the picture.
    Counting pixels of the whole box hides a thin white ring (found in review)."""
    h, w = a.shape
    if (a > .985).mean() > .5:                                   # everything is white: no rim to judge
        return 1.
    m = nd.gaussian_filter(a, 3)
    n = int(min(1.5 * r, h // 2 - 2))
    b = m[h // 2 - n:h // 2 + n, w // 2 - n:w // 2 + n]
    b = b > (b.max() + np.median(m)) / 2
    if b.sum() < 20:
        return 0.
    v, u = np.nonzero(b)
    v, u, r = v.mean() + h // 2 - n, u.mean() + w // 2 - n, np.sqrt(b.sum() / np.pi)
    t, q = np.arange(180) * np.pi / 90, np.arange(.8 * r, 1.1 * r, 1.)
    y, x = np.rint(v + np.outer(np.sin(t), q)).astype(int), np.rint(u + np.outer(np.cos(t), q)).astype(int)
    white = a[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] > .985
    return float((white.sum(1) >= 2).mean())


LIMIT = .05


def expose(session, r, contrast):
    """Lower the contrast until the rim is not white. Returns the last picture, the contrast it was taken with, and what is still clipped."""
    while True:
        a = grey(session.acquire()[0])
        c = clipped(a, r)
        if c < LIMIT or contrast <= 30:
            return a, contrast, c
        contrast -= 5
        session.set(contrast=contrast)


def edges(a, r0):
    """Sharpness of the rim where it faces x, y and the two diagonals: gradient energy across the edge, for a step of height one."""
    h, w = a.shape
    n = int(min(1.9 * r0, h // 2 - 2))
    b = a[h // 2 - n:h // 2 + n, w // 2 - n:w // 2 + n].astype(float)
    v, u = np.mgrid[-n:n, -n:n] + .5
    m = nd.gaussian_filter(b, 4)
    out = np.hypot(u, v) > 1.5 * r0
    m = m - np.median(m[out] if out.any() else m[:5])
    m = np.where(m > .5 * np.percentile(m, 97), 1., 0.)
    if m.sum() < 50:
        return np.zeros(4)
    u, v = u - (m * u).sum() / m.sum(), v - (m * v).sum() / m.sum()
    r, R = np.hypot(u, v), np.sqrt(m.sum() / np.pi)
    step = np.median(b[r < .6 * R]) - np.median(b[(r > 1.35 * R) & (r < 1.6 * R)])
    ang = np.arctan2(v, u)
    ring = abs(r - R) < .25 * R
    g = []
    for k in (0, 1):                                             # even and odd rows: their noise is independent
        q = nd.gaussian_filter(b[k::2], (1., 2.))
        gy, gx = np.gradient(q)
        g.append((gx, gy / 2))
    d, e = (np.cos(ang) * np.repeat(x, 2, 0) + np.sin(ang) * np.repeat(y, 2, 0) for x, y in g)
    E = []
    for t in (0, np.pi / 2, np.pi / 4, -np.pi / 4):
        s = ring & (abs(np.sin(ang - t)) < np.sin(np.pi / 8))
        E.append((d * e)[s].mean() / max(step, 1e-3) ** 2)
    return np.array(E)


def measure(session, x, y, guess, col):
    """Returns dict(ok, value, sure, ...). `col`: what column.py measured in this run, or None. One to four pictures, nine without col."""
    mag = float(np.clip(170 * PX / guess, 400, 8000))             # the particle is about 170 of 768 pixels
    r = .5 * guess * mag / PX
    wd, now = float(session.readouts()['stage']['wd']), session.get()
    f0 = col['focus'] if col else wd - 88e-6
    stig = dict(stigX=col['stigX'], stigY=col['stigY']) if col else {}
    session.set(**BEAM, **stig, mag=mag, stageX=x, stageY=y, tilt=0., bsX=0., bsY=0., srot=math.remainder(-now['rot'], 2 * math.pi),
                reduced=False, focus=f0)
    out = dict(ok=False, mag=mag, focus=f0, focused=bool(col and col.get('sure', True)), pictures=[])
    if not col:
        offs = 35. * np.arange(-2, 3)
        E = []
        for o in offs:
            session.set(focus=f0 + o * 1e-6)
            E.append(float(np.clip(edges(grey(session.acquire()[0]), r), 0, None).sum()))
        i = int(np.argmax(E))
        out.update(series=E, focused=0 < i < len(E) - 1 and E[i] > 1.1 * np.median(E))
        if out['focused']:
            f0 += offs[i] * 1e-6
        session.set(focus=f0)
        out['focus'] = f0
    a, contrast, white = expose(session, r, BEAM['contrast'])
    out['pictures'].append(('bse', a))
    m = particle_size(clean(a), PX / mag, 'bse')
    q = {k: float(v) for k, v in (m.info or {}).items() if k in ('diameter_edge_m', 'diameter_half_level_m', 'sharp', 'edge_rays', 'edge_spread')}
    # "not_sharp" of particle_size also comes from one dark spot inside; here the edge itself is judged
    good = (m.ok or m.reason == 'not_sharp') and q.get('edge_rays', 0) > .85 and q.get('edge_spread', 1) < .03 and white < LIMIT
    out.update(bse=dict(value=float(m.value), ok=bool(m.ok), why=m.reason, clipped=round(white, 3), contrast=contrast, **q))
    if good:
        out.update(ok=True, value=float(m.value), sure=out['focused'])
    return out
