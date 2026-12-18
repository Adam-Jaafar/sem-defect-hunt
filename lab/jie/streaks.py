# Copied unchanged from Jie Fan, branch jie-hackathon3-practice-agent 088844a, jie_practice_agent/streaks.py (only the imports of
# his top-level modules are made relative). Used by lab/policies/jie_gap.py for gap-particle.
"""Remove the short horizontal dashes of the detector before anybody searches the picture (tracks and gap-particle).

A real frame has about 50 to 80 of them: one row high, they start with some white (or black) pixels and fade over 10 to 25 pixels. Two
close dashes look like a grain: on 17 December the gap-particle answer (signal 11.7) was one, and another detector reported about four
per frame with a strength near 20. They are replaced by the mean of the rows above and below.
Only marks that are long enough for a dash are removed: a real grain is 3 to 6 pixels wide at 1200x, and the first version erased part of one.
"""
import cv2
import numpy as np
from scipy import ndimage as nd


def clean(img, reach=30):
    if img.ndim != 2 or img.dtype not in (np.uint8, np.uint16, np.float32):
        return img
    top = 1. if img.dtype == np.float32 else float(np.iinfo(img.dtype).max)
    a = img.astype(np.float32)
    p = np.pad(a, ((2, 2), (0, 0)), 'reflect')
    s = 1.05 * float(np.median(abs(a[:, 1:] - a[:, :-1])))        # standard deviation of the noise
    soft = lambda q: cv2.blur(q, (3, 1))
    out = a.copy()
    for k in (1, 2):                                             # rows next to it; two dashes may touch, then the rows one further
        up, dn = p[2 - k:-2 - k], p[2 + k:len(p) - 2 + k]
        mean = (up + dn) / 2
        for sign in (1, -1):
            side = np.maximum(up, dn) if sign > 0 else np.minimum(up, dn)
            seed = (sign * (a - side) > 2 * s) & (soft(sign * (a - side)) > 3 * s)
            tail = sign * (soft(a) - soft(mean)) > .8 * s
            mark = now = seed
            for _ in range(reach):
                now = np.roll(now, 1, 1) & tail & ~mark
                now[:, 0] = False
                mark = mark | now
                if not now.any():
                    break
            lab, n = nd.label(mark, structure=[[0, 0, 0], [1, 1, 1], [0, 0, 0]])
            mark = mark & (np.bincount(lab.ravel(), minlength=n + 1)[lab] >= (7 if k == 1 else 11))
            out[mark] = mean[mark]
    return np.clip(out if top == 1. else np.rint(out), 0, top).astype(img.dtype)


class Clean:
    """The same session, but pictures from 1000x on come without dashes. Below that thin real lines can look like them."""

    def __init__(self, session):
        self._s = session
        self._mag = float(session.get().get('mag', 0.))

    def __getattr__(self, name):
        return getattr(self._s, name)

    def set(self, **v):
        self._mag = float(v.get('mag', self._mag))
        return self._s.set(**v)

    def cleaned(self, q):
        return clean(q) if self._mag >= 1000 else q

    def image(self, *a, **k):
        return self.cleaned(self._s.image(*a, **k))

    def acquire(self, *a, **k):
        q, ro = self._s.acquire(*a, **k)
        return self.cleaned(q), ro
