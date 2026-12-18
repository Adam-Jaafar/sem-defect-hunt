"""The large loose particle: the survey of strict/, with a check of its own.

On 17 December the survey of strict/ brought the particle to the middle of a picture in six of seven runs, and refused it each time: its edge test is
made for sharp discs, but a ball has a soft edge in back-scattered electrons, and the focus scan had no peak on an almost empty picture. Here the focus
is measured on the particle alone, and the test is: one bright, round, isolated disc of at least 3.3 um. The small dust (2.4 um, or oval) fails."""
import math
import sys
from pathlib import Path

import cv2
import numpy as np

import finish

HERE = Path(__file__).resolve().parent
if str(HERE / 'strict') not in sys.path:
    sys.path.append(str(HERE / 'strict'))
import strict  # noqa: E402

LEAST, MOST = 3.3e-6, 14e-6                                      # diameter; so far the particles were 4 to 10 um
HALF = .93                                                       # half-level diameter of a ball: 9.3, 6.5, 5.5 for 10.0, 7.1, 5.8 um
WIDE, FINE = (-60., -30., 0., 30., 60.), (-12., 0., 12.)         # [um]


def disc(img, px, reach=12e-6):
    """(u, v, diameter [m], roundness) of a bright round isolated disc near the middle, or None. px in m."""
    a = cv2.medianBlur(img, 3).astype(np.float32) / np.iinfo(img.dtype).max      # takes out the dashes, one row high
    a = cv2.GaussianBlur(a, (0, 0), max(1., .12e-6 / px))
    h, w = a.shape
    base = float(np.median(a))
    noise = 1.48 * float(np.median(abs(a - base))) + 1e-4
    n = int(reach / px)
    y0, x0 = max(0, h // 2 - n), max(0, w // 2 - n)
    top = float(np.percentile(a[y0:h // 2 + n, x0:w // 2 + n], 99.5))
    if top - base < max(8 * noise, .06):
        return None
    _, lab, stat, mid = cv2.connectedComponentsWithStats((a > .5 * (top + base)).astype(np.uint8), connectivity=8)
    best = None
    for i in range(1, len(stat)):
        x, y, bw, bh, area = stat[i]
        u, v = mid[i]
        d = 2 * math.sqrt(area / math.pi) * px
        if not LEAST <= d <= MOST or math.hypot(u - w / 2, v - h / 2) * px > reach:
            continue
        r = .5 * d / px
        if min(u, v, w - u, h - v) < 1.5 * r:                    # cut, or no room to see its surroundings
            continue
        yy, xx = np.nonzero(lab[y:y + bh, x:x + bw] == i)
        far = float(np.hypot(xx + x - u, yy + y - v).max())
        # Reject near-solid rectangles, including a square rotated in the image plane.
        _, (rw, rh), _ = cv2.minAreaRect(np.column_stack((xx, yy)).astype(np.float32))
        if area > .91 * (rw + 1) * (rh + 1):
            continue
        cov = np.linalg.eigvalsh(np.cov(np.stack([xx, yy]).astype(float)))
        oval = math.sqrt(cov[1] / max(cov[0], 1e-9))
        Y, X = np.mgrid[:h, :w]
        q = np.hypot(X - u, Y - v)
        ring = a[(q > 1.5 * r) & (q < 2.2 * r)]
        if far > 1.28 * r or oval > 1.25 or np.percentile(ring, 97) > base + .35 * (top - base):
            continue
        if best is None or d > best[2]:
            best = float(u), float(v), float(d), round(float(1 / oval), 3)
    return best


class Spot(strict.Agent):
    """strict's preparation and survey; only `verify` is new."""

    def at(self, img, ro):
        q = disc(img, ro['pixel'])
        if q is None:
            return None
        h, w = img.shape
        return ro['stage']['x'] - (q[0] - w / 2) * ro['pixel'], ro['stage']['y'] - (q[1] - h / 2) * ro['pixel'], q[2], q[3]

    def verify(self, h):
        got = self.at(*self.shot(h.x, h.y, 2150, 'verify'))
        self.event('disc', found=got)
        if got is None:
            return None
        x, y, d, _ = got
        mag = float(np.clip(150 * .127 / 1024 / d, 1500, 5000))     # about 150 pixels across
        home, o, e = float(self.c['focus']), [], []

        def look(off):
            img, ro = self.shot(x, y, mag, 'focus', focus=home + off * 1e-6)
            s = finish.sharpness(img, ro, x, y, .8 * d)
            if s:
                o.append(float(off)), e.append(s)

        for off in WIDE:
            look(off)
        if len(e) < 4:
            return None
        best, peak = finish.top(o, e)
        for k in (1.5, 2.):                                      # the best one is the last one: go on in that direction
            if not peak and abs(best) >= WIDE[-1]:
                look(math.copysign(WIDE[-1] * k, best))
                best, peak = finish.top(o, e)
        if peak:
            n = len(o)
            for off in FINE:
                look(best + off)
            keep = [j for j in range(n) if min(abs(o[j] - v) for v in o[n:]) >= 6] + list(range(n, len(o)))
            best, peak = finish.top([o[j] for j in keep], [e[j] for j in keep])
        self.event('focus_on_particle', offset_um=best, peak=peak, offsets=o, sharpness=e)
        img, ro = self.shot(x, y, mag, 'final', focus=home + (best if peak else 0.) * 1e-6)
        last = self.at(img, ro)
        self.event('disc', found=last)
        if last is None or math.hypot(last[0] - x, last[1] - y) > 1.5e-6 or not .75 < last[2] / d < 1.33:
            return None
        s = finish.sharpness(img, ro, last[0], last[1], .8 * d)
        ans = dict(x=last[0], y=last[1], d=last[2] / HALF, sure=bool(peak and s and s >= .7 * max(e)))
        if self.task == 'particle-size':
            ans['d'] = self.diameter(ans) or ans['d']
        return ans

    def diameter(self, q):
        """At 60 pixels across, where the measurement of lab/ spread least. Median of two pictures, or None."""
        import size
        from lab.recog.particle import particle_size

        mag, contrast, found = 60 * size.PX / q['d'], 55., []
        while len(found) < 2:
            img, ro = self.shot(q['x'], q['y'], mag, 'measure', contrast=contrast, brightness=12.)
            if size.clipped(size.grey(img), 30.) >= size.LIMIT and contrast > 30:
                contrast -= 5
                continue
            m = particle_size(size.clean(size.grey(img)), ro['pixel'], 'bse')
            self.event('size', value=float(m.value), ok=bool(m.ok), why=m.reason, contrast=contrast)
            if not m.ok:
                return None
            found.append(float(m.value))
        return float(np.median(found))
