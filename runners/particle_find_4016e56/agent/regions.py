"""Find the part of the sample that a task is about, from ONE level 100x frame, and plan the frames to take there.

    img, ro = session.acquire()                  # mag=100, detector='bse', stage 0/0, tilt = rot = srot = 0
    tiles, mag = plan('track-crack', img, ro)    # stage positions [m] for the same task names as hunt_policy.TASKS
    practice(..., tiles=tiles, config=HuntConfig(coarse_mag=mag, coarse_res='1024x768'))

Nothing is hard-coded in stage coordinates: every position is read from the frame. LookupError when a landmark is missing.
"""
import math

import cv2
import numpy as np


def deflash(img):
    """Remove noise flashes: bright or dark runs exactly one row high (seen in all real frames). Anything two rows high stays."""
    a = img.astype(np.float32)
    up, dn = np.roll(a, 1, 0), np.roll(a, -1, 0)
    up[0], dn[-1] = a[1], a[-2]
    # a flash differs over several pixels of one row, and from both neighbour rows in the same direction
    run, u, v = cv2.blur(a, (5, 1)), cv2.blur(up, (5, 1)), cv2.blur(dn, (5, 1))
    flash = np.zeros(a.shape, np.uint8)
    for d in (run - np.maximum(u, v), np.minimum(u, v) - run):
        flash |= (d > 6 * 1.4826 * np.median(np.abs(d - np.median(d))) + max(0, np.median(d))).astype(np.uint8)
    flash = cv2.dilate(flash, np.ones((1, 7), np.uint8)) > 0
    return np.where(flash, (up + dn) / 2, a).astype(img.dtype)


class Frame:
    def __init__(self, img, ro, level=.5, blur=1.5):
        self.px, self.x0, self.y0 = ro['pixel'], ro['stage']['x'], ro['stage']['y']
        self.a = cv2.GaussianBlur(deflash(img).astype(np.float32), (0, 0), blur)
        mid = np.median(self.a)
        top = np.percentile(self.a, 99.0)
        m = (self.a > mid + level * (top - mid)).astype(np.uint8)
        self.parts = self.measure(m)
        k = max(3, int(30e-6 / self.px))                         # opening cuts the wires off, so that pads are separate
        solid = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))       # noise holes of a dark frame
        self.blocks = self.measure(cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)))

    def measure(self, m):
        n, _, st, _ = cv2.connectedComponentsWithStats(m)
        return [dict(x=int(x), y=int(y), w=int(w), h=int(h), fill=k / (w * h), um=(w * self.px * 1e6, h * self.px * 1e6))
                for x, y, w, h, k in st[1:] if k > 60]

    def box(self, u0, v0, u1, v1):
        """Pixel box -> stage box (xmin, ymin, xmax, ymax) [m]. The stage axes point against the pixel axes."""
        return (self.x0 - (u1 - 512) * self.px, self.y0 - (v1 - 384) * self.px,
                self.x0 - (u0 - 512) * self.px, self.y0 - (v0 - 384) * self.px)

    def part(self, p):
        return self.box(p['x'], p['y'], p['x'] + p['w'], p['y'] + p['h'])


def squares(f, lo, hi):
    return [p for p in f.blocks if lo < p['um'][0] < hi and lo < p['um'][1] < hi and p['fill'] > .8
            and .8 < p['w'] / p['h'] < 1.25]


def runs(mask, gap=3):
    """[start, end) of the True runs; gaps up to `gap` are closed."""
    i = np.nonzero(mask)[0]
    if not len(i):
        return []
    cut = np.nonzero(np.diff(i) > gap)[0]
    return [(int(a), int(b) + 1) for a, b in zip(i[np.r_[0, cut + 1]], i[np.r_[cut, len(i) - 1]])]


def metalens(f):
    """The lens is the only large disc, the test area the large square beside it."""
    disc = [p for p in f.parts if p['um'][0] > 200 and .9 < p['w'] / p['h'] < 1.1 and .65 < p['fill'] < .85]
    d = max(disc, key=lambda p: p['w']) if disc else None
    test = [p for p in squares(f, 40, 90) if d and not (d['x'] < p['x'] + p['w'] / 2 < d['x'] + d['w']
                                                       and d['y'] < p['y'] + p['h'] / 2 < d['y'] + d['h'])]
    if not test:
        raise LookupError('metalens: lens or test area not found')
    t = min(test, key=lambda p: math.hypot(p['x'] + p['w'] / 2 - d['x'] - d['w'] / 2, p['y'] + p['h'] / 2 - d['y'] - d['h'] / 2))
    return dict(lens=f.part(d), test=f.part(t))


def asic(f):
    """Stepped window: four strips of wires, seen as one block of strong texture. Its outline is the landmark.

    From image left to right: M1, M2, M3 (horizontal wires, pitch 0.73 um), M4 (vertical wires, pitch 1.58 um), each 45 um wide.
    The broad bars seen inside at 100x are moire of the fine wires. They change from frame to frame, even for the same chip, so nothing
    inside the block is used.
    """
    def unit(q):
        """0 on bare silicon, about 1 on strong wires."""
        lo = np.median(q)
        return np.clip((q - lo) / max(np.percentile(q, 98.5) - lo, 1e-6), -.2, 1)

    # wires differ from the bare surface by texture AND by mean grey; moire can weaken either of them in one strip
    fine = np.abs(f.a - cv2.GaussianBlur(f.a, (0, 0), 6))
    mark = lambda n: unit(cv2.blur(fine, (n, n))) + unit(cv2.blur(f.a, (n, n)))
    e, thin = mark(13), mark(5)
    base, base1 = np.median(e), np.median(thin)
    for level in (.35, .25, .5):
        m = (e > base + level * (np.percentile(e, 98.5) - base)).astype(np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)), cv2.MORPH_OPEN, np.ones((31, 31), np.uint8))
        for p in sorted(f.measure(m), key=lambda p: -p['w'] * p['h']):
            if 85 < p['um'][0] < 250 and 340 < p['um'][1] < 470 and p['fill'] > .5:      # M1 and M2 may fade in the moire
                def edges(q, lo, hi, n, foot=None):
                    """Outer half-height positions of a profile near lo and hi. foot: a fixed low level instead."""
                    half = base1 + (foot or .35 * (np.median(q[lo + 20:hi - 20]) - base1))
                    r = [k for k in range(max(0, lo - n), min(len(q), hi + n)) if q[k] > half]
                    return r[0], r[-1] + 1
                u0, v0, u1, v1 = p['x'], p['y'], p['x'] + p['w'], p['y'] + p['h']
                right = thin[v0 + 20:v1 - 20].mean(axis=0)
                _, r = edges(np.where(np.arange(len(right)) < u0 + .5 * p['w'], 0, right) + 0 * right, int(u0 + .5 * p['w']), u1, 24, .16)        # moire can weaken M4: then half height is 14 um too far in (17 December)
                a, b = edges(thin[:, int(r - 70e-6 / f.px):r - 5].mean(axis=1), v0, v1, 12)
                r -= 6.5e-6 / f.px                               # the foot of the edge lies this much outside (eleven real frames)
                k = lambda um: um * 1e-6 / f.px
                return dict(m3=f.box(r - k(92), a + 3, r - k(48), b - 3), m4=f.box(r - k(45), a + 3, r, b - 3))
    raise LookupError('asic: the stepped window was not found')


def soimems(f):
    """Gold pads, and the finger combs between the two tall anchors and the perforated mass."""
    bars = sorted([p for p in f.parts if 120 < p['um'][1] < 260 and p['h'] > 5 * p['w']], key=lambda p: p['x'])
    pads = squares(f, 50, 100)
    if len(bars) < 2 or not pads:
        raise LookupError('soimems: anchors or pads not found')
    cx = np.mean([b['x'] + b['w'] / 2 for b in bars])
    l = max((b for b in bars if b['x'] < cx), key=lambda b: b['h'])
    r = max((b for b in bars if b['x'] > cx), key=lambda b: b['h'])
    v0, v1 = max(l['y'], r['y']), min(l['y'] + l['h'], r['y'] + r['h'])
    u0, u1 = l['x'] + l['w'] + 4, r['x'] - 4
    c = cv2.blur(f.a[v0 + 8:v1 - 8, u0:u1].mean(axis=0)[None], (9, 1))[0]
    mid = c[len(c) // 3:2 * len(c) // 3].mean()
    edge = min(np.mean(c[10:40]), np.mean(c[-40:-10]))
    m = max(runs(c > (mid + edge) / 2, gap=8), key=lambda q: q[1] - q[0])
    return dict(pads=[f.part(p) for p in sorted(pads, key=lambda p: (p['x'] > 512, p['y']))],
                combs=[f.box(u0 - 4, v0, u0 + m[0] + 4, v1), f.box(u0 + m[1] - 4, v0, u1 + 4, v1)])


def cover(box, mag, overlap=.1):
    """Fewest frames at `mag` that cover a stage box, ordered back and forth."""
    w, h = .127 / mag, .75 * .127 / mag
    def axis(a, b, f):
        n = max(1, math.ceil((b - a - f * overlap) / (f * (1 - overlap))))
        return [(a + b) / 2] if n == 1 else [a + f / 2 + i * (b - a - f) / (n - 1) for i in range(n)]
    out = []
    for i, y in enumerate(axis(box[1], box[3], h)):
        xs = axis(box[0], box[2], w)
        out += [(x, y) for x in (xs[::-1] if i % 2 else xs)]
    return out


# task: (specimen, regions, magnification of the search frames). Magnifications are first guesses: 5 px or more on the defect.
TASKS = {
    'pad-crack': (soimems, ('pads',), 1000), 'gap-particle': (soimems, ('combs',), 1200),
    'track-crack': (asic, ('m4',), 2000), 'track-short': (asic, ('m3',), 2000),
    'patch-etched': (metalens, ('lens',), 400), 'patch-unetched': (metalens, ('lens',), 400),
    'cone-angle': (metalens, ('test',), 1500),
}


def locate(find, img, ro):
    """Run a finder. In an overexposed frame silicon is nearly as bright as gold, so retry with a stricter level.
    Practice tasks give much noisier frames than the sandbox, so retry with more smoothing too."""
    for level, blur in ((.5, 1.5), (.75, 1.5), (.85, 1.5), (.5, 2.5), (.5, 4.), (.4, 5.)):
        try:
            return find(Frame(img, ro, level, blur))
        except LookupError as e:
            error = e
    raise error


def plan(task, img, ro):
    """Search frames for a task: ([(x, y) stage position in m], magnification)."""
    find, names, mag = TASKS[task]
    found = locate(find, img, ro)
    out = []
    for n in names:
        for b in (found[n] if isinstance(found[n], list) else [found[n]]):
            out += cover(b, mag)
    return [(float(np.clip(x, -6e-4, 6e-4)), float(np.clip(y, -6e-4, 6e-4))) for x, y in out], mag
