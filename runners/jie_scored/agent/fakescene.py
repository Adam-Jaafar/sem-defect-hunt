"""Stand-in microscope with simple copies of the three specimens (sizes measured on real frames), for testing whole runs.

Wires are point-sampled, so they give the same kind of moire at low magnification as the real frames.
"""
import math

import cv2
import numpy as np

UM = 1e-6


# The real server accepted pad-crack at 1400x with two focus values 68 um apart (15 and 17 December), so the limit there is at least 34 um.
# For the two patch tasks the same limit is an assumption.
LIMIT = {'pad-crack': 48e3, 'patch-etched': 48e3, 'patch-unetched': 48e3}


class Scene:
    id = 'scene'                                             # the server gives every session one

    def __init__(self, task, seed, dx=0.):
        r = self.r = np.random.default_rng(seed)
        self.task, self.t, self.net, self.actions, self.sent = task, 0., 0., 0, None
        self.off = r.uniform(-30, 30, 2) * UM                  # the whole specimen is shifted
        self.surface = .0095 - (82 + r.uniform(-45, 45)) * UM      # the first real run was near 50, the sandbox near 85
        self.c = dict(stageX=-3e-4, stageY=-6e-5, rot=2.9, tilt=.42, srot=-.6, focus=.0099, bsX=1e-5, bsY=0., stigX=-.02, stigY=-.02,
                      mag=800., spot=5, hv=5500., dwell=1e-6, brightness=11., contrast=59., detector='bse', res='512x384',
                      reduced=False, rsize=25, gtX=0., gtY=0., gsX=0., gsY=0.)
        self.gun = r.uniform(-.25, .25, 4)                     # settings that let the whole beam through
        self.kind = {'pad-crack': 'soimems', 'gap-particle': 'soimems', 'track-crack': 'asic', 'track-short': 'asic'}.get(task, 'metalens')
        u = r.uniform
        if task == 'pad-crack':
            i = r.integers(7)
            c = (-521., -17.) if i == 6 else (521., 248. - 100 * i)
            self.at, self.ang, self.size = (c[0] + u(-18, 18), c[1] + u(-18, 18)), u(0, math.pi), u(8, 20)
        elif task == 'gap-particle':
            k = r.integers(-6, 7)
            self.at, self.size = (r.choice([115., -164.]) + u(-38, 38), k * 14 + 8.5 + u(-1.5, 1.5)), u(.6, .95)
        elif task == 'track-crack':
            self.at, self.size = (-486 + 1.58 * (r.integers(3, 23) + .25), u(-130, 225)), u(.45, 1.)     # the first real break was about .5
        elif task == 'track-short':
            self.at, self.size = (u(-436, -402), -144 + .73 * r.integers(20, 500)), u(.5, .9)
        else:
            t, q = u(0, 6.28), u(0, 110)
            self.at, self.size = (-8 + q * math.cos(t), 10 + q * math.sin(t)), u(12, 30)
        self.img = np.zeros((768, 1024), np.uint16)
        self.burnt = []                                        # places darkened by repeated reduced scans, as in a real run
        self.astig = 0.                                        # [m] half the distance between the foci of vertical and horizontal edges

    @property
    def target(self):
        return np.array(self.at) * UM + self.off

    def world(self, x, y):
        """Grey value of the level specimen at stage positions x, y [um]."""
        a = np.full(x.shape, .07 if self.kind == 'metalens' else .2, np.float32)
        box = lambda x0, x1, y0, y1: (x > x0) & (x < x1) & (y > y0) & (y < y1)
        dx, dy = x - self.at[0], y - self.at[1]
        if self.kind == 'soimems':
            a[box(-213, 185, -190, 200)] = .06
            a[box(-114, 64, -110, 110)] = .3
            for x0, x1, lo in ((64, 165, True), (-213, -114, False)):
                for o, s in ((0, 6 if lo else 0), (3.5, 0 if lo else 6)):
                    a[box(x0 + s, x1 - (6 - s), -95, 108) & (((y - o) % 14) < 2.6)] = .32
            for i in range(6):
                a[box(485.5, 556.5, 212.5 - 100 * i, 283.5 - 100 * i)] = .9
            a[box(-556.5, -485.5, -52.5, 18.5) | box(165, 186, -100, 117) | box(-234, -213, -100, 117)] = .9
            a[box(214, 486, 243, 252) | box(-486, -262, -21, -12)] = .9
        elif self.kind == 'asic':
            for x0, x1, pitch, vert in ((-346, -301, .61, False), (-393, -351, .61, True), (-442, -396, .73, False), (-486, -446, 1.58, True)):
                q = ((x - x0) if vert else (y + 144)) % pitch < pitch / 2
                a[box(x0, x1, -146, 245)] = .12
                a[box(x0, x1, -146, 245) & q] = .62
        else:
            d = np.hypot(x + 8, y - 10)
            lens = d < 155
            a[lens] = (.42 + .09 * np.cos(d ** 2 / 160))[lens]
            a[box(-258, -196, -25, 37)] = .45
        if self.task == 'pad-crack':
            s, n = dx * math.cos(self.ang) + dy * math.sin(self.ang), -dx * math.sin(self.ang) + dy * math.cos(self.ang)
            a[(abs(s) < self.size / 2) & (abs(n + .6 * (1 - (2 * s / self.size) ** 2) - .6) < .3)] = .15
        elif self.task == 'gap-particle':
            a[np.hypot(dx, dy) < self.size / 2] = .8
        elif self.task == 'track-crack':
            a[(abs(dx) < .6) & (abs(dy) < self.size / 2)] = .12
        elif self.task == 'track-short':
            a[np.hypot(dx, dy) < self.size / 2] = .62
        else:
            a[(abs(dx) < self.size / 2) & (abs(dy) < self.size / 2)] = .07 if self.task == 'patch-etched' else .72
        return a

    def beam(self):
        """Share of the beam that arrives. The real law is unknown; self.law tries several."""
        d = np.array([self.c[k] for k in ('gtX', 'gtY', 'gsX', 'gsY')]) - self.gun
        t, s = math.hypot(*d[:2]), math.hypot(*d[2:])
        law = getattr(self, 'law', 'bell')
        if law == 'bell':
            return math.exp(-(t / .13) ** 2 - (s / .25) ** 2)
        if law == 'wide':
            return 1 / (1 + (t / .08) ** 2) / (1 + (s / .15) ** 2)
        return max(.02, (1 - min(1, t / .5)) ** 2 * (1 - min(1, s / .7)) ** 2)      # pointed, with a floor

    def expose(self):
        c, px = self.c, .127 / self.c['mag'] / 1024 / UM
        u, v = np.meshgrid(np.arange(1024) - 512., np.arange(768) - 384.)
        g = c['srot'] + c['rot']
        w = u * math.cos(g) - v * math.sin(g), (u * math.sin(g) + v * math.cos(g)) / math.cos(c['tilt'])
        a = self.world((c['stageX'] - self.off[0]) / UM - w[0] * px, (c['stageY'] - self.off[1]) / UM - w[1] * px)
        d = c['focus'] - self.surface
        sx, sy = (min(40, 5e-3 * abs(d + k * self.astig) / UM / px + .35) for k in (1, -1))      # measured on real wires: .2 um for 40 um
        if c['tilt'] == 0:
            xs, ys = c['stageX'] / UM - u[0] * px, c['stageY'] / UM - v[:, 0] * px
            for x, y, h, w in self.burnt:
                a[np.ix_(abs(ys - y) < h, abs(xs - x) < w)] *= .45
        a = cv2.GaussianBlur(a, (0, 0), sigmaX=sx, sigmaY=sy)
        if c['reduced'] and c['mag'] > 1000:
            here = (c['stageX'] / UM, c['stageY'] / UM, 384 * c['rsize'] / 100 * px, 512 * c['rsize'] / 100 * px)
            if here not in self.burnt:
                self.burnt.append(here)
        a = a + self.r.standard_normal(a.shape, np.float32) * np.sqrt(a) * min(.6, .13 / math.sqrt(self.beam()))       # few electrons: noisy
        a = a * 2 ** ((c['contrast'] - 70) / 12) + (c['brightness'] - 40) / 400
        for _ in range(60):
            p, q, n = self.r.integers(768), self.r.integers(1000), self.r.integers(5, 13)
            a[p, q:q + n] = self.r.choice([0., 1.])
        a = (np.clip(a, 0, 1) * 65535).astype(np.uint16)
        if c['reduced']:
            h, w = int(768 * c['rsize'] / 100), int(1024 * c['rsize'] / 100)
            y, x = (768 - h) // 2, (1024 - w) // 2
            self.img = self.img.copy()
            self.img[y:y + h, x:x + w] = a[y:y + h, x:x + w]
        else:
            self.img = a

    # ---- calls of semtwin.Session
    def ro(self):
        c, px = self.c, .127 / self.c['mag'] / 1024
        return dict(frameTime=1.3 * ((c['rsize'] / 100) ** 2 if c['reduced'] else 1), t=self.t, mag=c['mag'], pixel=px, hfw=px * 1024, focus=c['focus'], gunTransmission=self.beam(),
                    srot=c['srot'], stage=dict(x=c['stageX'], y=c['stageY'], wd=.0095, tilt=c['tilt'], rot=c['rot']), touchAlarm=False)

    def readouts(self):
        self.net += .15
        return self.ro()

    def get(self):
        self.net += .15
        return dict(self.c)

    def state(self):
        self.net += .15
        return dict(readouts=self.ro(), controls=dict(self.c), run=dict(time_used=self.t + self.net, actions_used=self.actions))

    def set(self, **v):
        self.net += .15
        self.actions += 1
        assert set(v) <= set(self.c), set(v) - set(self.c)
        self.c.update(v)
        return dict(ok=True, applied=v, errors={})

    def wait(self, s):
        self.net += .15
        self.t += s
        if s >= self.ro()['frameTime']:
            self.expose()
        return dict(t=self.t, readouts=self.ro())

    def image(self):
        self.net += .15
        return self.img

    def acquire(self, margin=.05):
        self.wait(self.readouts()['frameTime'] + margin)
        return self.image(), self.ro()

    def submit(self, x=None, y=None, value=None):
        tol = {'pad-crack': 1.5, 'track-crack': .6, 'track-short': .6, 'patch-etched': 3, 'gap-particle': .45}.get(self.task)
        err = abs(value / (self.size * UM) - 1) if tol is None else math.hypot(x - self.target[0], y - self.target[1]) / UM
        self.defocus = abs(self.c['focus'] - self.surface) / UM
        sharp = tol is None or self.defocus < LIMIT.get(self.task, 24.3e3) / self.c['mag']           # assumed: within the depth of focus
        self.sent = dict(correct=bool(err < (tol or .03) and sharp), error=round(float(err), 4), sharp=bool(sharp), defocus=round(float(self.defocus), 1))
        return self.sent
