"""A stand-in microscope with the same calls as semtwin.Session, for testing without the server.

It is NOT the competition simulator: patterns, noise, brightness law and misalignment are my own simple choices.
Use it to compare strategies and catch bugs, not to predict scores.
"""
import math

import cv2
import numpy as np


class FakeSEM:
    CONV = 5e-3            # beam half angle [rad]: blur radius = CONV * defocus
    STIG = 0.12e-3         # defocus between the line foci per unit of stigmator [m]

    def __init__(self, seed, defect='particle', kind='locate', prior='uniform', latency=0.15, t_ref=300.0, decoys=6,
                 misaligned=True, noise=0.07):
        r = self.r = np.random.default_rng(seed)
        self.defect, self.kind, self.latency, self.t_ref = defect, kind, latency, t_ref
        self.noise = noise                                      # 0.2 matches the recorded real frame (std / mean = 0.4)
        self.net = self.t = 0.0
        self.wd = r.uniform(8e-3, 14e-3)
        self.surface = self.wd + r.uniform(-0.1e-3, 0.1e-3)
        m = 1.0 if misaligned else 0.0
        self.st0 = m * r.uniform(-0.35, 0.35, 2)               # stigmator setting that cancels the astigmatism
        self.c = dict(mag=300.0, focus=self.wd + m * r.uniform(-1.5e-3, 1.5e-3), stigX=0.0, stigY=0.0, dwell=1e-6,
                      contrast=50 + m * r.uniform(-25, 15), brightness=m * r.uniform(-15, 15), detector='etd',
                      stageX=r.uniform(-4e-4, 4e-4), stageY=r.uniform(-4e-4, 4e-4), reduced=False, rsize=25)

        def place():
            if prior == 'centre':
                return np.clip(r.normal(0, 0.18e-3, 2), -0.55e-3, 0.55e-3)
            return r.uniform(-0.55e-3, 0.55e-3, 2)
        self.pitch = 24e-6
        self.target = place()
        self.size = r.uniform(4.5e-6, 8e-6) if defect == 'particle' else r.uniform(3e-6, 6e-6)
        if defect == 'break':
            self.target[1] = round(self.target[1] / self.pitch) * self.pitch
        # decoys: gold of the wrong size and light dust of the right size
        self.others = []
        for i in range(decoys if defect == 'particle' else 0):
            gold = i % 2 == 0
            d = r.uniform(1.5e-6, 2.8e-6) if gold and r.random() < 0.5 else r.uniform(13e-6, 22e-6) if gold else r.uniform(3e-6, 9e-6)
            self.others.append((*r.uniform(-0.58e-3, 0.58e-3, 2), d, gold))
        self.img = np.zeros((768, 1024), np.uint16)
        self.result = None

    # ---- physics
    def scene(self):
        c, px = self.c, 0.127 / self.c['mag'] / 1024
        bse = c['detector'] == 'bse'
        a = np.full((768, 1024), 0.25 if bse else 0.32, np.float32)
        S = 16
        P = lambda x, y: (round((512 - (x - c['stageX']) / px) * S), round((384 - (y - c['stageY']) / px) * S))
        w = 7e-6
        y0 = c['stageY']
        k0, k1 = math.floor((y0 - 400 * px) / self.pitch) - 1, math.ceil((y0 + 400 * px) / self.pitch) + 1
        u = lambda x: 512 - (x - c['stageX']) / px
        for k in range(k0, k1 + 1):
            vc = 384 - (k * self.pitch - y0) / px
            cv2.rectangle(a, (-99 * S, round((vc - w / 2 / px) * S)), (1200 * S, round((vc + w / 2 / px) * S)), 0.45, -1, cv2.LINE_AA, 4)
        # short cross bars so that both edge directions exist
        for xb in np.arange(-600e-6, 601e-6, 100e-6):
            if -60 < u(xb) < 1084:
                cv2.rectangle(a, (round((u(xb) - 2e-6 / px) * S), -99 * S), (round((u(xb) + 2e-6 / px) * S), 900 * S), 0.45, -1, cv2.LINE_AA, 4)
        if self.defect == 'break':
            tx, ty = self.target
            p1, p2 = P(tx + self.size / 2, ty + w / 2 + 0.2e-6), P(tx - self.size / 2, ty - w / 2 - 0.2e-6)
            cv2.rectangle(a, p1, p2, 0.25 if bse else 0.32, -1, cv2.LINE_AA, 4)
        parts = self.others + ([(*self.target, self.size, True)] if self.defect == 'particle' else [])
        for x, y, d, gold in parts:
            val = (0.95 if gold else 0.36) if bse else 0.72
            q = P(x, y)
            if abs(q[0]) < 2 ** 18 and abs(q[1]) < 2 ** 18:
                cv2.circle(a, q, round(d / 2 / px * S), val, -1, cv2.LINE_AA, 4)
        return a, px

    def blur_matrix(self):
        d = self.c['focus'] - self.surface
        ax, ay = (self.c['stigX'] - self.st0[0]) * self.STIG, (self.c['stigY'] - self.st0[1]) * self.STIG
        return self.CONV * 0.5 * np.array([[d + ax, ay], [ay, d - ax]])

    def blur_m(self):
        return float(np.abs(np.linalg.eigvalsh(self.blur_matrix())).max())

    def expose(self):
        a, px = self.scene()
        M = self.blur_matrix() / px
        C = M @ M.T + np.eye(2) * (0.35 + (1.5e-9 / px) ** 2)
        s = math.sqrt(np.linalg.eigvalsh(C).max())
        if s > 45:
            C *= (45 / s) ** 2
            s = 45
        R = max(2, math.ceil(3 * s))
        g = np.arange(-R, R + 1)
        X, Y = np.meshgrid(g, g)
        I = np.linalg.inv(C)
        K = np.exp(-0.5 * (I[0, 0] * X * X + 2 * I[0, 1] * X * Y + I[1, 1] * Y * Y)).astype(np.float32)
        a = cv2.filter2D(a, -1, K / K.sum(), borderType=cv2.BORDER_REFLECT)
        a = a + self.r.standard_normal(a.shape, np.float32) * np.sqrt(a) * self.noise * math.sqrt(1e-6 / self.c['dwell'])
        k = 2 ** ((self.c['contrast'] - 50) / 15)
        a = 0.45 + (a - 0.5) * k + self.c['brightness'] / 50 * 0.5
        a = (np.clip(a, 0, 1) * 65535).astype(np.uint16)
        if self.c['reduced']:
            f = self.c['rsize'] / 100
            bw, bh = int(1024 * f), int(768 * f)
            y, x = (768 - bh) // 2, (1024 - bw) // 2
            self.img = self.img.copy()
            self.img[y:y + bh, x:x + bw] = a[y:y + bh, x:x + bw]
        else:
            self.img = a

    # ---- the calls of semtwin.Session
    def call(self):
        self.net += self.latency

    def frame_time(self):
        f = (self.c['rsize'] / 100) ** 2 if self.c['reduced'] else 1.0
        return 1024 * 768 * self.c['dwell'] * 1.65 * f

    def ro(self):
        px = 0.127 / self.c['mag'] / 1024
        return dict(frameTime=self.frame_time(), t=self.t, mag=self.c['mag'], pixel=px, hfw=px * 1024, focus=self.c['focus'],
                    stage=dict(x=self.c['stageX'], y=self.c['stageY'], wd=self.wd), touchAlarm=False)

    def readouts(self):
        self.call()
        return self.ro()

    def get(self):
        self.call()
        return dict(self.c)

    def state(self):
        self.call()
        return dict(readouts=self.ro(), controls=dict(self.c), run=dict(time_used=self.t + self.net))

    def set(self, **v):
        self.call()
        bad = set(v) - set(self.c)
        if bad:
            raise KeyError(bad)
        for k in ('stageX', 'stageY'):
            if k in v:
                v[k] = float(np.clip(v[k], -6e-4, 6e-4))
        self.c.update(v)
        return dict(ok=True, applied=v, errors={})

    def wait(self, sec):
        self.call()
        self.t += sec
        if sec >= self.frame_time():
            self.expose()
        return dict(ok=True, t=self.t, readouts=self.ro())

    def image(self):
        self.call()
        return self.img

    def acquire(self, margin=0.05):
        ro = self.readouts()
        self.wait(ro['frameTime'] + margin)
        return self.image(), self.ro()

    def submit(self, x=None, y=None, value=None):
        self.call()
        t = self.t + self.net
        why = []
        if self.kind == 'measure':
            e = abs(value - self.size) / self.size
            if e > 0.05:
                why.append(f'size off by {100 * e:.0f} %')
        else:
            px = 0.127 / self.c['mag'] / 1024
            if math.hypot(x - self.target[0], y - self.target[1]) > 3e-6:
                why.append('wrong place')
            if self.size / px < 15:
                why.append('too small')
            if self.blur_m() > 0.12 * self.size:
                why.append('not sharp')
        ok = not why
        self.result = dict(correct=ok, reason=', '.join(why), score=1000 * math.exp(-t / self.t_ref) if ok else 0.0, time=t)
        return self.result
