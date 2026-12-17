"""A stand-in for the competition server, for offline tests: the same web addresses on top of agent/fakescene.py.
The patterns are simple copies, so these runs test that the programs fit together. They do not predict results."""
import io
import json
import math

import cv2
import httpx
import numpy as np
from PIL import Image

from agent import fakescene
from agent.fakescene import UM, Scene

SPEC = {'pad-crack': ('soimems', 'locate', 1.5e-6), 'gap-particle': ('soimems', 'locate', .45e-6), 'track-crack': ('asic', 'locate', .6e-6),
        'track-short': ('asic', 'locate', .6e-6), 'patch-etched': ('metalens', 'locate', 3e-6), 'patch-unetched': ('metalens', 'measure', .03),
        'particle-find': ('varies', 'locate', 2e-6), 'particle-size': ('varies', 'measure', .04), 'cone-angle': ('metalens', 'measure', .1)}


class Sample(Scene):
    """Adds a round particle for the particle tasks, and the read-outs and controls that the scene leaves out."""

    def __init__(self, task, seed):
        super().__init__(task, seed)
        self.c.update(wd=.0095, apX=0., apY=0., scX=0., scY=0.)
        if task.startswith('particle'):
            self.kind, self.at, self.size = 'bare', (self.r.uniform(-250, 250), self.r.uniform(-300, 300)), self.r.uniform(5, 10)

        if self.kind == 'asic':
            self.off = self.off * .2                             # eleven real overviews agree within 3 um
        if task == 'gap-particle':
            self.width, self.size = self.r.uniform(1.1, 2.), self.r.uniform(.33, .5)
            x0 = self.r.choice([70., -207.])
            self.at = x0 + self.r.uniform(5, 80), -95 + 14 * self.r.integers(0, 14) + 3.9 + self.width / 2
        self.gun = self.r.uniform(-.35, .35, 4)
        self.stig = self.r.uniform(-.6, .6, 2)                   # hidden astigmatism, as in the real run of 17 December
        self.off_ap, self.off_sc = self.r.uniform(-.4, .4, 2), self.r.uniform(-.4, .4, 2)      # aperture and stigmator centre
        t = self.r.uniform(0, 6.28)
        self.way, self.moved = np.array([math.cos(t), math.sin(t)]), 0.      # charging moves the picture this way, by so much
        self.fine = task.startswith(('track', 'gap')) or task == 'particle-size'
        # An insulator keeps a sharp print of its own pattern where the beam was: it grows with the dose and does not blur with focus (17 December,
        # 06:20: the wires stayed visible 170 um out of focus, while a particle next to them was blurred as it should). Gone with a coat.
        self.prints, self.vacuum, self.coat, self.beam_on = [], 'vac', 'none', True
        self.ghost = 1.2 if self.kind == 'asic' else 0.

    def beam(self):
        """The law measured on the practice server on 16 December."""
        d = np.array([self.c[k] for k in ('gtX', 'gtY', 'gsX', 'gsY')]) - self.gun
        return float(np.exp(-16.67 * (d[:2] ** 2).sum() - 10 * (d[2:] ** 2).sum()))

    def expose(self):
        """Blur with focus and both stigmators: the defocus differs between x and y (stigX) and between the diagonals (stigY)."""
        plain, d = cv2.GaussianBlur, self.c['focus'] - self.surface
        ap, sc = (np.array([self.c[q + 'X'], self.c[q + 'Y']]) - v for q, v in (('ap', self.off_ap), ('sc', self.off_sc)))
        move = ap * .02 * (self.c['focus'] - .0095) + sc * .8e-6 * math.hypot(self.c['stigX'], self.c['stigY'])     # about as in the real runs
        a, b = 119 * (self.c['stigX'] + self.stig[0]) * UM, 120 * (self.c['stigY'] + self.stig[1]) * UM
        M = np.array([[d - a, b], [b, d + a]]) / UM * 5e-3 * UM * 1024 * self.c['mag'] / .127
        C = M @ M + .35 ** 2 * np.eye(2)

        def blur(img, size, sigmaX=0, sigmaY=0, **k):
            fy, fx = np.fft.fftfreq(img.shape[0])[:, None], np.fft.rfftfreq(img.shape[1])[None]
            g = np.exp(-2 * np.pi ** 2 * (C[0, 0] * fx ** 2 + 2 * C[0, 1] * fx * fy + C[1, 1] * fy ** 2))
            out = np.fft.irfft2(np.fft.rfft2(img) * g, s=img.shape).astype('f')
            return np.maximum(0., out + share * (img - cv2.blur(img, (31, 31)))) if share else out

        px = .127 / self.c['mag'] / 1024
        here = self.c['stageX'], self.c['stageY'], 450 * px
        seen = sum(min(1., (here[2] / q[2]) ** -1 if here[2] > q[2] else 1.) for q in self.prints if math.hypot(here[0] - q[0], here[1] - q[1]) < .6 * max(here[2], q[2]))
        share = self.ghost * (1 - math.exp(-seen / 8)) if self.coat == 'none' else 0.
        self.prints.append(here)
        if self.coat != 'none':
            self.moved = 0.
        elif self.fine:
            self.moved = .97 * self.moved + 2.5e-8
        move = move + self.way * self.moved
        self.off = self.off + move
        fakescene.cv2 = type('cv', (), dict(GaussianBlur=staticmethod(blur)))
        try:
            super().expose()
        finally:
            fakescene.cv2 = cv2
            self.off = self.off - move
        assert cv2.GaussianBlur is plain

    def ro(self):
        r = super().ro()
        ap, sc = (math.hypot(self.c[q + 'X'] - v[0], self.c[q + 'Y'] - v[1]) for q, v in (('ap', self.off_ap), ('sc', self.off_sc)))
        r.update(vacuum=self.vacuum, coat=self.coat, beam=self.beam_on, beamLevel=float(self.beam_on), charging=self.coat == 'none' and self.kind == 'asic')
        r['panel'] = dict(apMeta=f'Wobble image swing ≈ {40 * ap:.1f} px · aim for 0',
                          scMeta=f"Image shift on stigmating ≈ {.8e-6 * sc / r['pixel']:.1f} px per modulation · aim for 0",
                          stageMeta='Z limit ≥ 3.00 mm (touch alarm) · eucentric' + (f' · charge drift {self.moved * 1e9:.0f} nm' if self.moved else ''))
        return r

    def act(self, name):
        self.net += .15
        self.actions += 1
        if name == 'vent':
            self.vacuum, self.beam_on = 'vented', False
        elif name == 'pump':
            assert self.vacuum == 'vented'
            self.vacuum = 'vac'
        elif name == 'beamOn':
            assert self.vacuum == 'vac'
            self.beam_on = True
        else:
            raise AssertionError(name)
        return dict(ok=True)

    def set(self, **v):
        if 'coat' in v:
            assert self.vacuum == 'vented' and v['coat'] in ('none', 'au', 'pt', 'c')
            self.coat, self.prints = v.pop('coat'), []
            if not v:
                self.net += .15
                self.actions += 1
                return dict(ok=True, applied=dict(coat=self.coat), errors={})
        return super().set(**v)

    def world(self, x, y):
        a = self._world(x, y)
        for X, Y in ((0., -10.),):                               # squares, upright and on their corner: edges in all directions, for column.py
            near = (abs(x - X) < 40) & (abs(y - Y) < 35) & (self.fine and self.kind != 'bare')
            if near.any():
                p, q = x - X + 200, y - Y + 200
                i = (np.floor(p / 16) + np.floor(q / 16)) % 2 > 0
                p, q = abs(p % 16 - 8), abs(q % 16 - 8)
                a = np.where(near, np.where(np.where(i, np.maximum(p, q) < 4, p + q < 5.6), .75, .3), a).astype('f')
        return a

    def comb(self, a, x, y):
        """Fingers as on the real pictures of 17 December: pairs, 3.9 um wide, with a gap of 1.1 to 2 um that holds the grain."""
        for x0, x1, left in ((64, 165, True), (-213, -114, False)):
            box = (x > x0) & (x < x1) & (y > -95) & (y < 108)
            a[box] = .28
            q = (y + 95) % 14
            for lo, short in ((0., 0 if left else 6), (3.9 + self.width, 6 if left else 0)):
                a[box & (q > lo) & (q < lo + 3.9) & (x > x0 + short) & (x < x1 - 6 + short)] = .62
        a[np.hypot(x - self.at[0], y - self.at[1]) < self.size / 2] = 1.3
        return a

    def _world(self, x, y):
        if self.task == 'gap-particle':
            return self.comb(super().world(x, y) * .7 + .25, x, y)
        if self.kind != 'bare':
            return super().world(x, y)
        a = np.full(x.shape, .2, np.float32)
        a[np.hypot(x - self.at[0], y - self.at[1]) < self.size / 2] = .9
        return a

    def submit(self, x=None, y=None, value=None):
        if self.task == 'cone-angle':
            self.sent = dict(correct=False, reason='outside the tolerance')
        elif self.task.startswith('particle'):
            ok = abs(value / (self.size * UM) - 1) < .04 if value else math.hypot(x - self.target[0], y - self.target[1]) < 2e-6
            self.sent = dict(correct=bool(ok), reason='correct' if ok else 'value out of tolerance')
        else:
            super().submit(x, y, value)
            off = 119 * max(abs(self.c['stigX'] + self.stig[0]), abs(self.c['stigY'] + self.stig[1]))
            if self.fine and off + self.sent['defocus'] > 1.5 * 24.3e3 / self.c['mag']:
                self.sent.update(correct=False, sharp=False)
        return self.sent


class Server:
    def __init__(self, seed=0, busy_every=0, open_before=()):
        self.seed, self.busy_every, self.n, self.sessions, self.log = seed, busy_every, 0, {}, []
        self.status = {k: 'available' for k in SPEC}
        self.other = {f'other{i}': q for i, q in enumerate(open_before)}
        self.tries, self.cut, self.left, self.refuse = 0, None, 3, None

    def entry(self, name):
        task = name.split('hunt-')[1]
        practice = name.startswith('try-')
        spec, kind, tol = SPEC[task]
        return dict(id=name, title=('Practice (0 points) · ' if practice else 'SEM Defect Hunt · ') + task, brief='x', specimen=spec, answer=kind,
                    timing='wall', restart=True, answer_format=dict(type=kind, tolerance=tol, fields=[dict(name=n, unit='m') for n in 'xy'] if kind == 'locate'
                    else [dict(name='value', unit='SI')]), budget=dict(time=1200., actions=420, attempts=3), locked=['autoFocus'],
                    scoring=dict(formula='0' if practice else 'base * q'), start=dict(controls={}), clock=dict(mode='simulated', scale=1.),
                    status=self.status[task], attempts_left=self.left)

    def __call__(self, req):
        path, body = req.url.path, json.loads(req.content or b'{}')
        self.log.append((req.method, path))
        self.n += 1
        if self.cut and path.endswith(self.cut[0]):              # the connection breaks, before or after the server did it
            when, self.cut = self.cut[1], None
            if when == 'after':
                self(req)
            raise httpx.ReadTimeout('cut', request=req)
        if self.busy_every and self.n % self.busy_every == 0:
            return httpx.Response(503, json=dict(detail='busy', code='busy'), headers={'retry-after': '0.01'})
        p = path.strip('/').split('/')
        ok = lambda d: httpx.Response(200, json=d)
        if p[1] == 'info':
            return ok(dict(limits=dict(sessions_per_operator=2)))
        if p[1] == 'me':
            return ok(dict(team='T', operator='o', kind='agent'))
        if p[1] == 'challenges':
            if req.method == 'GET':
                return ok(self.entry(p[2]))
            task = p[2].split('hunt-')[1]
            self.tries += 1
            sid = f's{self.tries}'
            for k in [k for k, q in self.sessions.items() if q.task == task]:
                if p[3] == 'start':                              # an open run: the same session again
                    return ok(dict(id=k, challenge=self.entry(p[2])))
                del self.sessions[k]
            self.sessions[sid] = Sample(task, self.seed + self.tries)
            self.status[task] = 'open'
            return ok(dict(id=sid, challenge=self.entry(p[2])))
        if len(p) == 2:
            rows = [dict(id=k, clock=dict(mode='simulated'), challenge='try-hunt-' + s.task) for k, s in self.sessions.items()]
            return ok(dict(sessions=rows + [dict(id=k, clock=dict(mode='simulated'), challenge=q) for k, q in self.other.items()]))
        if p[2] in self.other:
            return ok(dict(controls={}, run=dict(actions_used=1), t=0))
        s = self.sessions[p[2]]
        what = p[3]
        if what == 'state':
            d = s.state()
            d['run'].update(attempts_used=3 - self.left, timing='wall')
            return ok(d)
        if what == 'controls' and req.method == 'POST' and self.refuse in body['values']:
            v = {k: q for k, q in body['values'].items() if k != self.refuse}
            s.set(**v)
            return httpx.Response(422, json=dict(ok=False, applied=v, errors={self.refuse: 'no'}, code='instrument_refused', detail='x'))
        if what == 'controls':
            return ok(s.get() if req.method == 'GET' else s.set(**body['values']))
        if what == 'actions':
            return ok(s.act(body['name']))
        if what == 'readouts':
            return ok(s.readouts())
        if what == 'wait':
            return ok(dict(ok=True, controls=dict(s.c), **s.wait(body['seconds'])))
        if what == 'image':
            f = io.BytesIO()
            Image.fromarray(s.image()).save(f, 'PNG')
            return httpx.Response(200, content=f.getvalue())
        if what == 'submit':
            r = s.submit(**body['answer'])
            self.last = s
            self.left -= 1
            if r['correct']:
                self.status[s.task] = 'solved'
                del self.sessions[p[2]]
            return ok(dict(dict(reason='correct' if r['correct'] else 'wrong', attempts_left=self.left, status=self.status[s.task]), **r))
        if what == 'give-up':
            self.status[s.task] = 'abandoned'
            self.last = s
            del self.sessions[p[2]]
            return ok(dict(status='abandoned'))
        raise AssertionError(path)


def client(server):
    from practice_guard import PracticeClient
    c = PracticeClient('http://fake', 'k')
    c.gap = 0.
    c.http = httpx.Client(base_url='http://fake', transport=httpx.MockTransport(server))
    return c
