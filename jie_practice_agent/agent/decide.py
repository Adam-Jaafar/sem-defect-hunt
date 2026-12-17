"""JIE: what to do next.

Two rules, both derived from the score  1000 * q * exp(-t / t_ref)  with 0 for a wrong answer:

1. Next action = highest (chance to find the target) / (seconds it costs). This is the optimal order for a search
   with known chances and costs. "Look at the next tile" and "zoom in on candidate k" compete in one list.
2. Spend dt more seconds only if it raises the chance of being right by more than the factor exp(dt / t_ref).
   With t_ref = 300 s, 10 s cost 3.3 %. So a check that can turn 60 % into 95 % is always worth it, and a second
   check at 97 % is not.
3. A defect is rare. Objects that repeat belong to the design and go to the end of the list (detect.lookalikes).
4. Nothing convincing after all tiles? Search once more at higher magnification; rule 2 says the time is worth it.
A wrong answer scores 0 and so does giving up: when time or tiles run out, submit the best candidate.
"""
import math
import time as _time

from . import detect, measure, search, tune


class Agent:
    def __init__(self, spec, order='centre_out', verify=True, tune_when='late', rarity=True, second_pass=True,
                 log=None):
        self.spec, self.order, self.do_verify, self.tune_when = spec, order, verify, tune_when
        self.rarity, self.second_pass, self.mag = rarity, second_pass, spec.survey_mag
        self.cands, self.trace, self.log, self.empty = [], [], log, []
        self.cost_tile, self.cost_verify = 2.0, 4.0            # seconds; replaced by measured values during the run

    # ---- rule 2
    def worth(self, p_now, p_after, dt):
        return p_after * math.exp(-dt / self.spec.t_ref) > p_now

    def now(self, s):
        """Seconds used, as the server counts them."""
        run = s.state().get('run') or {}
        t = run.get('time_used')
        return float(t) if t is not None else _time.time() - self.t0

    def note(self, what, **kw):
        self.trace.append(dict(action=what, **kw))
        if self.log:
            self.log(f'{what:9s} ' + ' '.join(f'{k}={v}' for k, v in kw.items()))

    def prepare(self, s):
        """Contrast, then focus on a place with edges. Focus starts from the working distance that the stage reports."""
        sp = self.spec
        ro = s.readouts()
        ctl = s.get()
        s.set(mag=sp.survey_mag, detector=sp.detector, stageX=0.0, stageY=0.0, dwell=1e-6, reduced=False,
              focus=ro['stage']['wd'])
        img, ro = s.acquire()
        img = tune.brightness_contrast(s, img, ctl)
        self.f, self.ctl = ro['stage']['wd'], ctl
        if self.tune_when == 'early':
            u, v = tune.edge_spot(img)
            x, y = detect.to_stage(u, v, ro)
            s.set(stageX=x, stageY=y, mag=1000)
            self.f = tune.focus(s, self.f, 0.3e-3)
            st = tune.stigmate(s, ctl)
            self.f = tune.focus(s, self.f, 0.06e-3, 7)
            self.note('tune', focus_mm=round(self.f * 1e3, 3), stig=[round(a, 2) for a in st])

    def add(self, c):
        sep = 0.02 * 0.127 / self.spec.survey_mag
        if all(math.hypot(c.x - o.x, c.y - o.y) > sep for o in self.cands + self.empty):
            self.cands.append(c)

    def look(self, s, tile):
        s.set(mag=self.mag, stageX=tile[0], stageY=tile[1])
        s.wait(0.25)                                             # the image settles after a stage move
        img, ro = s.acquire()
        found = detect.propose(img, ro, self.spec, self.rarity)
        for c in found:
            self.add(c)
        self.note('look', x_um=round(tile[0] * 1e6), y_um=round(tile[1] * 1e6), found=len(found))

    def check(self, s, c):
        """Zoom in on a candidate, centre it and judge it again."""
        s.set(stageX=c.x, stageY=c.y, mag=self.spec.verify_mag)
        s.wait(0.25)
        img, ro = s.acquire()
        v = detect.verify(img, ro, self.spec)
        self.cands.remove(c)
        if v is None:
            self.empty.append(c)
            self.note('check', result='nothing there')
            return
        self.cands.append(v)
        self.note('check', result=v.why, p=round(v.p, 2))

    def run(self, s):
        sp = self.spec
        self.t0 = _time.time()
        self.prepare(s)
        todo = search.ORDERS[self.order](search.tiles(self.mag, sp.half_range))
        total = len(todo)
        while True:
            t = self.now(s)
            best = max(self.cands, key=lambda c: c.p * (1 if c.verified else 0.8), default=None)
            open_ = [c for c in self.cands if not c.verified]
            if t > 0.9 * sp.time_budget:
                break
            if best and (best.verified or not self.do_verify):
                if not self.worth(best.p, 0.97, self.cost_verify) or not self.do_verify:
                    break
            # rule 1: chance per second
            left = max(0.02, 1 - sum(c.p for c in self.cands))
            options = [(left / max(1, len(todo)) / self.cost_tile, 'look', todo[0])] if todo else []
            options += [(c.p / self.cost_verify, 'check', c) for c in open_]
            weak = best is None or best.p < 0.6
            if not todo and weak and self.second_pass and self.mag == sp.survey_mag and max(
                    (c.p for c in open_), default=0) < 0.1:
                self.mag = 2.5 * sp.survey_mag
                todo = search.ORDERS[self.order](search.tiles(self.mag, sp.half_range))
                total += len(todo)
                self.note('again', mag=self.mag, tiles=len(todo))
                continue
            if not options:
                break
            _, what, arg = max(options, key=lambda o: o[0])
            if what == 'look':
                todo.pop(0)
                self.look(s, arg)
                self.cost_tile = 0.5 * self.cost_tile + 0.5 * (self.now(s) - t)
            else:
                self.check(s, arg)
                self.cost_verify = 0.5 * self.cost_verify + 0.5 * (self.now(s) - t)
        self.tiles_used = total - len(todo)
        if best is None:
            self.note('stop', reason='no candidate')
            return None
        return self.finish(s, best)

    def finish(self, s, c):
        """Centre, make sure it is large and sharp enough, then answer."""
        mag = min(50000.0, max(self.spec.verify_mag, 0.127 / 1024 * 60 / max(c.size, 1e-7)))
        s.set(stageX=c.x, stageY=c.y, mag=mag)
        if self.do_verify:
            if self.tune_when == 'late':
                self.f = tune.focus(s, self.f, 0.15e-3, 9)
                tune.stigmate(s, self.ctl)
            self.f = tune.focus(s, self.f, 0.04e-3, 5)
        s.wait(0.25)
        img, ro = s.acquire()
        v = detect.verify(img, ro, self.spec) or c
        if self.spec.kind == 'measure':
            u, w = 512 - (v.x - ro['stage']['x']) / ro['pixel'], 384 - (v.y - ro['stage']['y']) / ro['pixel']
            d, err = measure.diameter(img, ro, u, w, v.size / ro['pixel'] / 2)
            d = d or v.size
            self.note('measure', um=round(d * 1e6, 3), err_um=round((err or 0) * 1e6, 3))
            return s.submit(value=d)
        s.set(stageX=v.x, stageY=v.y)
        self.note('submit', x_um=round(v.x * 1e6, 2), y_um=round(v.y * 1e6, 2), p=round(v.p, 2))
        return s.submit(x=v.x, y=v.y)
