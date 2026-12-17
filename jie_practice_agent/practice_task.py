"""Play one PRACTICE task from start to answer.    python practice_task.py pad-crack
                                                python practice_task.py pad-crack --restart     (new sample, new time)

Tasks: pad-crack  track-crack  track-short  patch-etched  patch-unetched  gap-particle
Practice tasks always give zero points. The program refuses scored tasks, and sends an answer only after you type y.
All frames, the decisions and the verdict are saved in runs/<time>_<task>/.
"""
import argparse
import getpass
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image

from agent import defects, regions, tune
from agent.policy import Policy, lined_up

URL = os.environ.get('SEMTWIN_URL', 'https://virtual-sem-hackathon.bracara-photonics.com')
SURFACE = 82e-6             # in 15 zoomed practice frames the sharpest focus was 78-92 um above the stage working distance
DEPTH = 24.3e-3             # depth of focus x magnification [m], from the instrument panel: 61 um at 400x, 19 at 1200x, 6 at 4000x
# Large targets, no focusing. The server accepted pad-crack at 1400x with two focus values 68 um apart (15 and 17 December), and a focus
# sweep on the patch went 64 um wrong. Focusing cost up to 100 actions and charged the sample.
COARSE = ('patch-etched', 'patch-unetched', 'pad-crack')
TYPICAL = {'track-crack': 8., 'track-short': 8.}             # scores of the wire detector: noise reaches 7 to 8
CONFIRM = {'track-crack': 10., 'track-short': 10.}           # less than this after zooming in is 'unclear'
ZOOM = {'pad-crack': 1400, 'track-crack': 4000, 'track-short': 6000, 'gap-particle': 4000}


class Player:
    def __init__(self, s, task, out, budget, log=print):
        self.s, self.task, self.out, self.log = s, task, Path(out), log
        self.n, self.trace, self.budget = 0, [], budget
        self.now = {}                                            # the last value of every control that was set
        self.column = None                                       # what column.py measured in this run
        self.focus_place = None                                  # where the last focus sweep had a clear peak
        self.peak = 0.
        self.marks = []                                          # (x, y, half width, half height) of places scanned for focusing
        self.search = []                                         # the search frames, to find places to focus on
        self.writes = int((s.state().get('run') or {}).get('actions_used') or 0)        # a continued run has used some already

    # ---- microscope, with counting and saving
    def __getattr__(self, name):
        return getattr(self.s, name)

    def unmarked(self, hits):
        """Without the hits on places that focusing has darkened."""
        return [f for f in hits if not any(abs(f.x - x) < w + .5e-6 and abs(f.y - y) < h + .5e-6 for x, y, w, h in self.marks)]

    def set(self, **v):
        if self.writes >= self.budget['actions'] - 3:
            raise RuntimeError('almost no actions left')
        self.writes += 1
        r = self.s.set(**v)
        self.now.update(v)
        if self.now.get('reduced') and {'stageX', 'stageY', 'mag', 'rsize'} <= set(self.now):
            w = .127 / self.now['mag'] * self.now['rsize'] / 200
            self.marks.append((self.now['stageX'], self.now['stageY'], w, .75 * w))
        if r.get('errors'):
            raise RuntimeError(f"refused controls: {r['errors']}")
        return r

    def frame(self, **v):
        if v:
            self.set(**v)
            self.s.wait(.25)                                    # the image settles after a stage move
        img, ro = self.s.acquire()
        name = f"{self.n:02d}_{ro['mag']:.0f}x.png"
        Image.fromarray(img).save(self.out / name)
        (self.out / name).with_suffix('.json').write_text(json.dumps(ro, default=float))
        self.n += 1
        return img, ro, name

    def acquire(self):                                          # used by agent.tune
        return self.frame()[:2]

    def note(self, text, **kw):
        self.trace.append(dict(what=text, **kw))
        self.log(f'  {text} ' + ' '.join(f'{k}={v}' for k, v in kw.items()))

    # ---- the steps
    def level(self):
        """Untilt, unrotate, centre, and choose the beam that worked in the sandbox."""
        wd = self.s.state()['readouts']['stage']['wd']
        self.wd, self.focus, self.focused_at = wd, wd - SURFACE, 0.
        if self.column:                                          # column.py has just measured it: only a fine focus scan is left
            self.focus, self.focused_at = wd + (self.column['f0'] - 88) * 1e-6, 1400.
        self.set(tilt=0., rot=0., srot=0., bsX=0., bsY=0., stigX=0., stigY=0., stageX=0., stageY=0., mag=100., res='1024x768',
                 dwell=1e-6, reduced=False, detector='bse', hv=5000., spot=5, contrast=76., brightness=45., focus=self.focus)
        for _ in range(30):
            st = self.s.wait(.5)['readouts']['stage']
            if max(abs(st.get('tilt') or 0), abs(st.get('rot') or 0), abs(st['x']), abs(st['y'])) < 1e-4:
                break
        else:
            raise RuntimeError(f'the stage did not reach the level position: {st}')
        tried = []
        self.note('electron source', beam=tune.align_gun(self, tried=tried))
        self.trace[-1]['tried'] = tried                          # kept in result.json, to learn how the beam depends on the settings

    def beside(self, x, y, mag, avoid=()):
        """A place near the target with strong edges, to focus on. Focusing scans one spot again and again and charges it: in a real
        run this left a black square on the break, and the break was not recognised any more."""
        half = .127 / mag / 8                                    # half the side of the scanned square (25 % of the frame)
        best = (0., x, y)
        for img, ro in self.search:
            px, st = ro['pixel'], ro['stage']
            u, v = 512 - (x - st['x']) / px, 384 - (y - st['y']) / px
            if not (0 <= u < 1024 and 0 <= v < 768):
                continue
            a = cv2.GaussianBlur(regions.deflash(img).astype(np.float32) / 65535, (0, 0), 1.2)
            g = cv2.Sobel(a, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(a, cv2.CV_32F, 0, 1) ** 2
            k = max(5, int(2 * half / px))
            e = cv2.blur(g, (k, max(5, int(.75 * k))))
            vv, uu = np.mgrid[:768, :1024]
            r = np.maximum(abs(uu - u), abs(vv - v)) * px
            far = 25e-6 if self.task in ('track-crack', 'track-short', 'gap-particle') else 150e-6      # the sample is level
            ok = (r > 2 * half + 2e-6) & (r < 2 * half + far) & (uu > k) & (uu < 1024 - k) & (vv > k) & (vv < 768 - k)
            for ax, ay in avoid:
                ok &= np.maximum(abs(st['x'] - (uu - 512) * px - ax), abs(st['y'] - (vv - 384) * px - ay)) > 2 * half + 2e-6
            if ok.any():
                e = np.where(ok, e, 0)
                q = np.argmax(np.where(e > .9 * e.max(), 1 / (1e-6 + r), 0))      # of the good places the nearest one
                vq, uq = np.unravel_index(q, e.shape)
                if e[vq, uq] > best[0]:
                    best = (float(e[vq, uq]), *defects.stage(int(uq), int(vq), ro))
        return best[1], best[2]

    def spots(self, x, y, mag):
        """Places along the wires or fingers that look the same, so that no spot is scanned twice in a row. None for other patterns."""
        name = {'track-crack': 'm4', 'track-short': 'm3', 'gap-particle': 'combs'}.get(self.task)
        if name is None:
            return None
        b = self.reg[name]
        if isinstance(b, list):
            b = min(b, key=lambda q: abs((q[0] + q[2]) / 2 - x))
        k, side = (1, .127 / mag * .25 * .75) if self.task == 'track-crack' else (0, .127 / mag * .25)
        lo, hi = b[k] + side + 3e-6, b[k + 2] - side - 3e-6
        step, at = side + 1e-6, (x, y)[k]
        line = [at + i * step for i in sorted(range(-12, 13), key=abs) if abs(i) >= 2 and lo < at + i * step < hi][:13]
        if len(line) < 4:
            return None
        return [(x, q) if k else (q, y) for q in line]

    def refocus_for(self, x, y, mag):
        """Focus only when the depth of focus is smaller than what we know about the height.
        The sandbox gave 78-92 um above the stage, but the blur of the wires in a real run points to about 50. So +-45 um until focused."""
        if self.task in COARSE:
            return
        known = 45e-6 if not self.focused_at else DEPTH / self.focused_at
        if DEPTH / mag > known or mag < 1.5 * self.focused_at:
            return
        half = 60e-6 if not self.focused_at else max(8e-6, 1.5 * known)
        before, tried = self.focus, []
        for k in range(3):
            fx, fy = (x, y) if k == 2 else self.beside(x, y, mag, tried)      # the target itself only when nothing else works
            tried.append((fx, fy))
            spots = self.spots(x, fy if self.task == 'gap-particle' else y, mag) if k == 0 else None
            marks = list(self.marks)
            self.set(stageX=fx, stageY=fy, mag=mag)
            self.s.wait(.25)
            self.focus = tune.focus(self, before, half, 13 if half > 50e-6 else 9, spots=spots)
            if k == 2:
                self.marks = marks                               # or the target would be ignored as a mark
            # Without edges in the small frame the blur of an edge outside leaks in and the picture looks sharper the worse the focus is.
            # That gives a smooth peak more than 100 um away, so a peak far from where the surface can be does not count.
            good = self.peak > (1.05 if half > 50e-6 else 1.03) and abs(self.focus - before) < 1.3 * half
            self.note('refocus', mag=round(mag), um_above_stage=round((self.wd - self.focus) * 1e6), peak=round(self.peak, 2), good=good)
            if good:
                self.focused_at, self.focus_place = mag, (fx, fy)
                return
            if self.writes + 45 > self.budget['actions']:
                break
        self.focus = before                                      # a flat curve says nothing: keep the old value

    def grey(self):
        img, _, _ = self.frame()
        return tune.brightness_contrast(self, img, self.s.get())

    def answer(self, f):
        return dict(value=f.size) if self.task == 'patch-unetched' else dict(x=f.x, y=f.y)

    def zoom(self, f):
        span = 110 if self.task == 'patch-etched' else 200           # pixels of the target; fewer = more depth of focus
        return ZOOM.get(self.task) or float(np.clip(.127 / 1024 * span / f.size, 450, 2500))

    def used(self):
        """Seconds as the server counts them (it leaves out waiting for its engine)."""
        return float((self.s.state().get('run') or {}).get('time_used') or 0)

    def check(self, f):
        """Centre on a candidate at higher magnification and look again. None when it is not confirmed."""
        mag = self.zoom(f)
        self.refocus_for(f.x, f.y, mag)
        img, ro, name = self.frame(stageX=f.x, stageY=f.y, mag=mag, focus=self.focus)
        return self.judge(f, img, ro, name)

    def judge(self, f, img, ro, name, what='check'):
        """The defect nearest to where it should be in a zoomed frame, or None."""
        got = self.unmarked([g for g in defects.find(self.task, img, ro, self.reg) if g.ok])
        row = lined_up([(g.x, g.y, g.snr) for g in got])
        near = [g for g, r in zip(got, row) if not r and np.hypot(g.x - f.x, g.y - f.y) < 1.5e-6 + .5 * f.size]
        drift = re.search(r'charge drift ([\d.]+) (nm|µm)', (ro.get('panel') or {}).get('stageMeta', ''))
        drift = float(drift[1]) * (1 if drift[2] == 'nm' else 1000) if drift else 0.
        if drift > 250:
            self.log(f'  WARNING: the sample is charged and the picture has moved by about {drift:.0f} nm. A fresh run (--restart) is better.')
        self.note(what, drift_nm=round(drift), frame=name, found=len(near), snr=round(near[0].snr, 1) if near else None)
        if not near:
            return None
        return near[0]

    def wire_spots(self, x, y, mag):
        """Fresh 25% scan windows inside the current wire strip, within one field of the hit."""
        box = self.reg.get('m3' if self.task == 'track-short' else 'm4')
        if box is None:
            return []
        width = .127 / mag
        dx, dy = width / 4, .75 * width / 4
        slots = []
        for i in range(-4, 5):
            for j in range(-5, 6):
                u, v = x + i * (dx + 1e-6), y + j * (dy + 1e-6)
                r = np.hypot(u - x, v - y)
                if (max(dx, dy) <= r <= width and box[0] + dx < u < box[2] - dx
                    and box[1] + dy < v < box[3] - dy):
                    slots.append((r, u, v))
        return [(u,v) for _,u,v in sorted(slots)]

    def final(self, f):
        """Last picture before the answer: focus checked at this place, and the defect seen again. Returns (defect, all good, not seen)."""
        mag = self.zoom(f)
        fine = DEPTH / mag < 20e-6 and self.task not in COARSE
        for attempt in (0, 1):
            wire = self.task in ('track-crack', 'track-short')
            sharp = not (wire and fine)
            if fine and self.writes + 12 < self.budget['actions']:
                spots = None
                if wire:
                    local = self.wire_spots(f.x, f.y, mag)
                    stale = self.focus_place and np.hypot(self.focus_place[0] - f.x, self.focus_place[1] - f.y) > .127 / mag
                    if len(local) >= 5:
                        spots = local[5:10] if attempt and len(local) >= 10 else local[:5]
                        fx, fy = spots[0]
                    elif self.focus_place and not stale:
                        fx, fy = self.focus_place
                    else:
                        return f, False, False
                    if not attempt and stale and self.column and self.column.get('ok'):
                        self.focus = self.wd + (self.column['f0'] - 88) * 1e-6
                else:
                    fx, fy = self.focus_place or self.beside(f.x, f.y, mag)
                marks = list(self.marks)
                self.set(stageX=fx, stageY=fy, mag=mag, focus=self.focus)
                self.s.wait(.25)
                self.focus, sharp = tune.focus_check(self, self.focus, .6 * DEPTH / mag,
                                                     spots=spots or self.spots(f.x, fy if self.task == 'gap-particle' else f.y, mag))
                if np.hypot(fx - f.x, fy - f.y) < f.size:
                    self.marks = marks                           # scanned on the target itself: that is no reason to ignore the target
            img, ro, self.view = self.frame(stageX=f.x, stageY=f.y, mag=mag, focus=self.focus)
            g = self.judge(f, img, ro, self.view, 'final')
            good = bool(g and sharp and g.snr >= max(CONFIRM.get(self.task, 0.), .5 * f.snr * (f.zoomed is True)))
            if good or self.writes + 14 > self.budget['actions']:
                break
        self.trace[-1].update(sharp=sharp, good=good)
        if g and f.zoomed is True:
            g.x, g.y, g.size = (g.x + f.x) / 2, (g.y + f.y) / 2, (g.size + f.size) / 2     # two looks are better than one
        return g or f, good, g is None

    def play(self):
        self.level()
        img = self.grey()
        ro = self.s.readouts()
        find, _, _ = regions.TASKS[self.task]
        self.reg = regions.locate(find, img, ro)
        tiles, mag = regions.plan(self.task, img, ro)
        self.note('regions found', frames=len(tiles), mag=mag)
        self.set(stageX=tiles[0][0], stageY=tiles[0][1], mag=mag)
        # No focus sweep here: it costs 16 actions and the search works without it (12 of 12 in two tasks, also with 45 um error).
        # policy.py asks for one when there is evidence: a blurred frame, nothing found, or a fine focus far from the one used here.
        self.grey()
        p = self.policy = Policy(tiles, seconds=self.budget['time'], actions=self.budget['actions'],
                                 typical=TYPICAL.get(self.task, 15.))
        p.zoom_focused = DEPTH / ZOOM.get(self.task, 1500.) > 20e-6
        search_focus = self.focus
        finals = 0
        seen = {}                                               # hit -> what the detector said about it
        while True:
            a = p.next(self.used(), self.budget['actions'] - self.writes)
            if a.do == 'look':
                x, y = a.tile
                img, ro, name = self.frame(stageX=x, stageY=y, mag=mag, focus=self.focus)
                good = self.unmarked([f for f in defects.find(self.task, img, ro, self.reg) if f.ok])
                self.search = (self.search + [(img, ro)])[-20:]
                sharp = None
                if self.task in ('track-crack', 'track-short'):                    # tiles alike, so their sharpness can be compared
                    b = defects.clip_box(self.reg['m4' if self.task == 'track-crack' else 'm3'], ro, img.shape, 6)
                    sharp = tune.sharpness(img[b[1]:b[3], b[0]:b[2]]) if b else None
                p.saw(a.tile, [(f.x, f.y, f.snr) for f in good], sharp)
                seen.update({(f.x, f.y): f for f in good})
                self.note('look', why=a.why, frame=name, x_um=round(x * 1e6), y_um=round(y * 1e6), scores=[round(f.snr) for f in good[:5]])
            elif a.do == 'zoom':
                self.note('zoom', why=a.why)
                f = seen[a.hit.x, a.hit.y]
                g = self.check(f)
                if g:
                    g.zoomed = True
                word = 'no' if not g else 'yes' if g.snr >= CONFIRM.get(self.task, 0.) else 'unclear'
                p.checked(a.hit, word, *((g.x, g.y, g.size) if g else ()))
                seen[a.hit.x, a.hit.y] = g or f
                if word != 'yes' and abs(self.focus - search_focus) > .75 * DEPTH / mag:
                    self.note('search again', focus_moved_um=round((self.focus - search_focus) * 1e6))
                    p.search_was_blurred()
                    search_focus = self.focus
            elif a.do == 'refocus':
                self.focus = search_focus = tune.focus(self, self.focus, 60e-6, 13)
                self.focused_at = mag
                self.note('refocus', why=a.why, um_above_stage=round((self.wd - self.focus) * 1e6))
                p.refocused()
            else:
                self.note(a.do, why=a.why, sure=a.sure)
                if a.hit is None:
                    return None, False
                f = seen[a.hit.x, a.hit.y]
                f, good, gone = self.final(f)
                if gone and finals < 3 and p.room(self.used(), self.budget['actions'] - self.writes):
                    finals += 1                                  # the last look did not show it: not an answer, go on searching
                    p.checked(a.hit, 'no')
                    self.note('not there', why='the last look refuted it')
                    continue
                return f, bool(a.sure and good)


def show(out, name, task):
    """Save a clear copy of the last frame with a cross at the answer, and open it on a Mac."""
    if not name:
        return
    a = cv2.GaussianBlur(regions.deflash(np.asarray(Image.open(out / name)).astype(np.uint16)).astype(np.float32), (0, 0), 1.2)
    lo, hi = np.percentile(a, (.5, 99.5))
    v = cv2.cvtColor(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for r in (90, 91):
        cv2.circle(v, (512, 384), r, (0, 200, 255), 1, cv2.LINE_AA)            # around the answer, so that the defect stays visible
    cv2.putText(v, task, (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 200, 255), 2, cv2.LINE_AA)
    f = out / 'look_here.png'
    cv2.imwrite(str(f), v)
    print(f'Look at {f.resolve()}')
    if sys.platform == 'darwin' and sys.stdin.isatty():
        subprocess.run(['open', str(f)], check=False)


def name_of(s):
    what = s.challenge['id'] if isinstance(s.challenge, dict) else s.challenge
    return what or 'sandbox'


def check_free(c, ask, looks=4, pause=2.):
    """Is another program working with this key? Only reads. Comes before anything is started, continued, restarted or ended.

    A session whose controls, action count or microscope clock change while we only watch is in use: stop. One that does not change may
    still belong to a program that is thinking, so a person has to say that it is free. No open session: nothing to ask."""
    def seen(s):
        q = s.state() or {}
        clock = s.clock.get('mode') if isinstance(getattr(s, 'clock', None), dict) else 'simulated'
        return json.dumps([q.get('controls'), (q.get('run') or {}).get('actions_used'), q.get('t') if clock == 'simulated' else None],
                          sort_keys=True, default=str)

    open_now = c.sessions()
    if not open_now:
        return
    print(f'Open with this key: {", ".join(map(name_of, open_now))}. Watching for {(looks - 1) * pause:.0f} s whether they are in use ...')
    first = {s.id: seen(s) for s in open_now}
    for _ in range(looks - 1):
        time.sleep(pause)
        now = c.sessions()
        if {s.id for s in now} != set(first):
            raise SystemExit('A session was opened or closed while watching: another program is using this key. Nothing was touched.')
        for s in now:
            if seen(s) != first[s.id]:
                raise SystemExit(f'{name_of(s)} is IN USE by another program right now. Nothing was touched. Wait until it has finished.')
    print('No change, but a program may be pausing to think.')
    if ask('Are you sure that nobody (a teammate, another Terminal window) is using this key? [y/N] ').strip().lower() != 'y':
        raise SystemExit('Nothing was touched.')


def make_room(c, ask):
    """The server allows two open sessions per key. Offer to end a practice one; scored runs are never touched."""
    for s in c.sessions():
        if len(c.sessions()) < 2:
            return
        what = s.challenge['id'] if isinstance(s.challenge, dict) else s.challenge
        if what is None:
            if ask('Two sessions are open. Close the practice sandbox? [y/N] ').strip().lower() == 'y':
                s.close()
        elif what.startswith('try-'):
            print(f'Two sessions are open. One is the practice run {what}; perhaps another program uses it.')
            if ask('End it? It is worth zero points and can be started again later. [y/N] ').strip().lower() == 'y':
                s.give_up()
    if len(c.sessions()) >= 2:
        raise SystemExit('Still two sessions open, so nothing was started. Finish or end one of: '
                         + ', '.join(str(s.challenge or 'sandbox') for s in c.sessions()))


def run(c, task, ask=input, restart=False):
    name = 'try-hunt-' + task
    meta = c.challenge(name)
    if not name.startswith('try-') or str(meta['scoring']['formula']) != '0':
        raise SystemExit('This is not a zero-point practice task. Nothing was started.')
    check_free(c, ask)
    old = [s for s in c.sessions() if s.challenge == name]
    if restart and (old or meta.get('status') != 'available'):
        if not old:
            make_room(c, ask)
        from semtwin import Session
        r = c.request('POST', f'/v1/challenges/{name}/restart').json()
        s = Session(c, r['id'], r['challenge']['clock'], r['challenge'])
        print('New practice run with a new sample.')
    elif old:
        s = old[0]
        left = meta['budget']['time'] - ((s.state().get('run') or {}).get('time_used') or 0)
        print(f'Continuing the open practice run, {left:.0f} s left.')
        if left < 120:
            raise SystemExit(f'Too little time left in this run. Use:  python practice_task.py {task} --restart')
    else:
        if meta.get('status', 'available') not in ('available', 'open'):
            raise SystemExit(f"This practice run is over ({meta['status']}). For a new sample:  python practice_task.py {task} --restart")
        make_room(c, ask)
        s = c.start(name)
    out = Path('runs') / f'{time.strftime("%m%d_%H%M%S")}_{task}'
    out.mkdir(parents=True)
    p, verdict, f, sure, used = Player(s, task, out, meta['budget']), None, None, False, {}
    try:
        f, sure = p.play()
        used = (s.state().get('run') or {})
        print(f"time counted by the server: {used.get('time_used')} s, actions: {used.get('actions_used', p.writes)}")
        if f is None:
            print('No defect found. Nothing is sent.')
        else:
            print(f"Answer ({'sure' if sure else 'NOT sure'}): {p.answer(f)}")
            show(out, getattr(p, 'view', None), task)
            if ask('Send this answer to the PRACTICE task to get the verdict? [y/N] ').strip().lower() == 'y':
                verdict = s.submit(**p.answer(f))
                print('Verdict:', verdict)
    finally:
        (out / 'result.json').write_text(json.dumps(dict(task=name, trace=p.trace, found=asdict(f) if f else None, confirmed=sure,
                                                         writes=p.writes, seconds=used.get('time_used'), verdict=verdict), indent=1, default=float))
        print('Saved in', out)
    return verdict
