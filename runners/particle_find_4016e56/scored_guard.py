"""The only door to the server for scored hunts, and for rehearsals of the same program on the zero-point practice tasks.

One client belongs to one hunt. It starts that hunt once, talks only to the session of that hunt, sends one answer, and never gives up or
restarts a scored run. Checks before the start are strict. After the start the clock runs and cannot be taken back, so from then on only a
wrong hunt stops the program; everything else is a warning.
"""
import math
import time
from types import SimpleNamespace

import httpx
from semtwin import Client, Session, TwinError

URL = 'https://virtual-sem-hackathon.bracara-photonics.com'
TOLERANCE = {'particle-find': 2e-6, 'pad-crack': 1.5e-6, 'track-crack': .6e-6, 'track-short': .6e-6, 'patch-etched': 3e-6, 'gap-particle': .45e-6,
             'particle-size': .04, 'patch-unetched': .03, 'cone-angle': .1}
TASKS = tuple(TOLERANCE)


class Refused(RuntimeError):
    pass


def kind(task):
    return 'locate' if TOLERANCE[task] < 1e-3 else 'measure'


def differs(meta, task, scored):
    """What in the official description differs from what the program was written for."""
    a, b, s = meta.get('answer_format') or {}, meta.get('budget') or {}, meta.get('scoring') or {}
    want = {'x': 'm', 'y': 'm'} if kind(task) == 'locate' else {'value': 'SI'}
    bad = []
    bad += ['answer type'] if meta.get('answer') != kind(task) or a.get('type') != kind(task) else []
    bad += ['answer fields'] if {f['name']: f['unit'] for f in a.get('fields', [])} != want else []
    bad += ['tolerance'] if abs(a.get('tolerance', 0) / TOLERANCE[task] - 1) > 1e-6 else []
    bad += ['timing'] if meta.get('timing') != 'wall' or (meta.get('clock') or {}).get('mode') != 'simulated' else []
    bad += ['playtest'] if meta.get('playtest') else []
    if scored:
        bad += ['budget'] if (b.get('time'), b.get('actions'), b.get('attempts')) != (600., 150, 1) else []
        bad += ['scoring'] if (s.get('base'), s.get('t_ref')) != (1000., 900.) else []
        bad += ['title'] if 'practice' in str(meta.get('title', '')).lower() else []
    else:
        bad += ['not a zero-point task'] if not str(meta.get('title', '')).startswith('Practice (0 points)') or str(s.get('formula')) != '0' else []
    return bad


def stranger(me):
    """Why this key must not play scored hunts; empty when it may."""
    state = (me.get('competition') or {}).get('state', 'open')
    # The organisers (17 December, 17:28): every key of the team may be used by a program, human or agent.
    bad = [f'the competition is {state}'] if state != 'open' else []
    return bad


class Guard(Client):
    def __init__(self, key, task, scored, url=URL, timeout=180.):
        super().__init__(url, key, timeout)
        if task not in TOLERANCE:
            raise Refused(f'unknown hunt: {task}')
        self.task, self.scored, self.name = task, bool(scored), ('hunt-' if scored else 'try-hunt-') + task
        self.sid, self.starting, self.sent, self.ok_until, self.log = None, False, False, 0., None
        self.gap, self.last = 1 / 15, 0.                         # the server allows 20 requests per second

    def check(self, method, path):
        part = path.split('?')[0].strip('/').split('/')
        if method == 'GET' and path in ('/v1/info', '/v1/me', '/v1/challenges', '/v1/sessions', f'/v1/challenges/{self.name}'):
            return
        if method == 'POST' and path in self.starts() and self.starting:
            return
        if self.sid and part[:3] == ['v1', 'sessions', self.sid] and len(part) == 4:
            if method == 'GET' or (method == 'POST' and part[3] in ('controls', 'actions', 'wait')):
                return
            if method == 'POST' and part[3] == 'submit' and self.sent == 'now':
                return
            if method == 'POST' and part[3] == 'give-up' and not self.scored:
                return
        raise Refused(f'{method} {path}: not allowed')

    def starts(self):
        return [f'/v1/challenges/{self.name}/{q}' for q in (('start',) if self.scored else ('start', 'restart'))]

    def request(self, method, path, **kw):
        """Repeated only as the API reference says: after 429 rate_limited and 503 the server did nothing. After a broken connection only
        harmless requests are repeated: reading, waiting, setting controls (absolute values). Start and submit have their own rules below."""
        self.check(method, path)
        last = path.rsplit('/', 1)[-1]
        repeat = method == 'GET' or last in ('controls', 'wait')
        for attempt in range(7):
            time.sleep(max(0., self.last + self.gap - time.perf_counter()))
            t0 = self.last = time.perf_counter()
            code = 'connection'
            try:
                r = super().request(method, path, **kw)
                code = 'ok'
                return r
            except TwinError as e:
                code = e.code or e.status
                if e.code == 'instrument_refused' and last == 'controls' and isinstance(e.detail, dict) and e.detail.get('applied'):
                    print(f"  the instrument refused {e.detail.get('errors')} and applied the rest")
                    return SimpleNamespace(json=lambda d=e.detail: d)
                if not (e.status == 503 or (e.status == 429 and e.code != 'session_limit')) or attempt == 6:
                    raise
                time.sleep(min(e.retry_after or 2., 60.))
            except httpx.TransportError:
                if not repeat or attempt >= 3:
                    raise
                time.sleep(2. * 2 ** attempt)
            finally:
                if self.log:
                    self.log(dict(method=method, what=last, send=kw.get('json'), took=round(time.perf_counter() - t0, 3), result=code))

    def ready(self, resume=False):
        """Only reads. Raises Refused when this hunt cannot or must not be started now."""
        me = self.me()
        if self.scored and stranger(me):
            raise Refused('; '.join(stranger(me)))
        meta = self.challenge(self.name)
        if meta.get('id') != self.name:
            raise Refused(f"the server answered with {meta.get('id')}")
        bad = differs(meta, self.task, self.scored)
        if bad:
            raise Refused(f"the official description of {self.name} has changed: {', '.join(bad)}")
        status, mine = meta.get('status'), [s for s in self.sessions()]
        ours = [s for s in mine if (s.challenge['id'] if isinstance(s.challenge, dict) else s.challenge) == self.name]
        if len(mine) > len(ours):
            raise Refused('another session is open with this key (sandbox, practice or another hunt). Close it first')
        if resume:
            if status != 'open' or len(ours) != 1:
                raise Refused(f'{self.name} is not open, there is nothing to resume (status: {status})')
        elif status == 'open' or ours:
            raise Refused(f'{self.name} is already open' + ('. To go on with it, use --resume' if self.scored else ''))
        elif self.scored and (status != 'available' or meta.get('attempts_left') != 1):
            raise Refused(f'{self.name} cannot be started (status: {status}, attempts left: {meta.get("attempts_left")})')
        elif status == 'locked':
            raise Refused(f'{self.name} is locked: the server wants the one before it finished first')
        return me, meta

    def allow(self, name, seconds=120.):
        """Called after the person has confirmed this very hunt."""
        if name != self.name:
            raise Refused('the confirmation was for another hunt')
        self.ok_until = time.monotonic() + seconds

    def begin(self, resume=False):
        if self.sid:
            raise Refused('already started')
        _, meta = self.ready(resume)                             # again: something may have changed while the person was typing
        if time.monotonic() > self.ok_until:
            raise Refused('not confirmed, or confirmed too long ago')
        self.ok_until = 0.
        how = 'start' if self.scored or resume or meta.get('status') == 'available' else 'restart'
        self.starting = True
        try:
            for attempt in range(4):
                try:
                    r = self.request('POST', f'/v1/challenges/{self.name}/{how}').json()
                    break
                except httpx.TransportError:                     # did it arrive? The guide: start returns the same session again
                    if attempt == 3:
                        raise
                    time.sleep(1. + attempt)
                    if self.challenge(self.name).get('status') == 'open':
                        how = 'start'
        finally:
            self.starting = False
        got = r.get('challenge') if isinstance(r.get('challenge'), dict) else {'id': r.get('challenge')}
        if got.get('id') != self.name:
            raise Refused(f"the server opened {got.get('id')} instead of {self.name}. Nothing more was done")
        self.sid = str(r['id'])
        for k in ('answer', 'budget', 'clock'):
            if k in got and got[k] != meta.get(k):
                print(f'  warning: {k} in the start reply is {got[k]}')
        return Session(self, self.sid, got.get('clock') or meta['clock'], {**meta, **got}), meta

    def attempts(self, session):
        return (session.state().get('run') or {}).get('attempts_used')

    def finish(self, session, answer):
        """Send the answer, once. After a broken connection it is sent again only when the server shows the same open session with no
        attempt used, so that it cannot have arrived."""
        want = {'x', 'y'} if kind(self.task) == 'locate' else {'value'}
        most = .0006 if 'x' in want else math.pi / 2 if self.task == 'cone-angle' else .001
        if self.sent or session.id != self.sid:
            raise Refused('an answer was already sent')
        if set(answer) != want or not all(isinstance(v, (int, float)) and math.isfinite(v) and abs(v) <= most for v in answer.values()) \
                or not answer.get('value', 1) > 0:
            raise ValueError(f'impossible answer: {answer}')
        left, used = self.challenge(self.name).get('attempts_left'), self.attempts(session)
        if self.scored and (left, used) != (1, 0):
            raise Refused(f'the server shows attempts left {left}, used {used}, instead of 1 and 0. Nothing was sent')
        self.sent = 'now'
        try:
            for attempt in range(3):
                try:
                    return session.submit(**answer)
                except httpx.TransportError:
                    for k in range(5):
                        try:
                            now = self.challenge(self.name)
                            here = now.get('status') == 'open' and any(s.id == self.sid for s in self.sessions())
                            fresh = here and now.get('session') in (None, self.sid) and now.get('attempts_left') == left \
                                and used is not None and self.attempts(session) == used
                            break
                        except (httpx.TransportError, TwinError):
                            if k == 4:
                                raise
                            time.sleep(3.)
                    if now.get('status') == 'open' and not fresh:    # perhaps it arrived: never a second time
                        raise Refused('not clear whether the answer arrived. It was not sent again')
                    if not fresh:
                        return dict(correct=now.get('status') == 'solved', reason='the reply was lost, this is what the server shows',
                                    status=now.get('status'), score=now.get('score'), attempts_left=now.get('attempts_left'))
                    if attempt == 2:
                        raise
        finally:
            self.sent = 'done'


def table(c, scored=True):
    """{task: what the server says about it for this operator}. Only reads."""
    first = 'hunt-' if scored else 'try-hunt-'
    rows = {str(q.get('id')): q for q in c.challenges()}
    return {t: rows.get(first + t, {}) for t in TASKS}
