"""The only door to the server: zero-point practice tasks, and nothing else.

Every request passes `check`. Scored tasks (hunt-*) cannot be read, started or answered from here, sandbox sessions cannot be opened
or closed, and sessions of other programs can only be looked at. Answers go only to runs that this program started.
"""
import re
import time
from types import SimpleNamespace

import httpx
from semtwin import Client, Session, TwinError

PRACTICE = re.compile(r'try-hunt-[a-z-]+')


class Refused(RuntimeError):
    pass


def is_practice(entry):
    return bool(PRACTICE.fullmatch(str(entry.get('id', '')))) and str(entry.get('title', '')).startswith('Practice (0 points)') \
        and str((entry.get('scoring') or {}).get('formula', '0')) == '0'


TOLERANCE = {'particle-find': 2e-6, 'pad-crack': 1.5e-6, 'track-crack': .6e-6, 'track-short': .6e-6, 'patch-etched': 3e-6, 'gap-particle': .45e-6,
             'particle-size': .04, 'patch-unetched': .03, 'cone-angle': .1}


def changed(meta):
    """What in the official description differs from what the agents were written for (units, fields, clock)."""
    task, a = meta['id'].removeprefix('try-hunt-'), meta.get('answer_format') or {}
    kind = 'locate' if TOLERANCE.get(task, 1) < 1e-3 else 'measure'
    want = {'x': 'm', 'y': 'm'} if kind == 'locate' else {'value': 'SI'}
    bad = [] if task in TOLERANCE else ['unknown task']
    bad += ['answer type'] if meta.get('answer') != kind or a.get('type') != kind else []
    bad += ['answer fields'] if {f['name']: f['unit'] for f in a.get('fields', [])} != want else []
    bad += ['tolerance'] if abs(a.get('tolerance', 0) / TOLERANCE.get(task, 1) - 1) > 1e-6 else []
    bad += ['timing'] if meta.get('timing') != 'wall' or (meta.get('clock') or {}).get('mode') != 'simulated' else []
    bad += ['playtest'] if meta.get('playtest') else []
    return bad


class PracticeClient(Client):
    def __init__(self, url, key, timeout=180., log=None):
        super().__init__(url, key, timeout)
        self.allowed, self.mine, self.log = set(), set(), log
        self.gap, self.last = 1 / 15, 0.                         # the server allows 20 requests per second

    def check(self, method, path):
        part = path.split('?')[0].strip('/').split('/')
        if method == 'GET' and path in ('/v1/info', '/v1/me', '/v1/challenges', '/v1/sessions'):
            return
        if part[:2] == ['v1', 'challenges'] and len(part) >= 3 and PRACTICE.fullmatch(part[2]):
            if method == 'GET' and len(part) == 3:
                return
            if method == 'POST' and part[3:] in (['start'], ['restart']) and part[2] in self.allowed:
                return
        if part[:2] == ['v1', 'sessions'] and len(part) >= 3:
            if part[2] in self.mine and (method == 'GET' or (method == 'POST' and len(part) == 4)):
                return
            if method == 'GET' and part[3:] == ['state']:        # only to see whether somebody is using it
                return
        raise Refused(f'{method} {path}: not allowed in the practice program')

    def request(self, method, path, **kw):
        """One request, repeated only as the API reference says ("Retrying"): after 429 rate_limited and 503 the server did nothing, so wait
        Retry-After and send it again. All other refusals stay. After a broken connection nobody knows whether the server did it, so only
        harmless requests are repeated: reading, waiting, and setting controls (their values are absolute)."""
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
                    return SimpleNamespace(json=lambda d=e.detail: d)      # the accepted values stay applied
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

    def begin(self, name):
        """Start the practice task, or restart it for a new sample. Never takes over a run that is open."""
        meta = self.challenge(name)
        if not is_practice(meta) or meta['id'] != name:
            raise Refused(f'{name} is not a zero-point practice task')
        if changed(meta):
            raise Refused(f"the official description of {name} has changed: {', '.join(changed(meta))}. Nothing was started")
        if meta.get('status') == 'open':
            raise Refused(f'{name} is already open in another program or window')
        if meta.get('status') == 'locked':
            raise Refused(f'{name} is locked: the server wants the task before it finished first')
        how = 'start' if meta.get('status') == 'available' else 'restart'
        if how == 'restart' and meta.get('restart') is False:
            raise Refused(f'{name} cannot be restarted')
        self.allowed.add(name)
        try:
            try:
                r = self.request('POST', f'/v1/challenges/{name}/{how}').json()
            except httpx.TransportError:                         # did it arrive? If so the run is open now, and start returns that same run
                if self.challenge(name).get('status') == 'open':
                    how = 'start'
                r = self.request('POST', f'/v1/challenges/{name}/{how}').json()
        finally:
            self.allowed.discard(name)
        got = r['challenge']
        if got.get('id') != name:
            raise Refused(f"the server opened {got.get('id')} instead of {name}")
        self.mine.add(r['id'])
        return Session(self, r['id'], got['clock'], got), meta
