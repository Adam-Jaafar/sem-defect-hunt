"""python test_practice.py     Offline, a minute or two. No key and no server needed."""
import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx
import numpy as np
from semtwin import TwinError

import column
import fake_server
import run_practice as R
import solvers
from practice_guard import Refused, changed, is_practice


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = mock.patch.object(R, 'OUT', Path(self.tmp.name))
        p.start()
        self.addCleanup(p.stop)
        v = mock.patch.object(R, 'version', lambda: 'v')         # the files do not change during these tests
        v.start()
        self.addCleanup(v.stop)

    def play(self, server, *a):
        with contextlib.redirect_stdout(io.StringIO()), mock.patch('sys.__stdout__', io.StringIO()):
            return R.play(fake_server.client(server), *a)


class TestGuard(Base):
    def test_nothing_but_practice(self):
        s = fake_server.Server()
        c = fake_server.client(s)
        for m, path in (('POST', '/v1/challenges/hunt-pad-crack/start'), ('GET', '/v1/challenges/hunt-pad-crack'),
                        ('POST', '/v1/challenges/hunt-pad-crack/restart'), ('POST', '/v1/sessions'), ('DELETE', '/v1/sessions/other0'),
                        ('POST', '/v1/sessions/other0/submit'), ('POST', '/v1/sessions/other0/give-up'), ('POST', '/v1/register'),
                        ('POST', '/v1/challenges/try-hunt-pad-crack/start'), ('GET', '/v1/challenges/try-hunt-pad-crack/../../hunt-pad-crack'),
                        ('POST', '/v1/challenges/try-hunt-pad-crack/feedback')):
            with self.assertRaises(Refused, msg=path):
                c.request(m, path)
        with self.assertRaises(Refused):
            c.begin('hunt-pad-crack')
        self.assertEqual(s.log, [])                              # nothing of this reached the server

    def test_a_task_that_gives_points_is_refused(self):
        s = fake_server.Server()
        for change in (dict(scoring=dict(formula='base * q')), dict(title='SEM Defect Hunt · Cracked pad'), dict(id='hunt-pad-crack')):
            with mock.patch.object(s, 'entry', lambda n, e=s.entry, ch=change: dict(e(n), **ch)):
                with self.assertRaises(Refused):
                    fake_server.client(s).begin('try-hunt-pad-crack')
        self.assertEqual(s.tries, 0)

    def test_changed_description(self):
        real = Path(__file__).resolve().parent.parent / 'sem_data' / 'tasks.json'
        if real.exists():                                        # the descriptions saved from the real server
            for m in json.loads(real.read_text()):
                if m['id'].startswith('try-'):
                    self.assertTrue(is_practice(m), m['id'])
                    self.assertEqual(changed(m), [], m['id'])
        s = fake_server.Server()
        for change in (dict(timing='simulated'), dict(playtest=True), dict(answer='measure'),
                       dict(answer_format=dict(type='locate', tolerance=1.5, fields=[dict(name=n, unit='um') for n in 'xy']))):
            with mock.patch.object(s, 'entry', lambda n, e=s.entry, ch=change: dict(e(n), **ch)):
                with self.assertRaises(Refused):
                    fake_server.client(s).begin('try-hunt-pad-crack')
        self.assertEqual(s.tries, 0)

    def test_open_run_is_not_taken_over(self):
        s = fake_server.Server()
        s.status['pad-crack'] = 'open'
        r = self.play(s, 'pad-crack', 'jie', 'v')
        self.assertIn('already open', r['reason'])
        self.assertEqual(s.tries, 0)


class TestRuns(Base):
    def test_each_task_ends_with_at_most_one_answer_and_no_open_run(self):
        for t in solvers.TASKS:
            with self.subTest(t):
                s = fake_server.Server(1)
                r = self.play(s, t, 'nj', 'v')
                self.assertEqual(r['errors'], [])
                self.assertEqual(sum(p.endswith('/submit') for _, p in s.log), 0 if r['answer'] is None else 1)
                self.assertEqual(s.sessions, {})
                self.assertLessEqual(r['actions'], 150)

    def test_busy_server(self):
        s = fake_server.Server(1, busy_every=7)
        with mock.patch('practice_guard.time.sleep'):
            r = self.play(s, 'patch-etched', 'jie', 'v')
        self.assertTrue(r['correct'], r)

    def test_second_agent_when_first_only_guesses(self):
        r = self.play(fake_server.Server(1), 'track-crack', 'auto', 'v')
        self.assertTrue(r['correct'] or r['reply'].get('error', 9) < .1, r)

    def test_broken_connection(self):
        for what, when in (('submit', 'before'), ('submit', 'after'), ('start', 'before'), ('start', 'after'), ('wait', 'before')):
            with self.subTest(what=what, when=when), mock.patch('practice_guard.time.sleep'):
                s = fake_server.Server(1 if what != 'start' else 0)
                s.cut = (what, when)
                r = self.play(s, 'patch-etched', 'jie', 'v')
                self.assertTrue(r['correct'], r)
                self.assertEqual(s.left, 2)                      # one answer reached the server, never two
                self.assertEqual(s.sessions, {})

    def test_lost_reply_to_a_wrong_answer(self):
        with self.fakes((True, 1.), None, None), mock.patch('practice_guard.time.sleep'):
            s = fake_server.Server(1)
            s.cut = ('submit', 'after')
            r = self.play(s, 'pad-crack', 'auto', 'v')
        self.assertIs(r['correct'], False)
        self.assertEqual(s.left, 2)

    def test_partly_refused_controls(self):
        s = fake_server.Server(1)
        s.refuse = 'spot'
        r = self.play(s, 'particle-find', 'nj', 'v')
        self.assertEqual(r['errors'], [])
        self.assertIsNotNone(r['answer'])

    def test_retry_only_what_the_reference_allows(self):
        c = fake_server.client(fake_server.Server())
        for status, code, after, tries in ((429, 'rate_limited', '1', 7), (503, 'busy', '5', 7), (503, 'capacity', '30', 7), (429, 'session_limit', None, 1),
                                           (409, 'run_over', None, 1), (422, 'unknown_control', None, 1), (500, 'internal', None, 1)):
            n = []
            c.http = httpx.Client(base_url='http://fake', transport=httpx.MockTransport(lambda q: n.append(1) or httpx.Response(
                status, json=dict(code=code, detail='x'), headers={'retry-after': after} if after else {})))
            with mock.patch('practice_guard.time.sleep') as sleep, self.assertRaises(TwinError):
                c.request('GET', '/v1/sessions')
            self.assertEqual(len(n), tries, code)
            if after:
                self.assertIn(mock.call(float(after)), sleep.mock_calls)

    def test_incomplete_key_is_not_sent(self):
        with mock.patch.dict('os.environ', SEMTWIN_KEY='short'), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(R.main(['patch-etched']), 1)

    def fakes(self, *says):
        """Stand-ins for jie, nj, strict (pad-crack): (sure, x in um), None = silent, 'crash'."""
        def make(say):
            def solver(session, task, meta, out, used, send):
                if say == 'crash':
                    raise ValueError('broken')
                if say:
                    session.set(mag=1000. * say[1], stageX=say[1] * 1e-6)
                    send(sure=say[0], x=say[1] * 1e-6, y=0.)
            return solver
        return mock.patch.dict(solvers.SOLVERS, **{k: make(v) for k, v in zip(('jie', 'nj', 'strict'), says)})

    def test_who_answers(self):
        yes, no = (lambda x: (True, x)), (lambda x: (False, x))
        for says, who, x in (((yes(1), yes(9), yes(20)), 'jie', 1), ((no(1), yes(9), None), 'nj', 9), ((no(1), no(9), yes(20)), 'strict', 20),
                             ((no(1), no(9), no(20)), 'jie', 1), ((None, no(9), None), 'nj', 9), ((None, no(9), no(20)), 'strict', 20),
                             ((no(1), no(1.5), None), 'nj', 1.5), ((no(1), no(9), no(9.3)), 'nj', 9), ((no(1), 'crash', None), 'jie', 1),
                             (('crash', 'crash', yes(20)), 'strict', 20), ((None, None, None), None, None)):
            with self.subTest(says=says), self.fakes(*says), mock.patch.object(R, 'usable', lambda img: True):
                s = fake_server.Server(1)
                r = self.play(s, 'pad-crack', 'auto', 'v')
                self.assertEqual(r['solver'], who)
                self.assertEqual(sum(p.endswith('/submit') for _, p in s.log), 0 if who is None else 1)
                self.assertEqual(s.sessions, {})
                if who:
                    self.assertAlmostEqual(r['answer']['x'], x * 1e-6)
                    self.assertAlmostEqual(s.last.c['stageX'], x * 1e-6)                 # the view belongs to the answer
                    self.assertAlmostEqual(s.last.c['mag'], 1000. * x)

    def test_answer_is_brought_into_view(self):
        def far(session, task, meta, out, used, send):
            session.set(mag=2000., stageX=0., stageY=0.)
            send(sure=True, x=3e-4, y=1e-4)
        with mock.patch.dict(solvers.SOLVERS, jie=far):
            s = fake_server.Server(1)
            self.play(s, 'pad-crack', 'auto', 'v')
        self.assertEqual((s.last.c['stageX'], s.last.c['stageY']), (3e-4, 1e-4))

    def test_fixed_guess_and_useless_picture_are_not_sent(self):
        def guess(session, task, meta, out, used, send):
            send(sure=False, seen=False, x=1e-6, y=0.)
        with mock.patch.dict(solvers.SOLVERS, jie=guess, strict=guess, nj=guess):
            s = fake_server.Server(1)
            self.assertIsNone(self.play(s, 'pad-crack', 'auto', 'v')['answer'])
            self.assertEqual((s.left, s.sessions), (3, {}))
        with self.fakes((False, 1.), None, None), mock.patch.object(R, 'usable', lambda img: False):
            s = fake_server.Server(1)
            self.assertIsNone(self.play(s, 'pad-crack', 'auto', 'v')['answer'])
            self.assertEqual(s.left, 3)
        for k, ok in ((0, False), (65535, False), (30000, False)):
            self.assertIs(R.usable(np.full((768, 1024), k, np.uint16)), ok)

    def test_seen(self):
        f = solvers.seen
        self.assertFalse(f('track-crack', [dict(method='reffree', n=0, snr=[])], None))
        self.assertFalse(f('track-crack', [dict(method='reffree', n=1, snr=[5.3])], None))
        self.assertTrue(f('track-crack', [dict(method='reffree', n=1, snr=[9.])], None))
        self.assertFalse(f('cone-angle', [dict(answer='prior')], .122))
        self.assertFalse(f('patch-unetched', [], 22.8e-6))
        self.assertFalse(f('particle-size', [dict(final_mag=900), dict(fallback='d_expect')], 7.5e-6))
        self.assertTrue(f('particle-find', [dict(final_mag=900)], None))

    def test_focus_scan_on_the_target_does_not_hide_it(self):
        """17 December, pad-crack: the crack was in all three last pictures, but it was ignored as a mark of the focus scan."""
        import practice_task
        from types import SimpleNamespace as N
        p = object.__new__(practice_task.Player)
        hit = N(x=1e-4, y=0., size=2e-6, snr=20., ok=True, zoomed=None)
        p.task, p.marks, p.focus_place, p.writes, p.budget, p.focus = 'track-crack', [], (1e-4, 0.), 0, dict(actions=150), .01
        p.reg, p.trace, p.now, p.log = {}, [], {}, lambda *a: None
        p.s = N(wait=lambda t: None)
        p.set = lambda **v: None
        p.frame = lambda **v: (None, {}, 'x')
        p.spots = lambda *a: None
        with mock.patch.object(practice_task.tune, 'focus_check', lambda q, f, *a, **k: (q.marks.append((1e-4, 0., 5e-6, 5e-6)), (f, True))[1]), \
                mock.patch.object(practice_task.defects, 'find', lambda *a: [hit]):
            got, good, gone = p.final(hit)
        self.assertFalse(gone)

    def test_drift(self):
        for text, um in (('touch alarm · charge drift 53.1 nm', .0531), ('charge drift 1.21 µm', 1.21), ('charge drift 2 mm', 2000.), ('', 0.)):
            self.assertAlmostEqual(R.drift(dict(panel=dict(stageMeta=text))) * 1e6, um)
        self.assertEqual(R.drift({}), 0.)
        ro = fake_server.Sample.ro
        with self.fakes((True, 1.), (True, 9.), None), mock.patch.object(
                fake_server.Sample, 'ro', lambda s: dict(ro(s), panel=dict(stageMeta='charge drift 1.4 µm'))):
            self.assertEqual(self.play(fake_server.Server(1), 'pad-crack', 'auto', 'v')['solver'], 'nj')

    def test_nothing_is_sent_after_a_code_change(self):
        with self.fakes((True, 1.), None, None):
            s = fake_server.Server(1)
            with mock.patch.object(R, 'version', lambda: 'other'):
                r = self.play(s, 'pad-crack', 'auto', 'v')
        self.assertIsNone(r['answer'])
        self.assertEqual(s.left, 3)

    def test_strict_plays(self):
        for t in ('pad-crack', 'patch-unetched'):
            r = self.play(fake_server.Server(1), t, 'strict', 'v')    # whether a hidden astigmatism spoils pad-crack is not known
            self.assertTrue(r['correct'] or r['reply'].get('error', 9) < .5, r)

    def test_column_is_corrected(self):
        """Hidden astigmatism is found and removed before the agents play, and the agents that write zero keep the correction."""
        import column
        for t, seed in (('track-crack', 401), ('gap-particle', 403)):
            q = fake_server.Sample(t, seed)
            r = column.align(q, t)
            self.assertTrue(r['ok'], r)
            s = column.Corrected(q, r['stigX'], r['stigY'])
            s.set(stigX=0., stigY=0.)
            self.assertLess(max(abs(q.c['stigX'] + q.stig[0]), abs(q.c['stigY'] + q.stig[1])), .1)
            self.assertAlmostEqual(s.get()['stigX'], 0.)
            self.assertLess(abs((q.surface - .0095) * 1e6 + 88 - r['f0']), 8)

    def test_flat_calibration_is_refused(self):
        import column
        o = column.OFFS
        self.assertFalse(column.peaked(np.ones((7, 2)), o))
        self.assertFalse(column.peaked(np.zeros((7, 2)), o))
        self.assertTrue(column.peaked(np.c_[o + 100, 100 - o], o))         # strong astigmatism: the focus is in between
        self.assertFalse(column.peaked(np.c_[o + 100, o + 100], o))        # only rising: the peak is outside
        q = fake_server.Sample('track-crack', 401)
        q.world = lambda x, y: np.full(x.shape, .3, 'f')
        before = {k: q.c[k] for k in ('stigX', 'stigY', 'focus', 'hv', 'contrast', 'detector')}
        r = column.align(q, 'track-crack')
        self.assertFalse(r['ok'])
        self.assertEqual({**before, 'detector': 'bse'}, {k: q.c[k] for k in before})
        self.assertAlmostEqual(q.c['srot'], -2.9 + 2 * np.pi * (2.9 > np.pi))

    def test_centre(self):
        """Aperture and stigmator centre from the two meters of the panel, and no change when the meters are frozen."""
        import column
        q = fake_server.Sample('gap-particle', 7)
        s = column.Plain(q, 0)
        s.phase = 'meters'
        q.c['mag'] = 6000.
        r = column.centre(s)
        self.assertTrue(r['ok'], r)
        for k, v in (('ap', q.off_ap), ('sc', q.off_sc)):
            self.assertLess(np.hypot(q.c[k + 'X'] - v[0], q.c[k + 'Y'] - v[1]), .03)
        q = fake_server.Sample('gap-particle', 7)
        keep, ro = q.ro()['panel'], q.ro
        q.ro = lambda: dict(ro(), panel=keep)
        s = column.Plain(q, 0)
        s.phase = 'meters'
        column.centre(s)
        self.assertEqual([q.c[k] for k in ('apX', 'apY', 'scX', 'scY')], [0., 0., 0., 0.])

    def test_centre_after_a_failed_probe(self):
        """A connection lost in the middle of the five readings must not leave aperture or stigmator centre displaced."""
        import column
        for fail in (3, 5, 9):
            q = fake_server.Sample('gap-particle', 7)
            s = column.Plain(q, 0)
            s.phase, read, n = 'meters', s.readouts, [0]

            def broken():
                n[0] += 1
                if n[0] == fail:
                    raise TimeoutError('cut')
                return read()
            s.readouts = broken
            r = column.centre(s)
            at = np.array([q.c[k] for k in ('apX', 'apY', 'scX', 'scY')])
            if r['ok']:
                self.assertLess(abs(at - np.r_[q.off_ap, q.off_sc]).max(), .06)
            else:
                self.assertEqual(abs(at).max(), 0.)

    def test_no_meters_no_sure_place(self):
        """Without the two meters a place may be displaced, so it is never sure, also when two agents agree."""
        ro = fake_server.Sample.ro
        with mock.patch.object(fake_server.Sample, 'ro', lambda q: {k: v for k, v in ro(q).items() if k != 'panel'}):
            r = self.play(fake_server.Server(2), 'track-short', 'auto', 'v')
        self.assertFalse(r['sure'], r)

    def test_nj_gets_clean_pictures(self):
        import streaks
        from lab.live.safe_client import Sandbox
        a = np.random.default_rng(0).normal(20000, 2000, (768, 1024))
        a[300, 400:412] = 65535
        a = a.clip(0, 65535).astype(np.uint16)
        seen = []

        def policy(s, *q):
            s.set(mag=2000.)
            seen.append(s.acquire()[0][300, 400:412].max())
        with mock.patch.object(Sandbox, 'acquire', lambda q, *w, **k: (a.copy(), b'', dict(readouts=q._s.readouts()))), \
                mock.patch('lab.policies.get_policy', lambda name: policy):
            s = fake_server.client(fake_server.Server(1))
            session, meta = s.begin('try-hunt-gap-particle')
            import tempfile
            solvers.nj(streaks.Clean(session), 'gap-particle', meta, Path(tempfile.mkdtemp()), (0, 0.), None)
        self.assertLess(seen[0], 40000)

    def test_second_place_when_the_first_is_empty(self):
        import column
        q = fake_server.Sample('track-crack', 402)
        with mock.patch.dict(column.PLACE, asic=dict(column.PLACE['asic'], xy=(300., 300.))):      # nothing there
            r = column.align(q, 'track-crack')
        self.assertTrue(r['ok'], r.get('why'))
        self.assertFalse(r['before']['ok'])
        self.assertLess(max(abs(q.c['stigX'] + q.stig[0]), abs(q.c['stigY'] + q.stig[1])), .06)

    def test_learn_from_a_wrong_size(self):
        """The first answer counts; a second one tells the direction."""
        def wrong(session, task, meta, out, used, send):
            send(sure=True, value=session_size[0] * 1.08)
        session_size = [0.]
        s = fake_server.Server(3)
        with mock.patch.object(fake_server.Sample, '__init__', autospec=True, side_effect=fake_server.Sample.__init__) as init:
            def keep(q, *a, **k):
                first(q, *a, **k)
                session_size[0] = q.size * 1e-6
            first = init.side_effect
            init.side_effect = keep
            with mock.patch.dict(solvers.SOLVERS, nj=wrong):
                r = self.play(s, 'particle-size', 'nj', 'v', True)
                self.assertNotIn('learn', self.play(fake_server.Server(3), 'particle-size', 'nj', 'v'))
        self.assertFalse(r['correct'])
        self.assertEqual([(q['factor'], q['reply']['correct']) for q in r['learn']], [(1.08, False), (.925, True)])
        self.assertEqual(s.sessions, {})

    def test_column_failed_means_not_sure(self):
        import column
        with mock.patch.object(column, 'align', lambda *a, **k: dict(ok=False, centre=dict(ok=True))):
            r = self.play(fake_server.Server(2), 'track-short', 'auto', 'v')
        self.assertFalse(r['sure'], r)

    def test_pick(self):
        """The place with edges in both directions: the cross, not the round particle, the long bar or a dash."""
        import column
        v, u = np.mgrid[:768, :1024]
        a = np.random.default_rng(0).normal(15000, 1500, (768, 1024))
        a[(abs(u - 250) < 4) & (abs(v - 500) < 30) | (abs(u - 250) < 30) & (abs(v - 500) < 4)] += 25000
        a[np.hypot(u - 700, v - 300) < 5] += 30000
        a[100:110, 100:900] += 25000
        a[600, 500:512] = 65535
        px = .127 / 150 / 1024
        x, y = column.pick(a.clip(0, 65535).astype(np.uint16), px)
        self.assertLess(abs(512 - x / px - 250) + abs(384 - y / px - 500), 40)
        self.assertIsNone(column.pick(np.full((768, 1024), 9000, np.uint16), px))

    def test_grain(self):
        """Found in a narrow gap at 1250x, a dash is not."""
        import grain
        q = fake_server.Sample('gap-particle', 932)
        q.gun, q.stig, q.off_ap, q.off_sc = np.array([q.c[k] for k in ('gtX', 'gtY', 'gsX', 'gsY')]), np.zeros(2), np.zeros(2), np.zeros(2)
        q.set(mag=1250., srot=-2.9, tilt=0., focus=q.surface, stigX=0., stigY=0., contrast=60., brightness=11., bsX=0.,
              stageX=float(q.target[0]) + 5e-6, stageY=float(q.target[1]))
        a, ro = q.acquire()
        p = ro['pixel']
        f = grain.find(a, p * 1e6)
        self.assertGreater(f[0][2], 18)
        x, y = q.c['stageX'] - (f[0][0] - 512) * p, q.c['stageY'] - (f[0][1] - 384) * p
        self.assertLess(np.hypot(*(np.array((x, y)) - q.target - q.way * q.moved)), .12e-6)

    def test_white_rim(self):
        import size
        v, u = np.mgrid[:768, :1024]
        a = np.where(abs(np.hypot(u - 512, v - 384) - 130) < .8, 1., np.where(np.hypot(u - 512, v - 384) < 130, .6, .1)).astype('f')
        self.assertGreater(size.clipped(a, 130), .5)
        self.assertLess(size.clipped(np.minimum(a, .9), 130), .01)
        self.assertEqual(size.clipped(np.ones((768, 1024), 'f'), 130), 1.)           # size_etd.png of 17 December was all white
        self.assertAlmostEqual(float(size.grey(np.full((4, 4), 220, np.uint16))[0, 0]), 220 / 65535)

        class White:
            def acquire(self): return (a * 65535).astype(np.uint16), {}
            def set(self, **q): self.c = q['contrast']
        s = White()
        self.assertEqual(size.expose(s, 130, 60.)[1], s.c)

    def test_dashes(self):
        """Dashes disappear, a small grain stays."""
        from streaks import clean
        r = np.random.default_rng(0)
        a = r.normal(22000, 3500, (768, 1024))
        v, u = np.mgrid[:768, :1024]
        grain = np.hypot(u - 700, v - 300) < 4
        a[grain] += 25000
        for k in range(60):
            y, x = r.integers(3, 765), r.integers(5, 640)
            a[y, x:x + 20] += np.r_[np.full(6, 5e4), np.linspace(4e4, 5e3, 14)]
        b = clean(np.clip(a, 0, 65535).astype(np.uint16)).astype(float)
        self.assertLess((b[:, :660] > 50000).sum(), 5)
        self.assertGreater(b[grain].mean(), 45000)

    def test_size(self):
        """Out of focus and astigmatic at the start. A flat disc, so this tests the procedure, not the accuracy on real particles."""
        import size
        q = fake_server.Sample('particle-size', 300)
        q.gun = [q.c[k] for k in ('gtX', 'gtY', 'gsX', 'gsY')]
        good = dict(focus=q.surface, stigX=-q.stig[0], stigY=-q.stig[1])
        place = lambda: q.target + q.way * q.moved
        r = size.measure(q, *place(), q.size * 1.1e-6, good)
        self.assertTrue(r['ok'] and r['sure'], {k: v for k, v in r.items() if k != 'pictures'})
        self.assertLess(abs(r['value'] * .979 / q.size * 1e6 - 1), .01)

    def test_ctrl_c_ends_the_run(self):
        s = fake_server.Server(1)
        with mock.patch.dict(solvers.SOLVERS, jie=mock.Mock(side_effect=KeyboardInterrupt)):
            with self.assertRaises(KeyboardInterrupt):
                self.play(s, 'pad-crack', 'auto', 'v')
        self.assertEqual(s.sessions, {})
        self.assertEqual(R.load(), [])

    def test_main(self):
        s = fake_server.Server(1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch('sys.__stdout__', out), mock.patch('subprocess.Popen'):
            R.main(['patch-etched', '--rounds', '2'], client=fake_server.client(s), ask=lambda _: 'n')
            R.main(['--report'])
        self.assertIn('READY', out.getvalue())
        self.assertEqual(len(R.load()), 2)

    def test_somebody_else_uses_the_key(self):
        s = fake_server.Server(1, open_before=('try-hunt-cone-angle',))
        with contextlib.redirect_stdout(io.StringIO()), mock.patch('subprocess.Popen'), mock.patch('practice_task.time.sleep'):
            with self.assertRaises(SystemExit):
                R.main(['patch-etched'], client=fake_server.client(s), ask=lambda _: 'n')
        self.assertEqual(s.tries, 0)


    def test_second_size_at_the_place_of_the_first(self):
        """11:00 on 17 December: the first candidate was measured but not accepted, two others failed, and the second measurement was made there."""
        import solvers
        from lab.policies import nj_particle
        places, real = [], solvers.measure_again

        def again(session, out, first):
            places.append((session.get()['stageX'], session.get()['stageY']))
            return real(session, out, first)
        survey = nj_particle._Run.survey

        def more(run):                                           # one empty place to visit after the particle
            return [c for c in survey(run)][:1] + [(7e-6, 3e-4, 3e-4)]
        for left, n in ((None, 1), (1, 0)):
            sv, sent = fake_server.Server(702), []
            s, meta = fake_server.client(sv).begin('try-hunt-particle-size')
            with mock.patch.object(nj_particle._Run, '_final_ok', lambda *a: False), mock.patch.object(nj_particle._Run, 'survey', more), \
                    mock.patch.object(solvers, 'measure_again', again), contextlib.redirect_stdout(io.StringIO()):
                if left is not None:
                    was = nj_particle._Run.left
                    cut = mock.patch.object(nj_particle._Run, 'left', lambda q: left if len([1 for z in q.log if 'zoom_at_um' in z]) > 1 else was(q))
                    cut.start()
                    self.addCleanup(cut.stop)
                solvers.nj(s, 'particle-size', meta, Path(self.tmp.name), (0, 0.), lambda **k: sent.append(k) or dict(held=True))
            self.assertEqual((len(places), len(sent), sent[0]['seen']), (n, 1, True))
            if n:
                self.assertLess(math.dist(places.pop(), sv.sessions[s.id].target[:2]), 2e-6)
            else:
                self.assertFalse(sent[0]['sure'])

    def test_two_weak_sizes_do_not_make_a_sure_one(self):
        """Both agents use the same formula, perhaps on different objects: 7.500 and 7.575 um, 364 um apart, were once counted as sure."""
        weak = lambda v: (lambda s, t, m, o, u, send: send(sure=False, value=v))
        with mock.patch.dict(solvers.SOLVERS, nj=weak(7.5e-6), spot=weak(7.575e-6)), mock.patch.object(R.column, 'align', lambda *a, **k: dict(ok=False)):
            r = self.play(fake_server.Server(702), 'particle-size', 'auto', 'v')
        self.assertEqual((r['sure'], r['answer']), (False, dict(value=7.5e-6)))
        with mock.patch.dict(solvers.SOLVERS, nj=lambda *a: None, spot=lambda s, t, m, o, u, send: send(sure=False, seen=False, value=7e-6)), \
                mock.patch.object(R.column, 'align', lambda *a, **k: dict(ok=False)):
            r = self.play(fake_server.Server(702), 'particle-size', 'auto', 'v')
        self.assertIsNone(r['answer'])

    def test_spot_finds_and_measures(self):
        for task in ('particle-find', 'particle-size'):
            r = self.play(fake_server.Server(702), task, 'spot', 'v')
            self.assertTrue(r['correct'], r['errors'])


class TestReport(unittest.TestCase):
    def test_ready_needs_two_good_runs_in_a_row_of_one_version(self):
        def row(correct=True, s=50., n=40, v='a', alarm=False, sure=True):
            return dict(sure=sure, task='pad-crack', choice='auto', version=v, correct=correct, seconds=s, actions=n, alarm=alarm, reason='wrong')
        for rows, ready in (([row(), row()], True), ([row()], False), ([row(), row(False)], False), ([row(), row(s=500.)], False),
                            ([row(), row(n=130)], False), ([row(v='b'), row()], False), ([row(False), row(), row()], True),
                            ([row(), row(alarm=True)], False), ([row(), row(sure=False)], False)):
            self.assertEqual('READY' in R.report(rows, 'a'), ready, rows)


class Live17December(unittest.TestCase):
    """Each of these lost a practice answer, or could have."""

    def test_focus_on_the_target(self):
        import finish
        s = fake_server.Sample('track-short', 702)
        s.gun[:] = [s.c[k] for k in ('gtX', 'gtY', 'gsX', 'gsY')]
        s.off_ap[:] = s.off_sc[:] = 0.
        s.c.update(stigX=-s.stig[0], stigY=-s.stig[1], tilt=0., rot=0., srot=0., detector='bse', spot=5, brightness=11., contrast=60.)
        x, y = map(float, s.target[:2])                          # already in metres
        s.set(focus=s.surface + 22e-6)
        r = finish.polish(s, x, y, note=lambda *a: None)
        self.assertTrue(r['ok'], r)
        self.assertLess(abs(s.c['focus'] - s.surface), 3e-6)

    def test_grain_when_the_contrast_turns_round(self):
        import grain
        rng, p = np.random.default_rng(0), .127e6 / 4983 / 1024
        for finger, trench in ((.5, .25), (.3, .35)):            # before and after charging
            y, x = np.mgrid[:768, :1024]
            a = np.where(abs(y - 384) * p < .8, .2, np.where(abs(y - 384) * p < 3.8, finger, trench))
            a = a + rng.normal(0, .03, a.shape)
            self.assertFalse((grain.again((np.clip(a, 0, 1) * 65535).astype(np.uint16), p) or (0, 0, 0, 0))[2] >= 8)
            a[np.hypot(x - 512, y - 384) * p < .2] = .95
            q = grain.again((np.clip(a, 0, 1) * 65535).astype(np.uint16), p)
            self.assertGreater(q[2], 15)
            self.assertLess(math.hypot(q[0] - 512, q[1] - 384), 2)

    def test_beam_lost_in_the_middle(self):
        import beam
        s = fake_server.Sample('track-short', 5)
        for k, v in zip(('gtX', 'gtY', 'gsX', 'gsY'), s.gun):
            s.c[k] = float(v)
        b = beam.Steady(s, note=lambda *a: None)
        b.acquire()
        self.assertEqual(b.repairs, [])
        for move in (dict(gtX=.1, gsY=-.2), dict(gtX=.1, gsY=-.2)):      # the controls were rewritten
            s.c.update({k: s.c[k] + v for k, v in move.items()})
            self.assertGreater(b.acquire()[1]['gunTransmission'], .9)
        s.gun = s.gun + .1                                       # the best setting itself moved: aligned from the read-outs
        self.assertGreater(b.acquire()[1]['gunTransmission'], .9)
        self.assertEqual(len(b.repairs), 3)

    def test_beam_repair_keeps_actions_for_the_answer(self):
        import beam
        for used, most in ((136, 138), (138, 138), (100, 138)):  # one write for the old setting; the full alignment only when it fits
            s = fake_server.Sample('track-short', 5)
            for k, v in zip(('gtX', 'gtY', 'gsX', 'gsY'), s.gun):
                s.c[k] = float(v)
            b = beam.Steady(s, note=lambda *a: None)
            b.acquire()
            s.gun = s.gun + .1
            n = s.actions
            with mock.patch.object(s, 'state', lambda: dict(run=dict(actions_used=used + s.actions - n)), create=True):
                t = b.acquire()[1]['gunTransmission']
            self.assertLessEqual(used + s.actions - n, most)
            self.assertEqual(b.weak_frame, t < .9)
            self.assertEqual(t > .9, used == 100)

    def test_no_sharpness_from_a_weak_beam(self):
        import finish
        a = np.random.default_rng(0).integers(0, 65535, (768, 1024)).astype(np.uint16)
        ro = dict(stage=dict(x=0., y=0.), pixel=2e-8)
        self.assertIsNotNone(finish.sharpness(a, dict(ro, gunTransmission=1.), 0., 0.))
        self.assertIsNotNone(finish.sharpness(a, ro, 0., 0.))
        self.assertIsNone(finish.sharpness(a, dict(ro, gunTransmission=.0155), 0., 0.))

    def test_wide_fit_at_its_limit_without_a_fine_peak(self):
        """As in both track runs of 06:20: the settings before stay, so every agent can look for the focus itself."""
        q = fake_server.Sample('track-short', 13)
        bank = lambda o, a, b, w: [np.array([1 / (1 + ((d - c) / w) ** 2) for c in (a, b, a, b)]) for d in o]
        for width, ok in ((4., False), (28., True)):
            q.c.update(stigX=.01, stigY=.02)
            seq = bank(column.OFFS, 10, -10, width) + bank(column.OFFS, -5, 5, width) + [np.ones(4)] * 40
            with mock.patch.object(q, 'acquire', lambda: (np.full((24, 24), 9000, np.uint16), q.ro())), mock.patch.object(column, 'cross', side_effect=lambda *a: seq.pop(0)), \
                    mock.patch.object(column, 'wires', lambda *a: [.1, .1, 0., 0.]), mock.patch.object(column, 'drift_direction', return_value=(None, [])):
                r = column.align_once(q, 'track-short')
            self.assertEqual((r['ok'], r['sure'], 'stopped' in r), (ok, False, True), r.get('why'))
            self.assertEqual((q.c['stigX'], q.c['stigY']) == (.01, .02), not ok)

    def test_print_makes_the_column_unsure(self):
        s = fake_server.Sample('track-short', 702)
        import prep
        prep.coat(s, note=lambda *a: None)
        for grow, sure in ((1., True), (1.7, False)):
            close = []                                           # the pictures at 5000x; the first and the sixth have the same focus

            def wires(img, px):
                close.extend([1] * (px < .03))
                return [.06 * (grow if len(close) >= 6 else 1.)] * 2 + [0., 0.]
            with mock.patch.object(column, 'wires', wires):
                r = column.align(s, 'track-short')
            self.assertEqual((r['ok'], r['sure']), (True, sure), r.get('print'))

    def test_size_from_the_settings_is_no_answer(self):
        """10:02 on 17 December: no particle was measured, and the 7.5 um of the settings was sent."""
        import solvers
        sent = []

        def policy(guard, info, rng, params):
            self.assertEqual((params['measure_detector'], params['final_px']), ('bse', 60.))
            guard.policy_log = log
            guard.submit(value=7.5e-6)
        for log, seen in (([dict(fallback='d_expect', d_um=7.5)], False), ([dict(final_mag=2000)], True)):
            sv = fake_server.Server(702)
            c = fake_server.client(sv)
            s, meta = c.begin('try-hunt-particle-size')
            with tempfile.TemporaryDirectory() as t, mock.patch('lab.policies.get_policy', lambda n: policy), \
                    mock.patch.object(solvers, 'measure_again', lambda session, out, v: (v, False, True)):
                solvers.nj(s, 'particle-size', meta, Path(t), (0, 0.), lambda **k: sent.append(k) or dict(held=True))
            self.assertEqual(sent.pop()['seen'], seen)

    def test_disc(self):
        """A soft ball is the particle. Small dust, oval dust, a cross, a wire end and an empty picture are not."""
        import cv2
        import spot
        rng, px = np.random.default_rng(0), .127 / 2150 / 1024
        y, x = np.mgrid[:768, :1024]

        def see(shape):
            a = cv2.GaussianBlur(np.where(shape, .9, .3).astype(np.float32), (0, 0), 5) + rng.normal(0, .05, x.shape)
            return spot.disc((np.clip(a, 0, 1) * 65535).astype(np.uint16), px)
        for d in (4e-6, 7e-6, 11e-6):
            q = see(np.hypot(x - 530, y - 370) < .5 * d / px)
            self.assertLess(math.hypot(q[0] - 530, q[1] - 370), 2)
            self.assertAlmostEqual(q[2] / d, 1, delta=.08)
        for shape in (np.hypot(x - 530, y - 370) < 1.2e-6 / px, np.hypot((x - 530) / 1.7, y - 370) < 2e-6 / px, x < 0, x > 500,
                      (abs(x - 530) < 3e-6 / px) & (abs(y - 370) < 3e-6 / px), abs(x - 530) + abs(y - 370) < 4.2e-6 / px,
                      ((abs(x - 512) < 45) & (abs(y - 384) < 340)) | ((abs(y - 384) < 45) & (abs(x - 512) < 340)),
                      (abs(x - 512) < 45) & (y < 400)):
            self.assertIsNone(see(shape))

    def test_coat(self):
        import prep
        quiet = lambda *a: None
        s = fake_server.Sample('track-short', 3)
        self.assertTrue(s.readouts()['charging'])
        r = prep.coat(s, note=quiet)
        self.assertEqual((r['ok'], s.coat, s.vacuum, s.beam_on, s.actions), (True, 'c', 'vac', True, 4))
        self.assertEqual(prep.coat(s, note=quiet)['why'], 'was coated')
        self.assertEqual(s.actions, 4)

        class Refuses(fake_server.Sample):
            def set(self, **v):
                if 'coat' in v:
                    raise ValueError('locked')
                return super().set(**v)
        s = Refuses('track-short', 3)
        r = prep.coat(s, note=quiet)
        self.assertEqual((r['ok'], r['coat'], s.vacuum, s.beam_on), (False, 'none', 'vac', True))

        class LostReply(fake_server.Sample):                     # the button worked, the reply did not arrive
            def act(self, name):
                super().act(name)
                raise httpx.ReadTimeout('cut')
        s = LostReply('track-short', 3)
        self.assertTrue(prep.coat(s, note=quiet)['ok'])
        self.assertEqual((s.vacuum, s.beam_on, s.actions), ('vac', True, 4))

    def test_print_of_the_wires_by_charging(self):
        """The bare chip shows its wires far out of focus after some pictures; the coated one does not."""
        def wires(s):
            s.set(stageX=float(s.off[0]) - 419e-6, stageY=float(s.off[1]), tilt=0., rot=0., srot=0., mag=5000., focus=s.surface + 170e-6, gtX=float(s.gun[0]),
                  gtY=float(s.gun[1]), gsX=float(s.gun[2]), gsY=float(s.gun[3]), brightness=11., contrast=60., res='1024x768')
            for _ in range(10):
                img, _ = s.acquire()
            return np.ptp(img[200:560, 300:700].mean(1)) / img.mean()
        import prep
        a, b = fake_server.Sample('track-short', 3), fake_server.Sample('track-short', 3)
        prep.coat(b, note=lambda *q: None)
        self.assertGreater(wires(a), 3 * wires(b))

    def test_no_first_alignment_by_the_beam_guard(self):
        import beam
        s = fake_server.Sample('track-short', 5)
        b = beam.Steady(s, note=lambda *a: None)
        n = s.actions
        b.acquire()
        self.assertEqual((s.actions, b.repairs), (n, []))

    def test_last_picture_must_be_sharp(self):
        import finish

        class Still:
            c = dict(focus=.01, mag=6000.)
            get = lambda q: dict(q.c)
            set = lambda q, **v: q.c.update(v)
            acquire = lambda q: (np.zeros((768, 1024), np.uint16), dict(stage=dict(x=0., y=0.), pixel=.127 / 6000 / 1024))
        for last, ok in (((None, None), False), ((0., 0.), False), ((.1, .98), True), ((.99,), True)):
            with mock.patch.object(finish, 'sharpness', side_effect=[.2, .4, .8, 1., .6, 1., .92, .91, *last]):
                self.assertEqual(finish.polish(Still(), 0., 0., note=lambda *a: None)['ok'], ok, last)

    def test_drift_of_two_magnifications(self):
        """Pictures at 2000x and 5000x are never compared with each other."""
        rng = np.random.default_rng(1)
        frames = []
        for k, mag in ((0, 2000), (1, 2000), (2, 2000), (3, 5000), (4, 5000), (5, 5000)):
            p, d = .127e6 / mag / 1024, .25 * k
            y, x = np.mgrid[:384, :512]
            X, Y = -(x - 256) * p - .8 * d, -(y - 192) * p - .6 * d      # the picture moves by d along (.8, .6)
            a = .4 + .2 * np.sin(2 * np.pi * X / 3.1) * np.sin(2 * np.pi * Y / 2.7) + .1 * np.sin(X * .9 + Y * .7) + rng.normal(0, .02, X.shape)
            frames.append(((a * 65535).clip(0, 65535).astype(np.uint16),
                           dict(pixel=p * 1e-6, panel=dict(stageMeta=f'eucentric \u00b7 charge drift {d * 1000:.0f} nm'))))
        n, rows = column.drift_direction(frames)
        self.assertEqual(len(rows), 4)
        self.assertIsNotNone(n)
        self.assertGreater(abs(n[0] * .8 + n[1] * .6), .98)


if __name__ == '__main__':
    unittest.main()
