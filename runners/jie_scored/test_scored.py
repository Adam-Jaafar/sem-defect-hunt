"""python test_scored.py     Offline. No key and no server needed. About 5 minutes, most of it the nine whole runs."""
import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

import fake_server
import run_scored as R
from scored_guard import TASKS, Guard, Refused

KEY = 'offline_test_key_0123456789'


class Server(fake_server.Server):
    """The fake server with scored hunts: one attempt, no restart, its own team and kind."""
    def __init__(self, seed=0, **me):
        super().__init__(seed)
        self.left, self.me, self.change, self.reply, self.down = 1, dict(dict(team='Nano_jacket', operator='jie', kind='agent'), **me), {}, {}, []
        self.answers = []

    def entry(self, name):
        q = super().entry(name)
        if not name.startswith('try-'):
            q.update(restart=False, budget=dict(time=600., actions=150, attempts=1), scoring=dict(formula='base * q', base=1000., t_ref=900.), score=None)
            q.update(self.change)
        return q

    def __call__(self, req):
        path = req.url.path
        for k, (end, method, when) in enumerate(self.down):      # connection problems: before or after the server did it
            if path.endswith(end) and req.method == method:
                del self.down[k]
                if when == 'after':
                    self(req)
                raise httpx.ReadTimeout('cut', request=req)
        if path == '/v1/me':
            return httpx.Response(200, json=self.me)
        if path == '/v1/challenges':
            return httpx.Response(200, json=dict(challenges=[self.entry(p + t) for p in ('try-hunt-', 'hunt-') for t in TASKS]))
        if path.endswith('/submit'):
            self.answers.append(json.loads(req.content)['answer'])
        scored = path.startswith('/v1/challenges/hunt-')
        r = super().__call__(req)
        if path == '/v1/sessions':
            q = r.json()
            for s in q['sessions']:
                if s['id'] in self.sessions and getattr(self, 'scored', False):
                    s['challenge'] = s['challenge'].removeprefix('try-')
            return httpx.Response(200, json=q)
        if path.endswith('/start'):
            self.scored = scored
            q = r.json()
            q['challenge'].update(self.reply)
            return httpx.Response(200, json=q)
        if path.endswith('/state') and getattr(self, 'scored', False):
            q = r.json()
            q['run']['attempts_used'] = 1 - self.left
            return httpx.Response(200, json=q)
        if path.endswith('/submit'):
            q = r.json()
            if not q['correct'] and self.left == 0:
                self.status[self.last.task] = q['status'] = 'failed'
                self.sessions.clear()
            q['score'] = 800. if q['correct'] else 0.
            return httpx.Response(200, json=q)
        return r

    def posts(self, end):
        return [p for m, p in self.log if m == 'POST' and p.endswith(end)]


def guard(server):
    def make(key, task, scored):
        g = Guard(key, task, scored, url='http://fake')
        g.gap = 0.
        g.http = httpx.Client(base_url='http://fake', transport=httpx.MockTransport(server))
        return g
    return make


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.out = Path(t.name)
        for p in (mock.patch.object(R, 'OUT', self.out), mock.patch.dict('os.environ', SEMTWIN_KEY=KEY), mock.patch.object(R.getpass, 'getpass', lambda *a: KEY),
                  mock.patch.object(R, 'at_terminal', lambda: True), mock.patch.object(R.subprocess, 'Popen'),
                  mock.patch('scored_guard.time.sleep'), mock.patch('sys.__stdout__', io.StringIO())):
            p.start()
            self.addCleanup(p.stop)

    def main(self, server, *args, say=None):
        """The program with the typed answers `say`. ('score', task) stands for: the number of the task, `say`, then 0."""
        args, typed = list(args), say if isinstance(say, list) else [say]
        if args and args[0] == 'score':
            typed, args = [str(R.ORDER.index(args[1]) + 1), say, '0'], []
        said, self.text, self.asked = iter(typed), io.StringIO(), []

        def ask(q):
            self.asked.append(q)
            return next(said, '0') or ''
        with contextlib.redirect_stdout(self.text), contextlib.redirect_stderr(self.text), mock.patch('sys.__stdout__', self.text):
            return R.main(args, guard(server), ask)

    def started(self, server, task='pad-crack', scored=True):
        g = guard(server)(KEY, task, scored)
        g.allow(g.name)
        with contextlib.redirect_stdout(io.StringIO()):
            return g, g.begin()[0]


class Doors(Base):
    def test_list_only_reads(self):
        s = Server()
        self.assertEqual(self.main(s, 'list'), 0)
        self.assertFalse([m for m, _ in s.log if m != 'GET'])
        self.assertEqual(self.text.getvalue().count('ready'), 9)
        self.assertNotIn('try-hunt', self.text.getvalue())

    def test_identity_comes_from_the_key(self):
        s = Server(team='Some_team', operator='somebody')
        self.assertEqual(self.main(s, say=['0']), 0)
        text = self.text.getvalue()
        for k in ('Some_team', 'somebody', 'agent'):
            self.assertLess(text.index(k), text.index('SCORED HUNTS'))
        self.assertFalse(s.posts('/start'))
        source = ''.join((Path(R.__file__).parent / f).read_text() for f in ('run_scored.py', 'scored_guard.py'))
        self.assertNotIn('Nano_jacket', source)

    def test_only_a_number_and_then_y_starts(self):
        for say in ('', 'n', 'yes', 'pad-crack', '3', ' ', 'start'):
            s = Server()
            self.assertEqual(self.main(s, 'score', 'pad-crack', say=say), 0)
            self.assertFalse(s.posts('/start'), say)
        for wrong in ('', '10', '-1', '1,2', '1 2', '1-9', 'all', 'y', '\u0663', '3.0', 'pad-crack'):
            s = Server()
            self.assertEqual(self.main(s, say=[wrong, 'y', '0']), 0)
            self.assertFalse(s.posts('/start'), wrong)
            self.assertIn('Please type one number', self.text.getvalue())

    def test_wrong_arguments(self):
        for args in (['score'], ['pad-crack'], ['list', 'pad-crack'], ['rehearse'], ['rehearse', 'pad-crack', 'pad-crack'], ['rehearse', 'all'], ['menu', 'pad-crack'],
                     ['--operator', 'x'], ['--resume'], ['list', '--practice']):
            s = Server()
            said = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(said):
                R.main(args, guard(s), lambda q: '0')
            self.assertFalse(s.log)

    def test_what_cannot_be_chosen(self):
        for me in (dict(competition=dict(state='closed')),):
            s = Server(**me)
            self.main(s, 'score', 'pad-crack', say='y')
            self.assertFalse(s.posts('/start'))
            self.assertNotIn('ready', self.text.getvalue())
        for change in (dict(status='solved'), dict(status='failed'), dict(status='locked'), dict(status='abandoned'), dict(status='budget-time'),
                       dict(attempts_left=0), dict(attempts_left=2), dict(attempts_left=None), dict(status=None)):
            s = Server()
            s.change = change
            self.main(s, 'score', 'pad-crack', say='y')
            self.assertFalse(s.posts('/start'), change)
            self.assertIn('cannot be chosen', self.text.getvalue())
        for change in (dict(playtest=True), dict(budget=dict(time=600., actions=100, attempts=1)), dict(scoring=dict(base=500., t_ref=900.)),
                       dict(timing='sim'), dict(answer='measure'), dict(title='Practice (0 points)'), dict(status='open')):
            s = Server()
            s.change = change
            self.main(s, 'score', 'pad-crack', say='y')
            self.assertFalse(s.posts('/start'), change)
            self.assertIn('Not started', self.text.getvalue())
        s = Server()
        s.other = dict(x='try-hunt-cone-angle')                  # somebody uses the key
        self.main(s, 'score', 'pad-crack', say='y')
        self.assertFalse(s.posts('/start'))

    def test_exactly_one_attempt_also_at_the_door(self):
        for left in (0, 2, None):
            s = Server()
            s.change = dict(attempts_left=left)
            with self.assertRaises(Refused):
                self.started(s)
            self.assertFalse(s.posts('/start'), left)

    def test_a_human_key_may_play(self):
        s = Server(kind='human')
        self.main(s, 'score', 'patch-etched', say='y')
        self.assertIn('human', self.text.getvalue())
        self.assertEqual(len(s.posts('/start')), 1)

    def test_table_survives_a_lost_connection(self):
        s = Server()
        s.down = [('/me', 'GET', 'before')] * 4
        self.assertEqual(self.main(s, say=['', '0']), 0)
        self.assertIn('did not answer', self.text.getvalue())

    def test_no_start_without_the_confirmation(self):
        s = Server()
        g = guard(s)(KEY, 'pad-crack', True)
        with self.assertRaises(Refused):
            g.begin()
        with self.assertRaises(Refused):
            g.allow('hunt-cone-angle')
        self.assertFalse(s.posts('/start'))

    def test_what_the_client_lets_through(self):
        s = Server()
        g, q = self.started(s)
        for m, p in (('POST', '/v1/challenges/hunt-pad-crack/start'), ('POST', '/v1/challenges/hunt-pad-crack/restart'), ('POST', q.base + '/give-up'),
                     ('POST', q.base + '/submit'), ('DELETE', q.base), ('POST', '/v1/sessions'), ('POST', '/v1/sessions/other/controls'),
                     ('GET', '/v1/sessions/other/state'), ('POST', '/v1/challenges/hunt-cone-angle/start'), ('GET', '/v1/leaderboard')):
            with self.assertRaises(Refused):
                g.request(m, p)
        with self.assertRaises(Refused):
            g.begin()


class Lines(Base):
    def test_lost_start_is_picked_up(self):
        for when in ('before', 'after'):
            s = Server()
            s.down = [('/start', 'POST', when)]
            g, q = self.started(s)
            self.assertEqual((s.tries if when == 'before' else 1, len(s.sessions)), (1, 1))
            self.assertEqual(q.state()['run']['actions_used'], 0)

    def test_odd_start_reply_does_not_cost_the_hunt(self):
        s = Server()
        s.reply = dict(session=None, attempts_left=None, status='running')
        g, q = self.started(s)
        q.set(mag=500.)
        with self.assertRaises(Refused):                         # but another hunt is never touched
            s = Server()
            s.reply = dict(id='hunt-cone-angle')
            self.started(s)

    def test_controls_and_wait_are_repeated(self):
        s = Server()
        g, q = self.started(s)
        s.down = [('/controls', 'POST', 'before'), ('/controls', 'POST', 'after'), ('/wait', 'POST', 'before'), ('/image', 'GET', 'before')]
        q.set(mag=700.)
        q.acquire()
        self.assertFalse(s.down)

    def test_answer_goes_out_once(self):
        for down, n in ((['before'], 1), (['after'], 1), (['before', 'before'], 1), ([], 1)):
            s = Server()
            g, q = self.started(s)
            s.down = [('/submit', 'POST', k) for k in down]
            r = g.finish(q, dict(x=0., y=0.))
            self.assertEqual((len(s.answers), r['correct'], r['status']), (n, False, 'failed'))
            with self.assertRaises(Refused):
                g.finish(q, dict(x=0., y=0.))
            self.assertEqual(len(s.answers), n)

    def test_unclear_answer_is_never_sent_again(self):
        for what in ('attempts', 'session'):
            s = Server()
            g, q = self.started(s)
            s.down = [('/submit', 'POST', 'before')]
            real, n = g.attempts, []
            if what == 'attempts':                               # the server counts an attempt but still shows the run as open
                g.attempts = lambda z: n.append(1) or real(z) + len(n) - 1
            else:                                                # the open run is not the one this program started
                g.sessions = lambda: []
            with self.assertRaises(Refused):
                g.finish(q, dict(x=0., y=0.))
            self.assertFalse(s.answers)

    def test_attempts_are_checked_before_the_first_sending(self):
        for left, used in ((0, 0), (1, 1), (2, 0), (None, 0), (1, None)):
            s = Server()
            g, q = self.started(s)
            s.change, g.attempts = dict(attempts_left=left), lambda z: used
            with self.assertRaises(Refused):
                g.finish(q, dict(x=0., y=0.))
            self.assertFalse(s.answers, (left, used))

    def test_impossible_answers(self):
        s = Server()
        g, q = self.started(s)
        for a in (dict(x=1., y=0.), dict(x=float('nan'), y=0.), dict(value=1e-5), dict(x=0.)):
            with self.assertRaises(ValueError):
                g.finish(q, a)
        self.assertFalse(s.answers)


class Runs(Base):
    def test_nothing_found_or_stopped_leaves_the_run_open(self):
        for act in (lambda *a: None, mock.Mock(side_effect=RuntimeError('x')), mock.Mock(side_effect=KeyboardInterrupt)):
            s = Server()
            with mock.patch.dict(R.solvers.SOLVERS, {k: act for k in R.solvers.SOLVERS}):
                self.assertIn(self.main(s, 'score', 'patch-etched', say='y'), (0, 130))
            self.assertEqual((len(s.sessions), s.answers, s.posts('/give-up')), (1, [], []))
            with mock.patch.dict(R.solvers.SOLVERS, nj=lambda q, t, m, o, u, send: send(sure=True, x=0., y=0.)):      # and can be resumed
                self.main(s, 'score', 'patch-etched', say='n')
                self.assertIn('OPEN, the clock runs', self.text.getvalue())
                self.assertFalse(s.answers)
                self.main(s, 'score', 'patch-etched', say='y')
            self.assertEqual((len(s.answers), s.tries), (1, 2))

    def lost(self, act, used=(0, 0.), **more):
        """A scored patch-etched run that ends without a verdict, then the same command with --resume."""
        s = Server()
        shutil.rmtree(self.out / 'scored', ignore_errors=True)   # every fake server calls its session s1
        with mock.patch.dict(R.solvers.SOLVERS, nj=act, jie=lambda *a: None, strict=lambda *a: None):
            self.main(s, 'score', 'patch-etched', say='y')
        for q in s.sessions.values():                            # what the lost run had used
            was = q.state
            q.state = lambda: (lambda d: d['run'].update(actions_used=d['run']['actions_used'] + used[0], time_used=used[1]) or d)(was())
        seen = []
        with mock.patch.dict(R.solvers.SOLVERS, nj=lambda q, t, m, o, u, send: seen.append(1) or send(sure=True, x=2e-5, y=0.)):
            code = self.main(s, 'score', 'patch-etched' , say='y')
        return s, seen, code

    def test_resume_measures_again_only_with_enough_left(self):
        s, seen, _ = self.lost(lambda *a: None)
        self.assertEqual((seen, len(s.answers)), ([1], 1))
        for used in ((140, 100.), (10, 585.)):
            s, seen, code = self.lost(lambda *a: None, used)
            self.assertEqual((seen, s.answers, len(s.sessions)), ([], [], 1), used)
            self.assertIn('too little is left', self.text.getvalue())

    def test_resume_sends_the_saved_answer(self):
        def crash(q, t, m, o, u, send):                          # it dies between saving and sending
            with mock.patch('scored_guard.Guard.finish', side_effect=RuntimeError('lost')):
                send(sure=True, x=1e-5, y=0.)
        s, seen, _ = self.lost(crash)
        self.assertEqual((seen, s.answers), ([], [dict(x=1e-5, y=0.)]))

    def test_resume_sends_an_unsure_one_when_little_is_left(self):
        def unsure(q, t, m, o, u, send):
            send(sure=False, x=1e-5, y=0.)
            raise KeyboardInterrupt
        s, seen, _ = self.lost(unsure, (140, 100.))
        self.assertEqual((seen, s.answers), ([], [dict(x=1e-5, y=0.)]))
        s, seen, _ = self.lost(unsure)                           # with enough left it is measured again
        self.assertEqual((seen, s.answers), ([1], [dict(x=2e-5, y=0.)]))

    def resumed(self, task, answer, view, seconds):
        """The requests after --resume with a saved answer."""
        s = Server()
        g, q = self.started(s, task)
        d = self.out / 'scored' / 'old'
        shutil.rmtree(self.out / 'scored', ignore_errors=True)
        d.mkdir(parents=True)
        with contextlib.redirect_stdout(io.StringIO()):
            R.keep(d, 'sending', 'hunt-' + task, q.id, answer, True, view(q.get()))
        for k, text in enumerate(('', '{', '[1, 2]', '{"a": 1}', '[{"hunt": "hunt-pad-crack"}]')):      # damaged files of other runs
            (self.out / 'scored' / f'bad{k}').mkdir()
            (self.out / 'scored' / f'bad{k}' / 'answer.json').write_text(text)
        z = s.sessions[q.id]
        was = z.state
        z.state = lambda: (lambda e: e['run'].update(time_used=seconds) or e)(was())
        n = len(s.log)
        self.main(s, 'score', task , say='y')
        self.assertEqual(s.answers, [answer], self.text.getvalue())
        return [p.rsplit('/', 1)[1] for m, p in s.log[n:] if m == 'POST']

    def test_resume_moves_only_when_needed(self):
        same, moved = (lambda c: {k: c[k] for k in ('stageX', 'mag')}), (lambda c: dict(stageX=c['stageX'] + 5e-5, mag=c['mag']))
        self.assertIn('controls', self.resumed('patch-etched', dict(x=1e-5, y=0.), moved, 100.))
        for task, answer, view, seconds in (('patch-etched', dict(x=1e-5, y=0.), moved, 580.), ('patch-etched', dict(x=1e-5, y=0.), same, 100.),
                                            ('patch-unetched', dict(value=2e-5), moved, 100.)):
            self.assertEqual(self.resumed(task, answer, view, seconds), ['start', 'submit'], (task, seconds))

    def test_saving_never_stops_the_answer(self):
        with contextlib.redirect_stdout(io.StringIO()), mock.patch.object(R.os, 'replace', side_effect=OSError('full')):
            R.keep(self.out, 'sending', 'hunt-pad-crack', 's', dict(x=0., y=0.), True, {})
        self.assertFalse((self.out / 'answer.json').exists())

    def test_resume_never_answers_twice(self):
        s = Server()
        g, q = self.started(s, 'patch-etched')
        with mock.patch.object(fake_server.Sample, 'state', autospec=True, side_effect=lambda z, f=fake_server.Sample.state: f(z)):
            s.left = 0                                           # the server: the attempt was used, the run still shows as open
            self.main(s, 'score', 'patch-etched' , say='y')
        self.assertFalse(s.answers)
        self.assertIn('already used', self.text.getvalue())

    def test_key_is_typed_for_a_scored_hunt(self):
        s = Server()
        with mock.patch.object(R.getpass, 'getpass', lambda *a: ''):     # the one in SEMTWIN_KEY is not used
            self.assertEqual(self.main(s, 'score', 'pad-crack', say='y'), 1)
        self.assertFalse(s.log)
        with mock.patch.object(R, 'at_terminal', lambda: False):
            self.assertEqual(self.main(s, 'score', 'pad-crack', say='y'), 1)
        self.assertFalse(s.log)

    def test_the_menu_is_fresh_after_every_run(self):
        s = Server()
        s.entry = lambda name, real=s.entry: dict(real(name), score=800. if s.status[name.split('hunt-')[1]] == 'solved' else None,
                                                  attempts_left=0 if s.status[name.split('hunt-')[1]] in ('solved', 'failed') else 1)
        def right(q, t, m, o, u, send):
            s.left = 1
            z = s.sessions[q.id]
            z.submit = lambda **a: dict(correct=True, reason='correct')
            send(sure=True, x=0., y=0.)
        with mock.patch.dict(R.solvers.SOLVERS, nj=right, jie=right, strict=right):
            self.assertEqual(self.main(s, say=['1', 'y', '1', '3', 'y', '3', '0']), 0)
        text = self.text.getvalue()
        self.assertEqual((len(s.posts('/start')), len(s.answers)), (2, 2))
        self.assertEqual(text.count('cannot be chosen: done'), 2)
        self.assertEqual([f'{v}.0' in text for v in (800, 1600)], [True, True])
        self.assertEqual(len([q for q in self.asked if 'Number' in q]), 5)

    def test_practice_menu(self):
        s = Server()
        s.left = 3
        with mock.patch.dict(R.solvers.SOLVERS, nj=lambda q, t, m, o, u, send: send(sure=True, x=0., y=0.)):
            self.assertEqual(self.main(s, '--practice', say=['1', 'y', '0']), 0)
        self.assertFalse([p for m, p in s.log if '/hunt-' in p])
        self.assertEqual(len(s.answers), 1)

    def test_one_program_at_a_time(self):
        with R.alone():
            self.assertEqual(self.main(Server(), 'list'), 1)
        self.assertIn('another window', self.text.getvalue())

    def test_rehearsal_never_touches_a_scored_hunt(self):
        s = Server()
        s.left = 3
        self.main(s, 'rehearse', 'patch-etched')
        self.assertFalse([p for m, p in s.log if '/hunt-' in p])
        self.assertTrue(s.posts('try-hunt-patch-etched/start'))
        self.assertFalse(s.sessions)

    def test_no_key_in_the_files(self):
        s = Server()
        self.main(s, 'score', 'patch-etched', say='y')
        f = [p for p in self.out.rglob('*') if p.is_file()]
        self.assertTrue(f)
        self.assertFalse([p for p in f if KEY.encode() in p.read_bytes()])


class Whole(Base):
    def test_all_nine(self):
        for k, t in enumerate(TASKS):
            s = Server(700 + k)
            self.main(s, 'score', t, say='y')
            row = json.loads((self.out / 'scored' / 'results.jsonl').read_text().splitlines()[-1])
            self.assertEqual((row['errors'], len(s.posts('/start')), s.posts('/give-up'), s.posts('/restart')), ([], 1, [], []), t)
            self.assertEqual(s.answers, [row['answer']] if row['answer'] else [], t)
            if t != 'cone-angle':                                # the fake pillars cannot be measured
                self.assertTrue(row['answer'], t)
                self.assertEqual(row['score'], 800. if row['correct'] else 0.)


if __name__ == '__main__':
    unittest.main()
