"""The nine scored hunts from a menu. Every run is chosen and confirmed by a person.

    python run_scored.py                       the menu: choose a number, confirm with y. REAL SCORE, one attempt per hunt
    python run_scored.py --practice            the same menu on the zero-point practice tasks, to try it
    python run_scored.py list                  only the table, nothing can be started
    python run_scored.py rehearse pad-crack    the practice task without the menu

The answer is sent automatically, also when the agent is not sure. A fixed guess is never sent. 600 s and 150 actions.
A scored run is never restarted and never given up by this program. Ctrl-C stops the program, not the clock of the server: start the menu
again and choose the open hunt to go on with it.
"""
import argparse
import contextlib
import fcntl
import getpass
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import httpx
from semtwin import TwinError

import beam
import column
import finish
import prep
import solvers
import streaks
from scored_guard import TASKS, Guard, Refused, stranger, table

HERE = Path(__file__).resolve().parent
OUT = HERE / 'outputs'
STEPS = 'bb22c08 + Yilong 44eb2a2 fast, 1 fine round'                              # particle-find, particle-size, track-crack, track-short, cone-angle: Yilong's final


def version():
    """Changes when any program or setting changes: results of different versions are not mixed."""
    h = hashlib.sha256()
    for f in sorted(p for q in ('*.py', 'agent/*.py', 'strict/**/*.py', 'lab/**/*.py', 'lab/**/*.json', 'src/**/*.py', 'lab/data/*.onnx',
                                   'shared/mems_s7_reference/*.png', 'shared/mems_s7_reference/meta.json') for p in HERE.glob(q)):
        if 'test' not in f.name:
            h.update(str(f.relative_to(HERE)).encode() + f.read_bytes())
    return h.hexdigest()[:7]


class Tee:
    def __init__(self, *to):
        self.to = to

    def write(self, s):
        for t in self.to:
            t.write(s)

    def flush(self):
        for t in self.to:
            t.flush()


def usage(session):
    r = session.state()
    run = r.get('run') or {}
    return int(run.get('actions_used') or 0), float(run.get('time_used') or 0.), bool((r.get('readouts') or {}).get('touchAlarm'))


def drift(ro):
    """Movement of the picture by charging [m], as the panel shows it; 0 when it shows none."""
    m = re.search(r'charge drift\s*([\d.]+)\s*(nm|[µμ]m|mm)', str((ro.get('panel') or {}).get('stageMeta', '')))
    return float(m[1]) * {'n': 1e-9, 'm': 1e-3}.get(m[2][0], 1e-6) if m else 0.


def usable(img):
    """Not black, not white, and with some structure. The same limits as `valid` in strict.py."""
    a = img[::3, ::3]
    return bool((a < 128).mean() < .65 and (a > 65400).mean() < .6 and cv2.blur(a.astype('f'), (3, 3)).std() > 160)


VIEW = ('stageX', 'stageY', 'mag', 'focus', 'stigX', 'stigY', 'tilt', 'rot', 'srot', 'bsX', 'bsY', 'hv', 'spot', 'detector', 'brightness',
        'contrast', 'res', 'dwell', 'reduced')


# Material per task. The bare chip charges: both track tasks went from 0 of 4 to 4 of 4 with the coat. Both misses of the particle tasks
# (17 December, 10:01 and 10:02) were on the same chip, with 1.1 to 2 um of charge drift. The other tasks were right without.
COAT = {t: 'c' for t in ('track-crack', 'track-short', 'particle-find', 'particle-size')}


# Most actions and seconds of this task in practice with bb22c08 (17 December), for the decision whether a lost run can be measured again.
NEED = {'patch-etched': (14, 16), 'patch-unetched': (22, 22), 'pad-crack': (26, 28), 'particle-find': (45, 51), 'particle-size': (88, 124),
        'track-crack': (92, 154), 'track-short': (120, 185), 'gap-particle': (101, 137), 'cone-angle': (79, 109)}


def keep(out, what, name, session, answer, sure, view):
    """Write an answer to the disk before it is needed, so that a crash does not lose it."""
    f, new = out / 'answer.json', out / 'answer.tmp'
    try:
        with open(new, 'w') as g:                                # first complete on the disk, then in place: never half a file
            json.dump(read(f) + [dict(what=what, hunt=name, session=session, answer=answer, sure=bool(sure), view=view)], g, indent=1)
            g.flush()
            os.fsync(g.fileno())
        os.replace(new, f)
    except (OSError, TypeError, ValueError) as e:                # a full disk must not stop the answer itself
        print(f'  the answer could not be saved: {type(e).__name__}: {e}')


def read(f):
    """The saved answers in one file. A damaged or strange file counts as empty."""
    try:
        rows = json.loads(f.read_text())
        return [q for q in rows if isinstance(q, dict) and {'what', 'hunt', 'session', 'answer', 'sure', 'view'} <= set(q)
                and isinstance(q['answer'], dict) and isinstance(q['view'], dict)] if isinstance(rows, list) else []
    except (OSError, ValueError):
        return []


def saved(name, session):
    """The answer that a lost run of this very session had ready: the one it was sending, else its first unsure one."""
    rows = [q for f in sorted((OUT / 'scored').glob('*/answer.json')) for q in read(f) if q['hunt'] == name and q['session'] == session]
    return next((q for q in reversed(rows) if q['what'] == 'sending'), rows[0] if rows else None)


def go_on(name, task, session, a, s):
    """For --resume: ('send', answer) or ('measure', None), or Refused. Nothing was changed yet."""
    tries = (session.state().get('run') or {}).get('attempts_used')
    left_a, left_s, q = solvers.ACTIONS - a, solvers.SECONDS - s, saved(name, session.id)
    print(f'  resume: {left_a} actions and {left_s:.0f} s left, answers used {tries}, saved answer: {"yes" if q else "no"}')
    if tries != 0:
        raise Refused('the one answer was already used, or the server does not say')
    enough = left_a >= NEED[task][0] and left_s >= 1.3 * NEED[task][1]
    if q and left_a >= 1 and left_s > 5 and (q['what'] == 'sending' or not enough):
        return 'send', q
    if enough:
        return 'measure', None
    raise Refused(f'too little is left to measure again ({task} needs about {NEED[task][0]} actions and {NEED[task][1]} s), and no answer was saved')


def play(c, ver, resume=False):
    """run_practice.play of the practice build, with the client of this one hunt. Never gives up or restarts a scored run."""
    task, name, choice = c.task, c.name, 'auto'
    material = None if task in solvers.YJ else COAT.get(task)       # Yilong's flags do their own coat
    out = OUT / ('scored' if c.scored else 'rehearsal') / f"{time.strftime('%m%d_%H%M%S')}_{task}_{choice}"
    for k in range(2, 100):                                      # two runs within one second
        if not out.exists():
            break
        out = out.with_name(out.name.split('-r')[0] + f'-r{k}')
    out.mkdir(parents=True)
    row = dict(scored=c.scored, score=None, coat=dict(coat='none'), task=task, choice=choice, version=ver, when=time.strftime('%Y-%m-%d %H:%M:%S'), folder=out.name, solver=None, correct=None,
               reason='no answer', seconds=None, actions=None, alarm=False, answer=None, sure=None, errors=[])
    session = None
    began = time.time()
    with open(out / 'requests.jsonl', 'w') as requests, open(out / 'log.txt', 'w') as f, contextlib.redirect_stdout(Tee(sys.__stdout__, f)):
        print(f'\n=== {task}  ({time.strftime("%H:%M:%S")})')
        try:
            c.log = lambda q: requests.write(json.dumps(dict(t=round(time.time() - began, 2), **q), default=str) + '\n')
            session, meta = c.begin(resume)
            a0, s0, _ = usage(session)
            print(f'  started: {a0} actions, {s0:.0f} s used')
            todo, old = go_on(name, task, session, a0, s0) if resume else ('measure', None)
            session = session if task in solvers.YJ else beam.Steady(session)
            (out / 'task.json').write_text(json.dumps(meta, indent=1))

            held, plan = [], solvers.order(task, choice) if todo == 'measure' else []

            def give(who, sure, answer):
                if version() != ver:
                    raise RuntimeError('a program was changed during the run, so nothing is sent')
                if 'x' in answer:                                # the target must be in view when the answer arrives
                    ro = session.state()['readouts']
                    if max(abs(ro['stage'][k] - answer[k]) for k in 'xy') > 250 * ro['pixel']:
                        print('  moving to the answer')
                        session.set(stageX=answer['x'], stageY=answer['y'])
                        session.wait(.25)
                        session.acquire()
                if task in ('track-crack', 'track-short') and who != 'yj':       # gap-particle does it in grain.py
                    way, done = (col.get('drift') or {}).get('direction'), dict(ok=False, why='no actions left')
                    if usage(session)[0] + 14 <= solvers.ACTIONS:
                        try:
                            done = finish.polish(column.Undrift(session, way) if way else session, answer['x'], answer['y'],
                                                 col['focus'] if col['ok'] else None)
                            cv2.imwrite(str(out / 'answer.png'), session.image())
                        except Exception as e:                   # the answer is still worth sending, but not as a sure one
                            done = dict(ok=False, why=f'{type(e).__name__}: {e}')
                            row['errors'].append(f'finish: {type(e).__name__}: {e}')
                            traceback.print_exc(file=f)
                    row['finish'] = done
                    last = done.get('last')
                    if sure and not (done['ok'] and last is not None and math.isfinite(last) and last > 0):
                        print(f"  the target was not seen in focus at the end ({done.get('why')}), so this does not count as sure")
                        sure = False
                a, s, alarm = usage(session)
                if getattr(session, 'weak_frame', False):
                    sure = False
                row.update(answer=answer, sure=sure, seconds=round(s, 1), actions=a + 1, alarm=alarm, solver=who, reason='sent, no reply')
                now = session.get()
                keep(out, 'sending', name, session.id, answer, sure, {k: now[k] for k in VIEW if k in now})
                reply = c.finish(session, answer)
                row.update(correct=bool(reply.get('correct')), reason=str(reply.get('reason')), reply=reply, score=reply.get('score'))
                return reply

            def room():
                a, s, _ = usage(session)
                return a <= 120 and s <= 420

            def send(sure=None, seen=True, **answer):
                if row['answer'] is not None:
                    raise RuntimeError('an answer was already sent')
                if not seen:
                    print(f'  {who} saw nothing, its fixed guess is not used')
                    return dict(held=True)
                if who == 'yj':                                  # Yilong's policy decides itself, as in the scored runs of 17 December
                    return give(who, bool(sure), answer)
                if task == 'cone-angle' and who == 'nj' and not sure and 'value' in answer:
                    print('  one uncertain NJ angle, skipping strict')
                    return give(who, False, answer)
                if sure and who == 'jie' and 'x' in answer and not (col.get('drift') or {}).get('direction'):      # nj corrects the charge drift, strict refuses it, jie only warns
                    d = drift(session.readouts())
                    if d > .8 * float(meta['answer_format']['tolerance']):
                        print(f'  charging has moved the picture by {d * 1e6:.2f} um, so this does not count as sure')
                        sure = False
                shifted = 'x' in answer and task in column.TASKS and not (col['ok'] and col.get('sure') and (col.get('centre') or {}).get('ok'))
                if shifted:                                      # seen twice, but the server also wants it sharp and in its true place
                    print('  the column is not verified, so a place does not count as sure')
                    sure = False
                friend = next((w for w, q, _ in held if w != who and not shifted and solvers.same(answer, q, meta)), None)
                # Shared particle measurements cannot certify one another or replace a focus check.
                if task in ('particle-size', 'particle-find'):
                    friend = None
                if friend:
                    print(f'  {who} found the same as {friend}')
                if not (sure or friend):
                    print(f'  {who} is not sure')
                    now = session.get()
                    held.append((who, answer, {k: now[k] for k in VIEW if k in now}))
                    keep(out, 'unsure', name, session.id, answer, False, held[-1][2])
                    return dict(held=True)
                return give(who, bool(sure or friend), answer)

            def again(q):
                """The saved answer of the lost run. Nothing is measured. A size or an angle needs no view. A place is brought back into
                view only if the microscope is elsewhere and there is time for it."""
                a, s, alarm = usage(session)
                now = session.get()
                there = all(now.get(k) == v or isinstance(v, (int, float)) and math.isclose(now.get(k) or 0., v, rel_tol=1e-6, abs_tol=1e-9)
                            for k, v in q['view'].items())
                if 'x' in q['answer'] and not there and a + 2 <= solvers.ACTIONS and solvers.SECONDS - s >= 30:
                    session.set(**q['view'])
                    session.wait(.5)
                    session.acquire()
                    a, s, alarm = usage(session)
                row.update(answer=q['answer'], sure=q['sure'], seconds=round(s, 1), actions=a + 1, alarm=alarm, solver='saved', reason='sent, no reply')
                reply = c.finish(session, q['answer'])
                row.update(correct=bool(reply.get('correct')), reason=str(reply.get('reason')), reply=reply, score=reply.get('score'))

            if todo == 'send':
                print('  sending the saved answer')
                again(old)
            elif material and material != 'none' and 'coat' not in (meta.get('locked') or []):
                # A refused coat with recovered vacuum and beam returns ok=False.
                # Exceptions mean recovery is unconfirmed. The outer handler closes this practice session.
                row['coat'] = dict(coat='unknown', requested=material)
                row['coat'] = prep.coat(session, material)
                row['coat']['requested'] = material
            col = dict(ok=False)
            if task in column.TASKS and todo == 'measure' and task not in solvers.YJ:
                try:
                    col = column.align(session, task, out=out)
                    print('  column:', {k: v for k, v in col.items() if k in ('ok', 'sure', 'spec', 'ax', 'ay', 'f0', 'rms', 'second', 'why', 'actions')}, 'centre [px]:', (col.get('centre') or {}).get('px'))
                except Exception as e:
                    row['errors'].append(f'column: {type(e).__name__}: {e}')
                    traceback.print_exc(file=f)
                (out / 'column.json').write_text(json.dumps(col, indent=1, default=str))
            row['column'] = {k: col.get(k) for k in ('ok', 'sure', 'ax', 'ay', 'f0', 'rms', 'why')}
            for who in plan:
                a, s, _ = usage(session)
                if who != plan[0] and not room():
                    print(f'  not enough left for {who}: {a} actions, {s:.0f} s used')
                    break
                print(f'  agent {who} plays')
                if who != plan[0]:
                    session.set(reduced=False)                   # the agent before may have stopped during a small focus scan
                try:
                    if col['ok']:                                # nj reads the stigmators, the other two write zero
                        session.set(stigX=col['stigX'], stigY=col['stigY'], focus=col['focus'])
                    shown = streaks.Clean(session) if task in column.TASKS and who not in ('grain', 'yj') else session      # grain.py tells dashes itself
                    way = (col.get('drift') or {}).get('direction')
                    shown = column.Undrift(shown, way) if way and task in column.TASKS else shown
                    shown = column.Corrected(shown, col['stigX'], col['stigY']) if col['ok'] and who not in ('nj', 'grain') else shown
                    solvers.SOLVERS[who](shown, task, meta, out, (a + bool(col['ok']), s), send)
                except Exception as e:                           # the run goes on with the next agent, the reason is kept
                    row['errors'].append(f'{who}: {type(e).__name__}: {e}')
                    traceback.print_exc(file=f)
                    print(f'  {who} stopped: {type(e).__name__}: {e}')
                if row['answer'] is not None:
                    break
            if row['answer'] is None and held:                   # nobody is sure. No answer is worth no more than a wrong one
                who, answer, view = held[0]                      # the first in the order of solvers.ORDER
                if usage(session)[0] + 3 > solvers.ACTIONS:      # too late to go back: the last one is still in view
                    who, answer, view = held[-1]
                else:
                    session.set(**view)
                    session.wait(.5)
                    session.acquire()
                if usable(session.image()):
                    print(f'  nobody is sure: sending what {who} saw')
                    give(who, False, answer)
                else:
                    print('  nobody is sure and the last picture is not usable: nothing is sent')
            if row['answer'] is None:
                a, s, alarm = usage(session)
                row.update(seconds=round(s, 1), actions=a, alarm=alarm)
        except Refused as e:
            row['reason'] = str(e)
        except KeyboardInterrupt:
            row['reason'] = 'stopped by the person'
            raise
        except Exception as e:
            row['errors'].append(f'{type(e).__name__}: {e}')
            traceback.print_exc(file=f)
        finally:
            if session is not None and not row['correct'] and not c.scored:      # a rehearsal is closed, a scored run never
                try:
                    if session.id in {q.id for q in c.sessions()}:
                        session.give_up()
                except Exception as e:
                    print(f'  could not end the run ({type(e).__name__}: {e}); it closes by itself')
            row['beam'] = list(getattr(session, 'repairs', []))
            (out / 'result.json').write_text(json.dumps(row, indent=1, default=str))
            if row['reason'] != 'stopped by the person':
                with open(out.parent / 'results.jsonl', 'a') as g:
                    g.write(json.dumps(row, default=str) + '\n')
        c.log = None
        word = {True: 'CORRECT', False: 'WRONG', None: 'NO ANSWER'}[row['correct']]
        print(f"  {word}  {row['reason']}  agent {row['solver']}  {row['seconds']} s  {row['actions']} actions" + (f"  SCORE {row['score']}" if c.scored else ''))
        if c.scored and session is not None and row['correct'] is None:
            print(f'  No verdict. The run may still be open and its clock runs. See the menu.')
        for e in row['errors']:
            print('  error:', e[:300])
    return row


def load_all(task):
    """Everything that could fail at the import or first use, before a clock runs."""
    import grain, practice_task, size, spot                      # noqa: E401, F401
    import numpy as np
    from lab.policies import get_policy
    get_policy(json.loads((HERE / 'lab/data/live_params.json').read_text())['hunt-' + task]['policy'])
    if task == 'cone-angle':
        from lab.recog.cone_net_onnx import predict
        if not np.isfinite(predict([np.random.default_rng(0).integers(0, 255, (768, 1024), np.uint8)])).all():
            raise Refused('the cone-angle network does not work on this computer')


ORDER = ('patch-etched', 'patch-unetched', 'pad-crack', 'particle-find', 'particle-size', 'track-crack', 'track-short', 'gap-particle', 'cone-angle')
assert set(ORDER) == set(TASKS)


def choice(q, scored, blocked):
    """(what can be done with this hunt: 'start', 'resume' or None, the words for the menu)."""
    status = q.get('status')
    if blocked or not q:
        return None, 'not possible' if q else 'not on the server'
    if not scored:
        return (None, 'locked') if status == 'locked' else (None, 'open in another window?') if status == 'open' else ('start', 'ready')
    if status == 'available' and q.get('attempts_left') == 1:
        return 'start', 'ready'
    if status == 'open':
        return 'resume', 'OPEN, the clock runs'
    return None, {'solved': 'done', 'failed': 'done', 'locked': 'locked'}.get(status, f'closed ({status})')


def identity(me):
    print(f"\nTeam      {me.get('team')}\nOperator  {me.get('operator')}\nType      {me.get('kind')}")


def show(rows, scored, blocked):
    print(f"\n     {'hunt':18s}{'':24s}{'attempts left':>14s}{'score':>9s}")
    for n, t in enumerate(ORDER, 1):
        q = rows[t]
        what, words = choice(q, scored, blocked)
        left, score = q.get('attempts_left'), q.get('score')
        print(f" {n if what else '-'}   {t:18s}{words:24s}{'-' if left is None else left:>14}{'-' if score is None else score:>9}")
    print(' 0   exit' + ('' if not scored else f"{'total score':>50s}{sum(float(q.get('score') or 0) for q in rows.values()):>15.1f}"))


def at_terminal():
    return sys.stdin.isatty() and sys.stdout.isatty()


@contextlib.contextmanager
def alone():
    """Only one of these programs at a time on this computer."""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'running.lock', 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused('this program is already running in another window') from None
        yield


def one(make, task, scored, ver, resume=False, sure=lambda: True):
    """One run of one hunt. `sure` asks the person, after everything that can be checked before a start was checked."""
    load_all(task)
    c = make(task, scored)
    try:
        c.ready(resume)
        if not sure():
            print('Nothing was started.')
            return None
        c.allow(c.name)
        return play(c, ver, resume)
    finally:
        c.close()


def menu(make, scored, ver, ask):
    c = make(ORDER[0], False)
    try:
        while True:
            try:
                me = c.me()
                rows, blocked = table(c, scored), stranger(me) if scored else []
            except (httpx.TransportError, TwinError) as e:
                print(f'\nThe server did not answer ({type(e).__name__}).')
                if ask('Enter to try again, 0 to exit: ').strip() == '0':
                    return 0
                continue
            identity(me)
            print('\nSCORED HUNTS, one attempt each' if scored else '\nPRACTICE, zero points')
            show(rows, scored, blocked)
            if blocked:
                print('This key cannot play scored hunts: ' + '; '.join(blocked))
            said = ask('\nNumber (1-9), 0 to exit: ').strip()
            if said == '0':
                return 0
            if said not in [str(n) for n in range(1, 10)]:
                print('Please type one number from 0 to 9.')
                continue
            task = ORDER[int(said) - 1]
            what, words = choice(rows[task], scored, blocked)
            if not what:
                print(f'{task} cannot be chosen: {words}.')
                continue

            def sure():
                print(f"\n{rows[task].get('title') or task}" + ('' if not scored else '\nREAL SCORE, ONE ATTEMPT. ' + (
                    'The clock is running.' if what == 'resume' else 'The clock starts at once.') + ' The answer is sent automatically.'))
                return ask(f"{'Go on with' if what == 'resume' else 'Start'} {task} as {me.get('operator')}? [y/N] ").strip().lower() == 'y'
            try:
                one(make, task, scored, ver, what == 'resume', sure)
            except Refused as e:
                print(f'Not started: {e}')
            except (httpx.TransportError, TwinError) as e:
                print(f'Not started: the server did not answer ({type(e).__name__}).')
    finally:
        c.close()


def main(argv=None, guard=Guard, ask=input):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument('what', nargs='?', default='menu', choices=('menu', 'list', 'rehearse'))
    ap.add_argument('hunts', nargs='*', metavar='hunt', help='only for rehearse: ' + ', '.join(ORDER))
    ap.add_argument('--practice', action='store_true', help='the menu on the zero-point practice tasks')
    a = ap.parse_args(argv)
    if bool(a.hunts) != (a.what == 'rehearse') or len(set(a.hunts)) != len(a.hunts) or a.practice and a.what != 'menu':
        ap.error('hunts only with rehearse, each once. --practice only with the menu')
    for t in a.hunts:
        if t not in TASKS:
            ap.error(f"unknown hunt {t}. Known: {', '.join(ORDER)}")
    scored = a.what == 'menu' and not a.practice
    if scored and not at_terminal():
        print('Scored hunts are started only by a person at a terminal. Nothing was started.')
        return 1
    # for scored hunts the key is always typed in: one that lies in the environment could be the wrong one
    key = ((not scored and os.environ.get('SEMTWIN_KEY')) or getpass.getpass('Paste your virtual SEM key (nothing will show), then Enter: ')).strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{20,128}', key):
        print('That is not a complete key (20 to 128 letters, digits, - or _). Copy it again. Nothing was sent.')
        return 1
    ver, make = version(), lambda task, s: guard(key, task, s)
    print(f'Program {ver}, measuring steps of {STEPS}.')
    awake = subprocess.Popen(['caffeinate', '-i', '-w', str(os.getpid())]) if sys.platform == 'darwin' else None      # or the Mac goes to sleep
    try:
        with alone():
            if a.what == 'menu':
                return menu(make, scored, ver, ask)
            c = make(ORDER[0], False)
            try:
                me = c.me()
                identity(me)
                print('For scored hunts: ' + ('; '.join(stranger(me)) or 'ok'))
                if a.what == 'list':
                    show(table(c), True, stranger(me))
                    return 0
            finally:
                c.close()
            return 0 if all([bool((one(make, t, False, ver) or {}).get('correct')) for t in a.hunts]) else 2
    except (Refused, httpx.TransportError, TwinError) as e:
        print(f'Stopped: {type(e).__name__}: {e}')
        return 1
    except (KeyboardInterrupt, EOFError):
        print('\nStopped.' + (' The clock of an open scored run goes on. Start the menu again and choose it to go on.' if scored else ''))
        return 130
    finally:
        if awake:
            awake.terminate()


if __name__ == '__main__':
    sys.exit(main())
