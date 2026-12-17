"""Run the agent on the zero-point PRACTICE tasks, from start to answer, without a person in between.

    python run_practice.py                                 all nine tasks, one new sample each
    python run_practice.py patch-etched pad-crack          only these
    python run_practice.py patch-etched --solver each      compare the agents, one new sample each
    python run_practice.py patch-etched --rounds 2         two new samples
    python run_practice.py --report                        the table again (no key, no server)

Practice answers are sent automatically and count zero points. Scored tasks cannot be reached (practice_guard.py).
One answer per run, 600 s and 150 actions, as in the scored tasks. Ctrl-C ends the open run cleanly.
"""
import argparse
import contextlib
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

import beam
import column
import finish
import prep
import solvers
import streaks
from practice_guard import PracticeClient, Refused

HERE = Path(__file__).resolve().parent
URL = os.environ.get('SEMTWIN_URL', 'https://virtual-sem-hackathon.bracara-photonics.com')
OUT = HERE / 'outputs' / 'practice'
MOST_S, MOST_ACTIONS = 480., 120                                 # a run is good enough below these


def version():
    """Changes when any program or setting changes: results of different versions are not mixed."""
    h = hashlib.sha256()
    for f in sorted(p for q in ('*.py', 'agent/*.py', 'strict/**/*.py', 'lab/**/*.py', 'lab/**/*.json', 'src/**/*.py') for p in HERE.glob(q)):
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


def submit(c, session, name, answer):
    """Send the answer once. After a broken connection ask the server what it knows before anything is sent again."""
    most = .0006 if 'x' in answer else math.pi / 2 if name.endswith('cone-angle') else .001
    if not all(math.isfinite(v) and abs(v) <= most for v in answer.values()) or not answer.get('value', 1) > 0:
        raise ValueError(f'impossible answer: {answer}')
    left = c.challenge(name).get('attempts_left')
    try:
        return session.submit(**answer)
    except httpx.TransportError:
        now = c.challenge(name)
        if now.get('status') == 'solved':
            return dict(correct=True, reason='correct (the reply was lost)', status='solved')
        if now.get('status') != 'open' or now.get('attempts_left') != left:
            return dict(correct=False, reason='wrong (the reply was lost)', status=now.get('status'))
        return session.submit(**answer)                          # it never arrived


VIEW = ('stageX', 'stageY', 'mag', 'focus', 'stigX', 'stigY', 'tilt', 'rot', 'srot', 'bsX', 'bsY', 'hv', 'spot', 'detector', 'brightness',
        'contrast', 'res', 'dwell', 'reduced')


# Material per task. The bare chip charges: both track tasks went from 0 of 4 to 4 of 4 with the coat. Both misses of the particle tasks
# (17 December, 10:01 and 10:02) were on the same chip, with 1.1 to 2 um of charge drift. The other tasks were right without.
COAT = {t: 'c' for t in ('track-crack', 'track-short', 'particle-find', 'particle-size')}


def play(c, task, choice, ver, learn_size=False, coat=None):
    material = COAT.get(task) if coat is None else coat
    name = 'try-hunt-' + task
    out = OUT / f"{time.strftime('%m%d_%H%M%S')}_{task}_{choice}"
    for k in range(2, 100):                                      # two runs within one second
        if not out.exists():
            break
        out = out.with_name(out.name.split('-r')[0] + f'-r{k}')
    out.mkdir(parents=True)
    row = dict(coat=dict(coat='none'), task=task, choice=choice, version=ver, when=time.strftime('%Y-%m-%d %H:%M:%S'), folder=out.name, solver=None, correct=None,
               reason='no answer', seconds=None, actions=None, alarm=False, answer=None, sure=None, errors=[])
    session = None
    began = time.time()
    with open(out / 'requests.jsonl', 'w') as requests, open(out / 'log.txt', 'w') as f, contextlib.redirect_stdout(Tee(sys.__stdout__, f)):
        print(f'\n=== {task}  ({time.strftime("%H:%M:%S")})')
        try:
            c.log = lambda q: requests.write(json.dumps(dict(t=round(time.time() - began, 2), **q), default=str) + '\n')
            session, meta = c.begin(name)
            session = beam.Steady(session)
            (out / 'task.json').write_text(json.dumps(meta, indent=1))

            held, plan = [], solvers.order(task, choice)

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
                if task in ('track-crack', 'track-short'):       # gap-particle does it in grain.py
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
                if session.weak_frame:
                    sure = False
                row.update(answer=answer, sure=sure, seconds=round(s, 1), actions=a + 1, alarm=alarm, solver=who, reason='sent, no reply')
                reply = submit(c, session, name, answer)
                row.update(correct=bool(reply.get('correct')), reason=str(reply.get('reason')), reply=reply)
                if learn_size and task == 'particle-size' and reply.get('reason') == 'value out of tolerance' and reply.get('status') == 'open' \
                        and (reply.get('attempts_left') or 0) >= 1:
                    row['learn'] = learn(answer['value'])
                return reply

            def learn(v):
                """Only with --learn-size. Practice gives three answers per run. The first one alone counts here, as in a scored run. The others
                tell in which direction a diameter was wrong, because the server only says "out of tolerance" (4 %)."""
                log = []
                for f in (1.08, .925):
                    q = submit(c, session, name, dict(value=v * f))
                    log.append(dict(factor=f, reply=q))
                    if q.get('correct'):
                        print(f'  for learning: {v * f * 1e6:.2f} um is accepted, so the true size is {v * f / 1.04e-6:.2f} to {v * f / .96e-6:.2f} um')
                        break
                    if not q.get('attempts_left') or q.get('status') != 'open':
                        break
                else:
                    print('  for learning: neither 8 % more nor 7.5 % less is accepted')
                return log

            def room():
                a, s, _ = usage(session)
                return a <= 120 and s <= 420

            def send(sure=None, seen=True, **answer):
                if row['answer'] is not None:
                    raise RuntimeError('an answer was already sent')
                if not seen:
                    print(f'  {who} saw nothing, its fixed guess is not used')
                    return dict(held=True)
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
                    return dict(held=True)
                return give(who, bool(sure or friend), answer)

            if material and material != 'none' and 'coat' not in (meta.get('locked') or []):
                # A refused coat with recovered vacuum and beam returns ok=False.
                # Exceptions mean recovery is unconfirmed. The outer handler closes this practice session.
                row['coat'] = dict(coat='unknown', requested=material)
                row['coat'] = prep.coat(session, material)
                row['coat']['requested'] = material
            col = dict(ok=False)
            if task in column.TASKS:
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
                    shown = streaks.Clean(session) if task in column.TASKS and who != 'grain' else session      # grain.py tells dashes itself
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
            if session is not None and not row['correct']:       # a solved run is closed by the server
                try:
                    if session.id in {q.id for q in c.sessions()}:
                        session.give_up()
                except Exception as e:
                    print(f'  could not end the run ({type(e).__name__}: {e}); it closes by itself')
            row['beam'] = list(getattr(session, 'repairs', []))
            (out / 'result.json').write_text(json.dumps(row, indent=1, default=str))
            if row['reason'] != 'stopped by the person':
                with open(OUT / 'results.jsonl', 'a') as g:
                    g.write(json.dumps(row, default=str) + '\n')
        c.log = None
        word = {True: 'CORRECT', False: 'WRONG', None: 'NO ANSWER'}[row['correct']]
        print(f"  {word}  {row['reason']}  agent {row['solver']}  {row['seconds']} s  {row['actions']} actions")
        for e in row['errors']:
            print('  error:', e[:300])
    return row


def good(r):
    return bool(r['correct'] and r['sure'] and r['seconds'] <= MOST_S and r['actions'] <= MOST_ACTIONS and not r['alarm'])


def same_prep(a, b):
    def key(row):
        c = row.get('coat') or {}
        return (c.get('requested', 'none'), c.get('coat', 'none'))
    return key(a) == key(b)


def report(rows, ver):
    """One line per task and agent, this version only. READY: the last two runs were both good."""
    old = len([r for r in rows if r['version'] != ver])
    rows = [r for r in rows if r['version'] == ver]
    lines = [f'\nVersion {ver}' + (f'   ({old} runs of older versions not counted)' if old else ''),
             f"{'task':16s}{'setting':9s}{'right':>7s}{'time s':>8s}{'actions':>9s}{'points*':>9s}  status"]
    for t in solvers.TASKS:
        for ch in ('auto', 'nj', 'jie', 'strict', 'grain', 'spot'):
            q = [r for r in rows if r['task'] == t and r['choice'] == ch]
            if not q:
                if ch == 'auto' and not any(r['task'] == t for r in rows):
                    lines.append(f'{t:16s}{"-":9s}{"-":>7s}{"":26s}  not tried')
                continue
            ok = [r for r in q if r['correct']]
            sec = sum(r['seconds'] for r in ok) / len(ok) if ok else None
            act = max(r['actions'] for r in ok) if ok else None
            state = 'READY' if len(q) >= 2 and same_prep(q[-2], q[-1]) and good(q[-1]) and good(q[-2]) else 'one more good run' if good(q[-1]) else 'not yet: ' + (
                q[-1]['reason'] if not q[-1]['correct'] else 'right, but only a guess' if not q[-1]['sure'] else 'too slow, too many actions or touch alarm')
            lines.append(f"{t:16s}{ch:9s}{f'{len(ok)}/{len(q)}':>7s}" + (f'{sec:8.0f}{act:9d}{1000 * math.exp(-sec / 900):9.0f}' if ok else ' ' * 26) + f'  {state}')
    lines.append('* most points a scored run could give at this speed with an exact answer')
    return '\n'.join(lines)


def load():
    f = OUT / 'results.jsonl'
    return [json.loads(q) for q in f.read_text().splitlines() if q.strip()] if f.exists() else []


def main(argv=None, client=None, ask=input):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tasks', nargs='*', help='default: all nine')
    ap.add_argument('--solver', choices=('auto', 'nj', 'jie', 'strict', 'grain', 'spot', 'each'), default='auto')
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--report', action='store_true')
    ap.add_argument('--learn-size', action='store_true', help='after a wrong particle size, two more practice answers to learn the direction; not counted')
    ap.add_argument('--coat', choices=('none', 'c', 'au', 'pt'), help='coat the sample at the start; default: c for the track and particle tasks, none for the others')
    a = ap.parse_args(argv)
    ver = version()
    if a.report:
        print(report(load(), ver))
        return 0
    for t in a.tasks:
        if t not in solvers.TASKS:
            ap.error(f"unknown task {t}. Practice tasks: {', '.join(solvers.TASKS)}")
    OUT.mkdir(parents=True, exist_ok=True)
    if client is None:
        key = (os.environ.get('SEMTWIN_KEY') or getpass.getpass('Paste your virtual SEM key (nothing will show), then Enter: ')).strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]{20,128}', key):
            print('That is not a complete key (20 to 128 letters, digits, - or _). Copy it again. Nothing was sent.')
            return 1
    c = client or PracticeClient(URL, key)
    awake = None
    if sys.platform == 'darwin':                                 # or the Mac goes to sleep in the middle
        awake = subprocess.Popen(['caffeinate', '-i', '-w', str(os.getpid())])
    try:
        import practice_task
        me = c.me()
        print(f"Operator {me.get('operator')} of team {me.get('team')} ({me.get('kind')}). Practice only: zero points, answers are sent automatically.")
        if me.get('kind') != 'agent':
            print(f"  note: this key is registered as {me.get('kind')}, so the leaderboard will not show these runs as an agent's")
        practice_task.check_free(c, ask)
        most = int((c.request('GET', '/v1/info').json().get('limits') or {}).get('sessions_per_operator', 1))
        if len(c.sessions()) >= most:
            print(f'{most} sessions are open with this key, which is the limit. Close one of them first. Nothing was started.')
            return 1
        for _ in range(a.rounds):
            for t in a.tasks or solvers.TASKS:
                for ch in solvers.order(t) if a.solver == 'each' else (a.solver,):
                    if solvers.order(t, ch):
                        play(c, t, ch, ver, a.learn_size, a.coat)
                    else:
                        print(f'\n{t}: agent {ch} has no procedure for it')
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        c.close()
        if awake:
            awake.terminate()
    print(report(load(), ver))
    print('Saved in', OUT)
    return 0


if __name__ == '__main__':
    sys.exit(main())
