"""The three complete agents, behind one call:  solver(session, task, meta, out, used, send)

  nj    the rehearsed policies in lab/ (one per task), with the electron-gun guard. See INTEGRATION.md for local adaptations.
  jie   the practice agent in practice_task.py and agent/ (6 tasks).
  grain gap-particle only: grain.py, its own detector and search.
  strict the strict solver in strict/, an unchanged copy: it answers after two matching looks or stays silent.

`send(sure=..., **answer)` is called at most once. `sure=False`: nothing was certain. `seen=False`: not even a weak sign in a picture,
only a fixed value or place; such an answer is never sent. A solver may end without calling it. `used` = (actions, seconds) already spent in this run.
All play with the limits of the scored tasks, 600 s and 150 actions, although practice allows more.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE / 'src')) if p not in sys.path]
SECONDS, ACTIONS = 600., 150


class Direct:
    """What lab.live.safe_client.Sandbox needs from its client; waiting and repeating is done in scored_guard."""

    def call(self, op, fn, **kw):
        return fn()


def aligned(out):
    """What column.py measured in this run, or None."""
    f = out / 'column.json'
    q = json.loads(f.read_text()) if f.exists() else {}
    return q if q.get('ok') else None


def found(task, log, least, value):
    """Did the policy find something, or is its answer only a last guess? Read from the notes it keeps."""
    if task in ('track-crack', 'track-short', 'pad-crack', 'gap-particle', 'patch-etched'):
        if any(q.get('seen_again') for q in log):                   # the target was there again in a zoomed picture
            return True
        # A single look is not enough: on gap-particle one of 11.7 was nothing (17 December). Only the large patch is different: there a
        # look of 18.9 was right although charging had moved the zoomed pictures by 12 um.
        return task == 'patch-etched' and any(max(q.get('snr') or [0.]) >= 12 for q in log if q.get('method') == 'reffree')
    if task == 'cone-angle':
        return not any(q.get('answer') == 'prior' or q.get('wide_estimate') or q.get('network') == 'disagreement' for q in log)
    if task == 'patch-unetched':
        return abs(value - 22.8e-6) > 1e-12
    return any(q.get('ok') or q.get('answer_here') for q in log)                  # particles: one view passed all its checks


def seen(task, log, value):
    """Is there at least a picture behind an uncertain answer? A fixed place, size or angle does not count."""
    if task in ('track-crack', 'track-short', 'pad-crack', 'gap-particle', 'patch-etched'):
        return any(v > 6.5 for q in log if q.get('method') == 'reffree' for v in q.get('snr') or [])        # defect-free frames give 5 to 6
    if task.startswith('particle'):
        return any('final_mag' in q for q in log) and not any(q.get('fallback') == 'd_expect' for q in log)
    if task == 'cone-angle':
        # The mean may fall below 10 degrees even when the raw formula was above 10.
        return bool(value is not None and 0 < value < np.pi / 2
                    and not any(q.get('answer') == 'prior' for q in log))
    return found(task, log, 0., value)


def repeated_size(first, white, first_mag, r):
    """Agreement only counts on clean edges measured at different scales."""
    import size
    b = r.get('bse', {})
    return bool(r.get('ok') and first > 0 and first_mag > 0 and r.get('mag', 0) > 0
                and abs(r['mag'] / first_mag - 1) >= .05 and white < size.LIMIT
                and b.get('clipped', 1) < size.LIMIT and b.get('edge_rays', 0) > .85
                and b.get('edge_spread', 1) < .03 and abs(r['value'] / first - 1) <= .015)


def measure_again(session, out, first):
    """(value, sure, usable). When the second measurement does not work, the first value stays, usable only if its rim was not white."""
    import cv2
    import size

    at, ro = session.get(), session.readouts()
    white = size.clipped(size.grey(session.image()), .5 * first / ro['pixel'])
    r = size.measure(session, float(at['stageX']), float(at['stageY']), float(first), aligned(out))
    r['first_mag'] = at.get('mag', 0)
    r['repeated'] = repeated_size(first, white, r['first_mag'], r)
    r['sure'] = r['repeated']
    for k, a in r.pop('pictures'):
        cv2.imwrite(str(out / f'size_{k}.png'), (a * 65535).astype(np.uint16))
    (out / 'size.json').write_text(json.dumps(dict(first=first, first_clipped=white, **r), indent=1, default=float))
    print('  diameter [um]: first %.2f (rim white in %.0f %% of directions),' % (first * 1e6, 100 * white),
          f"again {r['bse']['value'] * 1e6:.2f} ({'good' if r['ok'] else 'not good'})")
    return (r['value'], bool(r['sure']), True) if r['ok'] else (first, False, white < size.LIMIT)


def nj(session, task, meta, out, used, send):
    from lab.gun_guard import GunGuard
    from lab.live.live_session import LiveLabSession
    from lab.live.safe_client import Sandbox
    from lab.policies import get_policy
    from lab.session import RunOver
    from lab.tasks import TaskInfo

    if session.challenge['id'] not in ('hunt-' + task, 'try-hunt-' + task):
        raise RuntimeError('this is the session of another hunt')

    class Box(Sandbox):
        """The sandbox client reads the picture itself, past streaks.Clean. The file it saves stays as the server sent it."""
        def acquire(self, *a, **k):
            img, png, reply = super().acquire(*a, **k)
            return getattr(session, 'cleaned', lambda q: q)(img), png, reply

    class Live(LiveLabSession):
        def submit(self, x=None, y=None, value=None):
            self._require_open()
            answer = {k: float(v) for k, v in (('x', x), ('y', y), ('value', value)) if v is not None}
            self.submission = dict(answer=answer, t=round(self.t, 2), actions=self.actions + 1)
            self._note('submit', **answer)
            self.status = 'submitted'
            if task == 'particle-size':
                if not seen(task, getattr(self, 'policy_log', []), value):          # 7.50 um from the settings, no particle was measured (17 December, 10:02)
                    self.submission['response'] = send(sure=False, seen=False, value=value)
                    raise RunOver('submitted')
                if any(q.get('fallback') == 'elsewhere' for q in getattr(self, 'policy_log', [])):
                    self.submission['response'] = send(sure=False, seen=True, value=value)
                    raise RunOver('submitted')
                value, sure, usable = measure_again(session, out, value)
                self.submission['response'] = send(sure=sure, seen=usable, value=value)
                raise RunOver('submitted')
            sure = found(task, getattr(self, 'policy_log', []), float(params.get('golden_min_snr', 8.)), value)
            self.submission['response'] = send(sure=sure, seen=seen(task, getattr(self, 'policy_log', []), value), **answer)
            raise RunOver('submitted')

    info = TaskInfo(id=f'hunt-{task}', title=meta['title'], brief=meta['brief'], specimen=meta['specimen'], answer=meta['answer'],
                    tolerance=float(meta['answer_format']['tolerance']), time_budget_s=SECONDS, action_budget=ACTIONS, attempts=1,
                    base=1000., t_ref=900., alarm_penalty=50., attempt_penalty=100., locked=tuple(meta['locked']),
                    start=dict(meta['start']['controls']))
    live = json.loads((HERE / 'lab/data/live_params.json').read_text())[info.id]
    params = dict(live['params'])
    import practice_assets
    practice_assets.configure(task, params)
    if params.get('comb_overview_mag'):                          # at 250x one of the two combs was cut off (17 December) and never searched
        params['comb_overview_mag'] = 200.
    if task == 'particle-size':                                  # as in nj/integration-v1 2c2ca15: right 4 of 5 on the server
        params.update(measure_detector='bse', final_px=60.)
    col = aligned(out)
    if col:                                                      # both stigmators and the focus are known: only a fine focus scan is left
        params.update(stig_points=0, focus_offset_um=col['f0'] - 88., fine_focus_step_um=15.)
    s = Live(Box(Direct(), session), info, out / 'nj', allow_scored=True)
    s.actions, s._t0_wall = used[0], time.time() - used[1]
    guard = GunGuard(s)
    try:
        get_policy(live['policy'])(guard, info, np.random.default_rng(0), params)
    except RunOver as e:
        print(f'  nj ended: {e.status}')
    finally:
        s.save()
        (out / 'nj' / 'gun.json').write_text(json.dumps(guard.gun_log, indent=1))
        if guard.gun_log:
            print('  gun:', ', '.join(f"{g['T0']:.3f} -> {g['T']:.3f}" for g in guard.gun_log))


def jie(session, task, meta, out, used, send):
    import practice_task

    folder = out / 'jie'
    folder.mkdir(parents=True, exist_ok=True)
    p = practice_task.Player(session, task, folder, dict(time=SECONDS, actions=ACTIONS))
    p.column = aligned(out)
    f, sure = None, False
    try:
        f, sure = p.play()
        if f is not None:
            send(**{k: float(v) for k, v in p.answer(f).items()}, sure=bool(sure))
    finally:
        (folder / 'trace.json').write_text(json.dumps(p.trace, indent=1, default=float))


def strict(session, task, meta, out, used, send):
    """The strict one: it answers only after two matching looks, and stays silent otherwise."""
    if str(HERE / 'strict') not in sys.path:
        sys.path.append(str(HERE / 'strict'))
    from strict import Agent, Stop

    folder = out / 'strict'
    folder.mkdir(parents=True, exist_ok=True)
    a = Agent(session, task, folder, locked=meta['locked'], seconds=SECONDS, writes=ACTIONS)
    try:
        answer = a.solve()
        if task == 'cone-angle' and not np.deg2rad(4.) <= answer.get('value', np.nan) <= np.deg2rad(10.):
            print('  strict stays silent: angle outside the configured range')
            return
        send(sure=True, **answer)
    except Stop as e:
        print(f'  strict stays silent: {e}')
    finally:
        (folder / 'trace.json').write_text(json.dumps(a.trace, indent=1, default=float))


def spot(session, task, meta, out, used, send):
    """The loose particle: strict's survey with a check made for balls (spot.py)."""
    import spot as p

    folder = out / 'spot'
    folder.mkdir(parents=True, exist_ok=True)
    a = p.Spot(session, task, folder, locked=meta['locked'], seconds=SECONDS, writes=ACTIONS)
    try:
        q = a.solve()
        if task == 'particle-find':
            send(sure=q['sure'], x=q['x'], y=q['y'])
        else:
            value, sure, usable = measure_again(session, out, q['d'])
            send(sure=sure, seen=usable, value=value)
    except p.strict.Stop as e:
        print(f'  spot stays silent: {e}')
    finally:
        (folder / 'trace.json').write_text(json.dumps(a.trace, indent=1, default=float))


def grain(session, task, meta, out, used, send):
    import grain as g

    folder = out / 'grain'
    folder.mkdir(parents=True, exist_ok=True)
    g.solve(session, folder, send)


def _info(task, meta):
    from lab.tasks import TaskInfo
    return TaskInfo(id=f'hunt-{task}', title=meta['title'], brief=meta['brief'], specimen=meta['specimen'], answer=meta['answer'],
                    tolerance=float(meta['answer_format']['tolerance']), time_budget_s=SECONDS, action_budget=ACTIONS, attempts=1,
                    base=1000., t_ref=900., alarm_penalty=50., attempt_penalty=100., locked=tuple(meta['locked']),
                    start=dict(meta['start']['controls']))


def yj(session, task, meta, out, used, send):
    """Yilong's final pipeline (nj/integration-v1 0323177, lab/), exactly as in the scored runs of 17 December: his preludes from live_params
    "flags" (coat, Jie's column), then his policy. Only the door to the server and the sending of the answer are ours."""
    from types import SimpleNamespace
    from lab.gun_guard import GunGuard
    from lab.live.live_session import LiveLabSession
    from lab.live.practice_run import FLAG_KEYS, play, resolve_flags
    from lab.live.safe_client import Sandbox
    from lab.session import RunOver

    if session.challenge['id'] not in ('hunt-' + task, 'try-hunt-' + task):
        raise RuntimeError('this is the session of another hunt')

    class Live(LiveLabSession):
        def submit(self, x=None, y=None, value=None):
            self._require_open()
            answer = {k: float(v) for k, v in (('x', x), ('y', y), ('value', value)) if v is not None}
            self.submission = dict(answer=answer, t=round(self.t, 2), actions=self.actions + 1)
            self._note('submit', **answer)
            self.status = 'submitted'
            self.submission['response'] = send(sure=True, **answer)
            raise RunOver('submitted')

    info = _info(task, meta)
    live = json.loads((HERE / 'lab/data/live_params.json').read_text())[info.id]
    params = dict(live['params'])
    if params.get('specimen_masks'):                             # his MEMS s7 masks: the same reference, kept in shared/ here
        params['specimen_masks'] = {'mems': 'shared/mems_s7_reference::hunt_{det}_m300'}
    if params.get('angle_net'):
        params['angle_net'] = 'lab/data/angle_net_C.onnx'
    import practice_assets
    practice_assets.configure(task, params)
    flags = resolve_flags(live, SimpleNamespace(**{k: None for k in FLAG_KEYS}))
    s = Live(Sandbox(Direct(), session), info, out / 'nj', allow_scored=True)
    s.actions, s._t0_wall = used[0], time.time() - used[1]
    guard = GunGuard(s)
    try:
        play(flags, info, live.get('policy', 'nj_fsm'), params, s, guard, session, out / 'nj')
    except RunOver as e:
        print(f'  yj ended: {e.status}')
    finally:
        s.save()


SOLVERS = dict(nj=nj, jie=jie, strict=strict, grain=grain, spot=spot, yj=yj)
YJ = ('particle-find', 'particle-size', 'track-crack', 'track-short', 'cone-angle')
# Who plays, in this order, until one is sure. Easiest tasks first. Results on the real server decide:
#   15 December  jie right on patch-etched, patch-unetched, pad-crack
#   17 December  patch-etched: nj right with 8 actions after jie and strict were not sure. pad-crack: jie right, with 100 actions for focusing
#   17 December  track-crack: nj found the break (picture blurred by astigmatism, see column.py). track-short: jie found the bridge, nj saw nothing
#   17 December  particles: strict silent in 7 of 7 runs with the particle in view in 6; nj missed it in 4. See spot.py
ORDER = {'patch-etched': ('nj', 'jie', 'strict'), 'patch-unetched': ('jie', 'strict', 'nj'), 'pad-crack': ('jie', 'strict', 'nj'),
         'particle-find': ('yj',), 'particle-size': ('yj',),
         'track-crack': ('yj',), 'track-short': ('yj',), 'gap-particle': ('grain', 'nj', 'strict', 'jie'),
         'cone-angle': ('yj',)}
FIRST = {t: q[0] for t, q in ORDER.items()}                      # read by other programs
TASKS = tuple(ORDER)


def order(task, choice='auto'):
    return list(ORDER[task]) if choice == 'auto' else [choice] if choice in ORDER[task] else []


def same(a, b, meta):
    """Two answers that agree within half the tolerance of the task."""
    tol = .5 * float(meta['answer_format']['tolerance'])
    if 'value' in a:
        return abs(a['value'] - b['value']) < tol * abs(b['value'])
    return np.hypot(a['x'] - b['x'], a['y'] - b['y']) < tol
