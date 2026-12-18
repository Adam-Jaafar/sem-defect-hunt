# Copied unchanged from Jie Fan, branch jie-hackathon3-practice-agent 088844a, jie_practice_agent/column.py (only the imports of
# his top-level modules are made relative). Used by lab/policies/jie_gap.py for gap-particle.
"""Align the column once, before any agent plays: electron gun, aperture, stigmator centre, focus, then both stigmators.

Aperture and stigmator centre follow the organisers' examples/05_align_column.py: the panel shows how far the picture swings when the focus
or a stigmator moves, and five readings give the aligned point. Without it the picture is sharp but in the wrong place: on 17 December the
picture moved 8 nm per um of focus, and a break and a grain that were centred and sharp were "not at the target" (0.6 and 0.45 um).

The practice (and scored) starts have a hidden astigmatism. On 17 December, track-crack, horizontal wires were sharpest at 9.212 mm and
vertical ones near 9.346 mm, so no focus made the break sharp and the server answered "target not sharp".

The method and the fields are those of lab/col_align.py (two focal series, level and turned by 45 degrees; 14 frames, 15 writes):
    centre(x edges) - centre(y edges) = +238 um * stigX error,   centre(d1) - centre(d2) = -240 um * stigY error.
New here: a wider range (the real run needed about 0.56, the original stops at 0.55), and a session wrapper, so that the agents that always
write stigX = stigY = 0 keep the correction without any change in their files.
"""
import math
import re

import cv2
import numpy as np
from scipy.optimize import least_squares, nnls

from lab.col_align import BEAM, FIELD, _wrap, cross, find_specimen
from lab.gun_guard import GunGuard
from lab.recog.drift import parse_drift
from .streaks import clean

# Where the target is small compared with the blur. The large targets were accepted without it.
TASKS = {'track-crack': 'asic', 'track-short': 'asic', 'gap-particle': 'soimems', 'particle-size': 'varies'}
OFFS = np.array((0, -90, 90, -60, 60, -30, 30), float)
MORE = np.array((-130, 130, -170, 170), float)                   # when the sharpness is still rising at both ends (track-short needed 0.9)
MOST = 1.3
NARROW_OFFS = np.array((0, -60, 60, -30, 30), float)            # speed variant (narrow=True): no +-90
NARROW_MORE = np.array((-90, 90), float)
SPAN_OFFS = np.array((0, -90, 90, -45, 45), float)               # speed variant (wide='span'): the full +-90 span, 5 points
NARROW_FINE = np.array((0, 1.5, -1.5, 0), float)                 # speed variant: 4 pictures per fine scan, not 6


class Plain:
    """What GunGuard and the series need, directly on the session of the client."""

    def __init__(self, session, actions):
        self.s, self.actions, self.phase, self.t = session, actions, '', 0.
        self.task = type('T', (), dict(action_budget=150))

    def set(self, **v):
        self.actions += 1
        return self.s.set(**v)

    def get(self):
        return self.s.get()

    def readouts(self):
        return self.s.wait(.1)['readouts'] if self.phase in ('gun', 'meters') else self.s.readouts()

    def acquire(self):
        return self.s.acquire()


# asic: the top end of M2 and M3 in the stepped window, with the dark strip between them: strong edges in x and y on every chip. The gold pad of
# lab/col_align.py was not there on the chip of 17 December, 04:39, and seven empty pictures were measured.
# smooth: for the drift, strong enough to hide the wires, or the picture is matched one wire off.
# close: the fine series needs 5000x, with the strip between M2 and M3 in the middle. At 2000x the live pictures (05:18) did not change within
# 24 um of focus: the correction was good, and it was thrown away because no peak was seen.
# hi: smoothing [px] of the first, wide series: the fine wires blur away within 20 um of focus, the edges of the strips do not.
# other chips: chosen from the overview (pick), because lens, squares and marks are not at fixed places either.
PRINT = 1.3                                                      # 1.7 and 1.6 on the bare chip (17 December, 06:20), 1.0 in focus without charge
ANY = dict(hi=3., lo=None, skip=0, fine=1.5, step=15.)
PLACE = dict(soimems=FIELD['soimems'], asic=dict(xy=(-398., 230.), hi=4., lo=None, skip=0, fine=2., step=12., smooth=7.,
             close=dict(mag=5000., xy=(-395.4, 230.))))



def pick(img, px, mag=2000.):
    """None when nothing has edges in both directions. Otherwise the offset [m] from the middle of an overview to the place with the most edges in both x and y, for a later field at `mag` (after
    pick_target of the organisers' examples/05_align_column.py). The weaker of the two directions counts."""
    a = cv2.medianBlur(img, 3).astype('f') / np.iinfo(img.dtype).max
    a = cv2.GaussianBlur(a, (0, 0), 1.)
    gx, gy = np.gradient(a)[::-1]
    w, h = (int(round(.127 / mag * q / px)) | 1 for q in (.8, .6))
    few = lambda g: cv2.blur(np.minimum(g ** 2, np.percentile(g ** 2, 99.7)), (w, h))
    score = np.minimum(few(gx), few(gy))
    score[:h] = score[-h:] = 0
    score[:, :w] = score[:, -w:] = 0
    v, u = np.unravel_index(np.argmax(score), score.shape)
    inner = score[h:-h, w:-w]
    if not np.isfinite(score).all() or score[v, u] <= 2 * np.median(inner) or score[v, u] <= 0:
        return None
    return -(u - img.shape[1] / 2) * px, -(v - img.shape[0] / 2) * px


METERS = dict(apMeta=('apX', 'apY'), scMeta=('scX', 'scY'))


def read(s):
    """The two meters of the panel [px]: swing with focus, shift with the stigmators."""
    panel = s.readouts().get('panel') or {}
    q = [re.search(r'≈\s*([\d.]+)\s*px', str(panel.get(k, ''))) for k in METERS]
    return np.array([float(m[1]) if m else np.nan for m in q])


def centre(s):
    """Aperture and stigmator centre together. Each meter is c * |p - a|, so its square is a paraboloid: five readings give c and a.
    Whatever happens, the best settings that were read back are set at the end. ok: both meters are below 1 px with them."""
    names = [k for q in METERS.values() for k in q]
    c = s.get()
    at = np.array([float(c.get(k, 0.)) for k in names]).reshape(2, 2)
    put = lambda p: s.set(**{k: float(v) for k, v in zip(names, np.ravel(p))})
    log, why, now, clean_end = [], None, np.full(2, np.nan), True
    try:
        now = read(s)
        log.append(now.tolist())
        for h in (.3, .1):
            if not np.isfinite(now).all() or now.max() < .6:
                break
            P, M = [], []
            for d in ((0, 0), (h, 0), (-h, 0), (0, h), (0, -h)):
                clean_end = False
                put(np.clip(at + d, -1, 1))
                P.append(np.clip(at + d, -1, 1))
                M.append(read(s))
            P, M = np.array(P), np.array(M)
            new = at.copy()
            for j in (0, 1):
                if np.isfinite(M[:, j]).all() and np.ptp(M[:, j]) > .3:
                    x = np.linalg.lstsq(np.c_[(P[:, j] ** 2).sum(1), P[:, j], np.ones(len(P))], M[:, j] ** 2, rcond=None)[0]
                    if np.isfinite(x).all() and x[0] > 0:
                        new[j] = np.clip(-x[1:3] / (2 * x[0]), -1, 1)
            put(new)
            then = read(s)
            log.append(then.tolist())
            if not np.isfinite(then).all() or np.any(then > now + .3):
                why = 'no better than before'
                break
            at, now, clean_end = new, then, True
    except Exception as e:                                       # a lost connection in the middle of a probe
        why = f'{type(e).__name__}: {e}'
    if not clean_end:
        put(at)                                                  # an error here ends the column step: nothing can be trusted then
        now = read(s)
        log.append(now.tolist())
    got = s.get()
    held = all(abs(float(got.get(k, 0.)) - v) < 1e-3 for k, v in zip(names, np.ravel(at)))
    if not held:
        raise RuntimeError(f'aperture or stigmator centre could not be set: {got}')
    return dict(px=log, ok=bool(np.isfinite(now).all() and now.max() < 1.), why=why, **{k: round(float(v), 4) for k, v in zip(names, np.ravel(at))})


def peaked(E, offs):
    """Every curve must really change with focus, and the pair must hold a peak: one maximum inside the range, or the two maxima at opposite
    ends (strong astigmatism, the focus lies between them). Noise alone is negative (cut to zero) half of the time. A small residual alone also describes a flat line (found in review)."""
    E = np.asarray(E, float)
    if not np.isfinite(E).all() or np.any((E > 0).mean(0) < .75) or np.any(E.max(0) <= 1e-12) or np.any(np.ptp(E, 0) <= .08 * E.max(0)):
        return False
    q = E[np.argsort(offs)]
    i = q.argmax(0)
    return bool(np.any((i > 0) & (i < len(q) - 1)) or i[0] != i[1])


def part(d, y, c, w):
    """Distance between the curve y(d) and the best peak at c with the width w."""
    X = np.c_[1 / (1 + ((d - c) / w) ** 2), np.ones_like(d)]
    k, r = nnls(X, y)
    return X @ k - y


def fit(RA, RB, dA, dB):
    """Common focus f0, both stigmator errors and the depth w from edge energies: RA[:, (x, y)] level, RB[:, (d1, d2)] turned."""
    YA, YB = RA / RA.max(0), RB / RB.max(0)

    def rest(q):
        f0, ax, ay, w = q
        return np.concatenate([part(dA, YA[:, 0], f0 + 119 * ax, w), part(dA, YA[:, 1], f0 - 119 * ax, w),
                               part(dB, YB[:, 0], f0 - 120 * ay, w), part(dB, YB[:, 1], f0 + 120 * ay, w)])

    best = (np.inf, None)
    cs = np.arange(-MOST, MOST + .01, .05)
    for w in (12, 20, 35, 60, 90):
        for f0 in np.arange(-40, 41, 8.):
            a = [np.sum(part(dA, YA[:, 0], f0 + 119 * v, w) ** 2) + np.sum(part(dA, YA[:, 1], f0 - 119 * v, w) ** 2) for v in cs]
            b = [np.sum(part(dB, YB[:, 0], f0 - 120 * v, w) ** 2) + np.sum(part(dB, YB[:, 1], f0 + 120 * v, w) ** 2) for v in cs]
            e = min(a) + min(b)
            if e < best[0]:
                best = (e, (f0, cs[int(np.argmin(a))], cs[int(np.argmin(b))], w))
    r = least_squares(rest, best[1], bounds=([-60, -MOST - .1, -MOST - .1, 8], [60, MOST + .1, MOST + .1, 140]), x_scale=[10, .1, .1, 20], diff_step=1e-2)
    return (*map(float, r.x), float(np.sqrt(2 * r.cost / len(r.fun))))


def align(session, task, actions=0, out=None, fine_rounds=4, narrow=False, wide_mode=None, fine4=None):
    """One try at the known place of the chip. When that fails, a second one at the best place of an overview."""
    info = align_once(session, task, actions, out, fine_rounds=fine_rounds, narrow=narrow, wide_mode=wide_mode, fine4=fine4)
    if not info['ok'] and info['centre']['ok'] and 'place' not in info and info['actions'] < 45:
        again = align_once(session, task, actions + info['actions'], out, info, fine_rounds=fine_rounds, narrow=narrow, wide_mode=wide_mode, fine4=fine4)
        info = dict(again, actions=info['actions'] + again['actions'], gun=info['gun'], before={k: v for k, v in info.items() if k != 'gun'})
    return info


def align_once(session, task, actions=0, out=None, before=None, fine_rounds=4, narrow=False, wide_mode=None, fine4=None):
    wide_mode = wide_mode or ('narrow' if narrow else 'full')
    fine4 = bool(narrow) if fine4 is None else bool(fine4)
    """Returns dict(ok, stigX, stigY, f0, focus, rms, ...). The session is left level, at its start beam settings, with gun, aperture and
    stigmator centre aligned. When ok, the stigmators and the focus found are set; when not, or after an error, the start values are. `sure`: both stigmators
    also settled in the fine series."""
    s = Plain(session, actions)
    info = dict(ok=False, spec='varies' if before else TASKS[task])
    s.phase = 'gun'
    gun = GunGuard(s)
    s.set(tilt=0., srot=_wrap(-float(s.get().get('rot', 0.))), bsX=0., bsY=0., detector='bse', mag=6000.)
    if not before:
        gun.align_gun()
    info['gun'] = gun.gun_log
    s.phase = 'meters'
    info['centre'] = before['centre'] if before else centre(s)
    if not info['centre']['ok']:                                 # once more; a frozen panel may have moved on
        s.s.wait(1.)
        info['centre'] = centre(s)
    s.phase = 'column'
    c = s.get()
    back = {q: c[q] for q in ('hv', 'spot', 'contrast', 'brightness', 'detector', 'dwell', 'focus', 'stigX', 'stigY') if q in c}
    level = _wrap(-float(c.get('rot', 0.)))
    wd = float(s.readouts()['stage']['wd'])
    if info['spec'] == 'varies':
        info['spec'], info['conf'] = find_specimen(s)            # takes a level picture at 150x of the middle of the chip
        if before or info['spec'] not in PLACE:
            at = pick(s.s.image(), .127 / 150 / 1024)
            if at is None:
                s.set(**back, srot=level)
                info.update(place=None, why='no place with edges in both directions', actions=s.actions - actions)
                return info
            x, y = at
            F = dict(ANY, xy=(x * 1e6, y * 1e6))
            info['place'] = F['xy']
        else:
            F = PLACE[info['spec']]
    else:
        F = PLACE[info['spec']]
    sx, sy = float(c.get('stigX', 0.)), float(c.get('stigY', 0.))
    first = dict(BEAM, tilt=0., bsX=0., bsY=0., mag=2000., stageX=F['xy'][0] * 1e-6, stageY=F['xy'][1] * 1e-6, reduced=False, dwell=5e-7)       # short: 24 pictures of one place had moved it by 2.5 um
    short = lambda E: [[float(f'{v:.4g}') for v in r] for r in E]
    shots, still = [30 if before else 0], []
    why = None

    def series(offs, first, hi=F['hi']):
        E = []
        for o in offs:
            s.set(**first, focus=wd + (o - 88.) * 1e-6)
            first = {}
            a, ro = s.acquire()
            if abs(math.remainder(s.get()['srot'] - level, 2 * math.pi)) < .01:
                still.append((a, ro))
            if out is not None:
                shots[0] += 1
                cv2.imwrite(str(out / f'column_{shots[0]:02d}.jpg'), (a / (np.iinfo(a.dtype).max / 255)).astype(np.uint8))
            if info['spec'] == 'asic' and abs(math.remainder(s.get()['srot'] - level, 2 * math.pi)) < .01:
                info.setdefault('wires', []).append([float(o), round(ro['mag']), *wires(a, ro['pixel'] * 1e6)])
            e = cross(a, hi)
            E.append(np.clip(e / np.maximum(cross(a, F['lo']), 1e-12) if F['lo'] else e, 0, None))
        return np.array(E)

    def wide(first, two):
        """The series, and more focus values when one of a pair is sharpest at an end."""
        offs, more = {'narrow': (NARROW_OFFS, NARROW_MORE), 'span': (SPAN_OFFS, MORE)}.get(wide_mode, (OFFS, MORE))
        E, o = series(offs, first), offs
        i = o[E[:, two].argmax(0)]
        if abs(i).max() == abs(offs).max():
            E, o = np.r_[E, series(more, {})], np.r_[offs, more]
        return E, o

    try:
        k = F['skip']
        A, oA = wide(dict(first, srot=level), [0, 1])
        B, oB = wide(dict(srot=_wrap(level + math.pi / 4)), [2, 3])
        info['energies'] = short(A[:7]) + short(B[:7])
        info['energies_wide'] = short(A[7:]) + short(B[7:])
        if peaked(A[k:, :2], oA[k:]) and peaked(B[:, 2:], oB):
            f0, ax, ay, w, rms = fit(A[k:, :2], B[:, 2:], oA[k:], oB)
            info['first'] = [round(float(v), 3) for v in (f0, ax, ay, w, rms)]
            hold = lambda v, s0: float(np.clip(v, s0 - 1, s0 + 1))   # a stigmator goes from -1 to 1
            ax, ay = hold(ax, sx), hold(ay, sy)
            ok = bool(rms < .2 and abs(f0) < 59)
            if ok:                                               # once more, finer, with the correction applied
                info['second'] = []
                step = F.get('step', 25.)
                o = step * (NARROW_FINE if fine4 else np.array((0, 2, -2, 1, -1, 0), float))     # the middle first and last: charging changes the contrast meanwhile
                near = F.get('close')
                near = dict(mag=near['mag'], stageX=near['xy'][0] * 1e-6, stageY=near['xy'][1] * 1e-6) if near else {}
                rounds = ([[0, 1], [2, 3]] * 2)[:max(0, int(fine_rounds))]      # speed variant: fewer fine scans (default 4)
                info['fine_rounds'] = len(rounds)
                info['narrow'] = bool(narrow)
                info['wide_mode'], info['fine4'] = wide_mode, fine4
                f0_first = float(f0)
                done, last = set(), {}                           # the axes whose last change was small; the last change [um]
                for group in rounds:
                    if done >= set(group):
                        continue
                    if group == [0, 1] and 'energies_fine' in info and not info['second']:
                        info['stopped'] = 'the first fine scans showed no peak'      # 12 more pictures of the same place do not help
                        break
                    turn = math.pi / 4 if group == [2, 3] else 0.
                    last.pop(group[0], None)  # the new scan supersedes the earlier residual even if no peak is found
                    E = series(f0 + o, dict(srot=_wrap(level + turn), stigX=sx - ax, stigY=sy - ay, dwell=1e-6, **near), F.get('fine', F['hi']))
                    total = E.sum(1)
                    if not np.isfinite(E).all() or total.min() < .2 * np.median(total) or np.any(E[[0, -1]][:, group] <= 1e-12):      # a black or lost picture: this scan says nothing
                        info.setdefault('lost_scans', []).append(short(E))
                        continue
                    E = E / np.maximum(E[0] + (E[-1] - E[0]) * np.arange(len(o))[:, None] / (len(o) - 1), 1e-12)
                    info.setdefault('energies_fine', []).append(short(E))
                    mid = []
                    for two in ([0, 1], [2, 3]):
                        if two[0] not in group or not peaked(E[:, two], o) or np.any(E[:, two].max(0) < 1.08 * np.sort(E[:, two], 0)[1]):      # the last: one dark picture is no valley
                            continue
                        p = least_squares(lambda q: np.concatenate([part(o, E[:, j] / E[:, j].max(), q[j - two[0]], q[2]) for j in two]),
                                          (*(float(np.clip(o[E[:, j].argmax()], -1.5 * step, 1.5 * step)) for j in two), 1.2 * step), bounds=((-1.6 * step - 1, -1.6 * step - 1, .3 * step), (1.6 * step + 1, 1.6 * step + 1, 6 * step)), diff_step=1e-2, x_scale=(10, 10, 20)).x
                        if p[2] < .33 * step:                    # a single bright picture, not a curve of focus
                            continue
                        mid.append((p[0] + p[1]) / 2)
                        if two[0] == 0:
                            ax = hold(ax + (p[0] - p[1]) / 238, sx)
                        else:
                            ay = hold(ay - (p[0] - p[1]) / 240, sy)
                        last[two[0]] = abs(p[0] - p[1]) if max(abs(p[:2])) < 1.5 * step else 1e3       # at the limit of the fit: not measured
                        if abs(p[0] - p[1]) < 5 and max(abs(p[:2])) < 1.2 * step:
                            done |= set(two)
                        info['second'].append([round(float(v), 1) for v in p])
                        info.setdefault('second_axes', []).append('stigX' if two[0] == 0 else 'stigY')
                    f0 = f0 + (np.mean(mid) if mid else 0.)
                ok = bool(abs(f0) < 59)
                info['sure'] = bool(ok and len(last) == 2 and max(last.values()) < 12)     # both axes have settled in the fine series
                same = [q for q in info.get('wires', []) if q[0] == f0_first and q[1] > 3000][:6]
                if len(same) >= 2 and min(same[0][2:4]) > 0:     # first and last picture of the first level fine scan: same focus, more dose
                    info['print'] = [round(same[1][k] / same[0][k], 2) for k in (2, 3)]
                    if max(info['print']) > PRINT:               # the pattern grows with the dose: the sample charges, the focus was not measured
                        info['sure'] = False
                if not info['second'] and w < 8.5:               # fit of the wide series at its lower limit, and nothing confirmed it
                    ok, why = False, 'the wide fit is at its limit and no fine scan confirmed it'
                info['settled'] = sorted('stigX' if k == 0 else 'stigY' for k in done if k in (0, 2))
            info.update(ok=ok, ax=round(float(ax), 3), ay=round(float(ay), 3), f0=round(float(f0), 1), w=round(w, 1), rms=round(rms, 3),
                        stigX=sx - float(ax), stigY=sy - float(ay), focus=wd + (float(f0) - 88.) * 1e-6)
            n, rows = drift_direction(still, F.get('smooth', 2.5))
            info['drift'] = dict(direction=n, rows=[[*(round(v * 1e6, 3) for v in r[:3]), round(r[3], 2)] for r in rows])
            if ok:
                back.update(stigX=info['stigX'], stigY=info['stigY'], focus=info['focus'])
            else:
                info['why'] = why or 'the fit is poor or out of range'
        else:
            info['why'] = 'the sharpness does not peak with focus'
    finally:
        s.set(**back, srot=level)
    info['actions'] = s.actions - actions
    return info


def moved(a, b, most, smooth=2.5):
    """Shift of the content from picture a to picture b [px], at most `most`, and how clear it is. Small shifts only, so that a regular
    pattern cannot be matched one period off."""
    def prep(q):
        q = clean(q).astype('f')
        q = cv2.GaussianBlur(q, (0, 0), smooth)
        g = np.hypot(cv2.Sobel(q, cv2.CV_32F, 1, 0), cv2.Sobel(q, cv2.CV_32F, 0, 1))
        g -= cv2.GaussianBlur(g, (0, 0), 10 * smooth)
        g *= cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F)
        return np.fft.rfft2(g / (g.std() + 1e-9))
    A, B = prep(a), prep(b)
    h, w = a.shape
    k = np.fft.fftshift(np.fft.irfft2(np.conj(A) * B, s=a.shape)) / (h * w)
    n = int(np.ceil(most)) + 2
    k = k[h // 2 - n:h // 2 + n + 1, w // 2 - n:w // 2 + n + 1]
    v, u = np.unravel_index(np.argmax(k), k.shape)
    if not (0 < v < 2 * n and 0 < u < 2 * n):
        return None
    sub = lambda l, m, r: .5 * (l - r) / (l - 2 * m + r) if l - 2 * m + r < 0 else 0.
    return u - n + sub(k[v, u - 1], k[v, u], k[v, u + 1]), v - n + sub(k[v - 1, u], k[v, u], k[v + 1, u]), float(k[v, u])


def wires(img, px):
    """Contrast of the upright and of the level lines with .45 to 1.1 um period [share of the brightness], in a level picture; and the shares of
    black and of white pixels. px in um. The first two tell whether the pattern grows with the dose instead of following the focus."""
    a = np.asarray(img, np.float32) / np.iinfo(img.dtype).max
    dark, white = float((a < .002).mean()), float((a > .998).mean())
    low = cv2.GaussianBlur(a, (0, 0), .5 / px)
    b = (a - low) / (low + .02)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1])).astype(np.float32)
    F = abs(np.fft.rfft2(b * win)) * 2 / win.sum()
    out = []
    for q, n in ((F[:3].max(0), a.shape[1]), (F[:, :3].max(1)[:a.shape[0] // 2], a.shape[0])):
        f = np.arange(len(q)) / (n * px)
        out.append(float(q[(f > 1 / 1.1) & (f < 1 / .45)].max()))
    return [round(v, 4) for v in (*out, dark, white)]


def drift_direction(frames, smooth=2.5):
    """Charging moves the whole picture by a known amount (panel) in one fixed direction. The direction, from pictures of the same place at
    different amounts: apparent place = true place + amount * direction. None when it cannot be told."""
    frames = [(a, ro, parse_drift(ro)) for a, ro in frames]
    frames = [q for q in frames if q[2] is not None]
    if len(frames) < 4:
        return None, []
    frames.sort(key=lambda q: q[2])
    first, rows = {}, []                                         # pictures are compared at the same magnification only
    for q in frames:
        px = q[1]['pixel']
        ref = first.setdefault(round(px * 1e12), q)
        if q[2] - ref[2] < 5e-8:
            continue
        r = moved(ref[0], q[0], (1.6 * (q[2] - ref[2]) + 1e-7) / px, smooth)
        if r and r[2] > .05:
            rows.append((q[2] - ref[2], -r[0] * px, -r[1] * px, r[2]))      # a content that moves right is at a smaller stage X
    if len(rows) < 3:
        return None, rows
    R = np.array(rows)
    d, S, w = R[:, 0], R[:, 1:3], np.clip(R[:, 3], 0, .5)
    for _ in range(3):                                           # least squares through zero, outliers weigh less
        n = ((w * d)[:, None] * S).sum(0) / (w * d ** 2).sum()
        rest = np.hypot(*(S - d[:, None] * n).T)
        w = np.clip(R[:, 3], 0, .5) / (1 + (rest / 4e-8) ** 2)
    if not .6 < np.hypot(*n) < 1.5 or np.median(rest) > max(4e-8, .3 * d.max()):
        return None, rows
    return (n / np.hypot(*n)).tolist(), rows


class Corrected:
    """The same session, but stigX = stigY = 0 means the corrected column."""

    def __init__(self, session, sx, sy):
        self._s, self._d = session, dict(stigX=sx, stigY=sy)

    def __getattr__(self, name):
        return getattr(self._s, name)

    def _in(self, v):
        return {k: float(np.clip(q + self._d[k], -1, 1)) if k in self._d else q for k, q in v.items()}

    def _out(self, v):
        return {k: q - self._d[k] if k in self._d and isinstance(q, (int, float)) else q for k, q in v.items()}

    def set(self, **v):
        r = dict(self._s.set(**self._in(v)))
        if isinstance(r.get('applied'), dict):
            r['applied'] = self._out(r['applied'])
        return r

    def get(self):
        return self._out(self._s.get())

    def state(self):
        r = dict(self._s.state())
        if isinstance(r.get('controls'), dict):
            r['controls'] = self._out(r['controls'])
        return r

    def wait(self, *a, **k):
        r = dict(self._s.wait(*a, **k))
        if isinstance(r.get('controls'), dict):
            r['controls'] = self._out(r['controls'])
        return r


class Undrift:
    """The same session in true coordinates: what charging adds to a place (amount in the panel, direction from drift_direction) is taken off
    every read-out and put on every stage position, and the panel text is removed, so nobody corrects it a second time."""

    def __init__(self, session, way):
        self._s, self._n = session, dict(zip('xy', way))
        self._d = parse_drift(session.readouts()) or 0.
        self._o = {k: 0. for k in 'XY'}

    def __getattr__(self, name):
        return getattr(self._s, name)

    def _ro(self, ro):
        ro = dict(ro)
        d = parse_drift(ro)
        self._d = self._d if d is None else d                    # None: no text at all, which does not mean no drift
        if isinstance(ro.get('stage'), dict):
            ro['placed'] = {k: ro['stage'][k] - self._o[k.upper()] for k in 'xy'}      # did the stage arrive? (the charge may change meanwhile)
            ro['stage'] = {k: v - self._d * self._n[k] if k in self._n else v for k, v in ro['stage'].items()}
        if isinstance(ro.get('panel'), dict) and 'stageMeta' in ro['panel']:
            ro['panel'] = dict(ro['panel'], stageMeta=re.sub(r'\s*·?\s*charge drift[^·]*', '', str(ro['panel']['stageMeta'])))
        return ro

    def _controls(self, v):
        return {k: q - self._o[k[-1]] if k in ('stageX', 'stageY') else q for k, q in v.items()}

    def set(self, **v):
        for k in 'XY':
            if 'stage' + k in v:
                self._o[k] = self._d * self._n[k.lower()]
                v['stage' + k] = float(v['stage' + k] + self._o[k])
        r = dict(self._s.set(**v))
        if isinstance(r.get('applied'), dict):
            r['applied'] = self._controls(r['applied'])
        return r

    def get(self):
        return self._controls(self._s.get())

    def readouts(self):
        return self._ro(self._s.readouts())

    def _both(self, r):
        r = dict(r)
        if isinstance(r.get('controls'), dict):
            r['controls'] = self._controls(r['controls'])
        if isinstance(r.get('readouts'), dict):
            r['readouts'] = self._ro(r['readouts'])
        return r

    def state(self):
        return self._both(self._s.state())

    def wait(self, *a, **k):
        return self._both(self._s.wait(*a, **k))

    def acquire(self, *a, **k):
        q, ro = self._s.acquire(*a, **k)
        return q, self._ro(ro)
