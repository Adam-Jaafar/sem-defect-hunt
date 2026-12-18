"""The last step of a place task: bring the target itself into focus, then answer.

On 17 December (track-short) the bridge was found and centred, with a signal of 47, but the focus came from a spot 273 um away and was about
22 um off: "target not sharp". So the focus is measured on the target, in the picture that the server judges."""
import cv2
import numpy as np

MAG, HALF = 6000., 1.3e-6                                        # patch around the target: +-1.3 um, about +-63 pixels
WIDE, FINE = (-30., -15., 0., 15., 30.), (0., -7., 7.)           # [um]


def sharpness(img, ro, x, y, half=HALF):
    """Steep edges around the place (x, y) [m]. None when it is not in the picture. Single-row detector dashes are taken out first."""
    t = ro.get('gunTransmission')
    if t is not None and (not np.isfinite(float(t)) or float(t) < .9):
        return None
    p = ro['pixel']
    u, v = img.shape[1] / 2 + (ro['stage']['x'] - x) / p, img.shape[0] / 2 + (ro['stage']['y'] - y) / p
    n = int(half / p)
    u, v = int(round(u)), int(round(v))
    if not (n <= u <= img.shape[1] - n and n <= v <= img.shape[0] - n):
        return None
    q = cv2.medianBlur(img[v - n:v + n, u - n:u + n].astype('f'), 5)
    q = cv2.GaussianBlur(q, (0, 0), 1.2)
    gx, gy = np.gradient(q)
    return float(np.percentile(np.hypot(gx, gy), 97) / max(float(q.mean()), .02 * np.iinfo(img.dtype).max))       # relative: charging changes the brightness (not to a black floor)


def top(o, e):
    """Highest point of a curve: a parabola through the best three. Second value: is it a real peak inside the range?"""
    o, e = np.asarray(o, float), np.asarray(e, float)
    u = np.unique(o.round(2))                                    # the same focus twice counts once
    o, e = u, np.array([e[abs(o - q) < .02].mean() for q in u])
    i = int(np.argmax(e))
    if i in (0, len(e) - 1):
        return float(o[i]), False
    a, b, _ = np.polyfit(o[i - 1:i + 2] - o[i], e[i - 1:i + 2], 2)
    at = o[i] + (float(np.clip(-b / (2 * a), o[i - 1] - o[i], o[i + 1] - o[i])) if a < 0 else 0.)
    return float(at), bool(e[i] > 1.15 * np.sort(e)[1])            # the second lowest: one lost picture is no valley


def polish(session, x, y, focus=None, note=print):
    """`session` shows true places (column.Undrift). Leaves the target centred and in focus. About 10 settings, 17 s."""
    now = session.get()
    start = dict(focus=float(now['focus']), mag=float(now['mag']))
    f0 = start['focus'] if focus is None else float(focus)
    o, e = [], []

    def look(d):
        session.set(stageX=float(x), stageY=float(y), mag=MAG, focus=f0 + d * 1e-6, dwell=1e-6, res='1024x768', reduced=False)
        s = sharpness(*session.acquire(), x, y)
        if s is not None and np.isfinite(s) and s > 0:
            o.append(float(d)), e.append(s)

    for d in WIDE:
        look(d)
    if len(e) < 3:
        session.set(**start)
        return dict(ok=False, why='the target was not in the pictures')
    best, peak = top(o, e)
    if not peak and abs(best) == WIDE[-1]:                       # the best picture is the last one: go on in that direction
        for k in (1.5, 2.):
            look(best * k)
        best, peak = top(o, e)
    if peak:
        n = len(o)
        for d in FINE:
            look(best + d)
        if len(o) == n + len(FINE):                              # two almost equal offsets spoil the fit: the new samples replace the old ones near them
            keep = [j for j in range(n) if min(abs(o[j] - v) for v in o[n:]) >= 3.5] + list(range(n, len(o)))
            best, peak = top([o[j] for j in keep], [e[j] for j in keep])
        else:
            peak = False
    good, why = peak, None if peak else 'no peak of sharpness'   # no peak: the focus of the column (or of the agent) is the better guess
    best = best if good else (start['focus'] - f0) * 1e6 if focus is None else 0.
    for _ in range(2):                                           # the picture that the server judges must itself be sharp
        session.set(stageX=float(x), stageY=float(y), mag=MAG, focus=f0 + best * 1e-6, dwell=1e-6)
        s = sharpness(*session.acquire(), x, y)
        if not good or (s is not None and s >= .7 * max(e)):
            break
    else:
        good, why = False, 'the last picture is missing or less sharp than the scan'
    note(f'  focus on the target itself: {best:+.1f} um, {"peak" if good else "NOT VERIFIED"}, sharpness '
         + ' '.join(f'{a:+.0f}:{b:.3f}' for a, b in sorted(zip(o, e))) + f', last {s if s is None else round(s, 3)}')
    return dict(ok=bool(good), why=why, offset_um=round(best, 1), was_um=round((start['focus'] - f0) * 1e6, 1), offsets=o, sharpness=[round(q, 4) for q in e], last=s)
