"""Image quality, brightness/contrast, focus, astigmatism (the automatic procedures are locked)."""
import cv2
import numpy as np

from .regions import deflash

FULL = 65535.0


def centre_box(img, rsize):
    h, w = img.shape
    bw, bh = int(w * rsize / 100), int(h * rsize / 100)
    return img[(h - bh) // 2 + 4:(h + bh) // 2 - 4, (w - bw) // 2 + 4:(w + bw) // 2 - 4]


def sharpness(a):
    """Tenengrad after a light blur (the blur keeps pixel noise from looking like detail) and without noise flashes: one flash in a
    small focus frame counts more than all real edges, and then the sweep picks a random focus."""
    a = cv2.GaussianBlur(deflash(a).astype(np.float32) / FULL, (0, 0), 1.5)
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0), cv2.Sobel(a, cv2.CV_32F, 0, 1)
    return float((gx * gx + gy * gy).mean())


def vertex(xs, q):
    """Peak position from a parabola through the best sample and its neighbours."""
    i = int(np.argmax(q))
    if 0 < i < len(q) - 1:
        c = q[i - 1] - 2 * q[i] + q[i + 1]
        if c < 0:
            return float(xs[i] + 0.5 * (xs[1] - xs[0]) * (q[i - 1] - q[i + 1]) / c)
    return float(xs[i])


def small_frame(s, dt, rsize):
    s.wait(dt)
    return centre_box(s.image(), rsize)


def zigzag(n):
    """Order 0 2 4 ... 5 3 1. The picture changes slowly while one spot is scanned (charging). Scanned from end to end, that change
    looks like focus; a real sweep ended at its last value. In this order neighbours are taken at very different times."""
    return list(range(0, n, 2)) + list(range(n - 1 - n % 2, 0, -2))


def curve(s, key, xs, rsize, spots=None):
    """Sharpness for every value. With `spots` (stage positions that look alike) every value gets a fresh place."""
    dt = max(0.1, 1.2 * s.readouts()['frameTime'])
    small_frame(s, 2 * dt, rsize)                                # the first frame after a change of the scan is not clean
    q = [0.] * len(xs)
    for m, k in enumerate(zigzag(len(xs))):
        move = {} if not spots else dict(zip(('stageX', 'stageY'), spots[m % len(spots)]))
        s.set(**{key: float(xs[k])}, **move)
        if move:
            s.wait(.25)                                          # the image settles after a stage move
        q[k] = sharpness(small_frame(s, dt, rsize))
    return np.array(q)


def sweep(s, key, centre, half, n, rsize, lo, hi, spots=None):
    """Try n values of one control on small fast frames, set and return the sharpest. Widens once at an edge."""
    for _ in range(2):
        xs = np.linspace(max(lo, centre - half), min(hi, centre + half), n)
        q = curve(s, key, xs, rsize, spots)
        smooth = np.convolve(np.pad(q, 1, mode='edge'), (.25, .5, .25), 'valid')
        best = vertex(xs, smooth)
        if 0 < int(np.argmax(smooth)) < n - 1:
            break
        centre = best
    s.set(**{key: best})
    # A real peak stands out from the rest of the curve. Noise and charging alone gave at most 1.07 in the simulation, real edges 1.16+.
    s.peak = float(q.max() / max(np.median(q), 1e-12)) if 0 < int(np.argmax(smooth)) < n - 1 else 0.
    return best


def brightness_contrast(s, img, ro_controls, tries=4):
    """Bring the 1-99.8 percentiles to about 10-90 % of the range without clipping."""
    c, b = ro_controls['contrast'], ro_controls['brightness']
    for _ in range(tries):
        lo, hi = np.percentile(img, (1, 99.8)) / FULL
        clipped = lo <= 0.01 or hi >= 0.99
        span, mid = hi - lo, (hi + lo) / 2
        if not clipped and 0.45 <= span <= 0.92:
            break
        if clipped and span > 0.6:
            c = max(5.0, c - 12)
        elif not clipped:
            c = min(95.0, c + (8 if span > 0.25 else 15))
        b = float(np.clip(b + (0.5 - mid) * 40, -50, 50))
        s.set(contrast=float(c), brightness=b)
        img, _ = s.acquire()
    return img


def edge_spot(img, win=(200, 150)):
    """Pixel with the most edges in both directions: a good place to focus on."""
    a = cv2.GaussianBlur(img.astype(np.float32) / FULL, (0, 0), 1.5)
    gx, gy = cv2.Sobel(a, cv2.CV_32F, 1, 0) ** 2, cv2.Sobel(a, cv2.CV_32F, 0, 1) ** 2
    q = np.minimum(cv2.blur(gx, win), cv2.blur(gy, win))
    q[:80], q[-80:], q[:, :110], q[:, -110:] = 0, 0, 0, 0
    v, u = np.unravel_index(int(np.argmax(q)), q.shape)
    return int(u), int(v)


def focus(s, centre, half, n=9, rsize=25, spots=None):
    s.set(reduced=True, rsize=rsize)
    f = sweep(s, 'focus', centre, half, n, rsize, 3.05e-3, 40e-3, spots)      # below 3 mm the stage would touch
    s.set(reduced=False)
    return f


def focus_check(s, f, step, n=5, rsize=25, spots=None):
    """Short sweep around a focus that should be right. Returns (best focus, is it proven). n + 3 actions."""
    s.set(reduced=True, rsize=rsize)
    xs = np.clip(f + step * (np.arange(n) - n // 2), 3.05e-3, 40e-3)
    q = curve(s, 'focus', xs, rsize, spots)
    best = vertex(xs, q)
    s.set(reduced=False, focus=best)
    # a flat curve means that there was nothing to focus on, so it proves nothing
    return best, 0 < int(np.argmax(q)) < n - 1 and max(q) > 1.07 * min(q[0], q[-1])


def stigmate(s, controls, half=0.5, n=7, rsize=25):
    s.set(reduced=True, rsize=rsize)
    out = [sweep(s, k, controls[k], half, n, rsize, -1, 1) for k in ('stigX', 'stigY')]
    s.set(reduced=False)
    return out


def align_gun(s, log=None, good=.9, tried=None):
    """Point the electron source by hand: source tilt (gtX, gtY), then source shift (gsX, gsY), for the largest beam.

    All tasks start with a misaligned column. In the first real practice run only 5 % of the beam arrived, which gave 4 x worse
    images. The read-out gunTransmission shows the beam directly, so no image is needed. Only moves that help are kept.
    Returns the transmission (1 = all), or None when the read-out does not exist.
    """
    def read():
        return s.wait(.1)['readouts'].get('gunTransmission')

    best = read()
    if best is None:
        return None
    at = {k: 0. for k in ('gtX', 'gtY', 'gsX', 'gsY')}
    at.update({k: float(v) for k, v in s.get().items() if k in at})

    def value(**kw):
        s.set(**{k: float(np.clip(v, -1, 1)) for k, v in kw.items()})
        v = read()
        if tried is not None:
            tried.append([{k: round(float(q), 4) for k, q in kw.items()}, v])
        return max(v, 1e-5)

    step = {'gt': .12, 'gs': .12}
    for turn in range(4):
        for g in ('gt', 'gs'):
            if best >= good:
                break
            x, y = g + 'X', g + 'Y'
            for _ in range(3):                                   # widen the step while nothing changes
                h, c = step[g], dict(at)
                around = {}
                for k in (x, y):
                    for d in (h, -h):
                        around[k, d] = value(**{x: c[x], y: c[y], k: c[k] + d})
                if max(around.values()) > 1.02 * best or min(around.values()) < .98 * best:
                    break
                step[g] = min(.5, 2 * h)
            new = {}
            for k in (x, y):                                     # the logarithm of a bell-shaped curve is a parabola
                a, b, m = np.log(around[k, h]), np.log(around[k, -h]), np.log(max(best, 1e-5))
                curve = a + b - 2 * m
                d = h * (b - a) / (2 * curve) if curve < -1e-4 else np.sign(a - b) * 2 * h
                new[k] = float(np.clip(c[k] + np.clip(d, -4 * h, 4 * h), -1, 1))
            (bk, bd), bv = max(around.items(), key=lambda q: q[1])
            v = value(**new)
            if v < bv:                                           # the parabola was wrong: keep the best point that was measured
                new, v = {x: c[x], y: c[y], bk: c[bk] + bd}, bv
            if v > best:
                at.update(new)
                best = v
            else:
                step[g] /= 2
            value(**{x: at[x], y: at[y]})
            step[g] = max(.03, step[g] * .7)
        if best >= good:
            break
    s.set(**at)
    if log:
        log(f'  electron source aligned: {100 * best:.0f} % of the beam arrives')
    return best
