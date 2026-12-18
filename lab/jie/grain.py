# Copied unchanged from Jie Fan, branch jie-hackathon3-practice-agent 088844a, jie_practice_agent/grain.py (only the imports of
# his top-level modules are made relative). Used by lab/policies/jie_gap.py for gap-particle.
"""Find a grain below 1 um in the gaps between comb fingers, without a reference picture.

Along the fingers nothing changes, so each row minus its own running median (4 um) shows only short things. A grain is round: the rows above
and below its brightest row are bright too. A dash of the detector is one row high and longer than it is high.

On the real pictures of 17 December it puts both grains first (24 to 29, at 1650x and at 1250x; the strongest wrong one 14), where the other detectors reported dashes
or nothing. One of the two gaps was only 1.1 um wide.
"""
import math

import cv2
import numpy as np
from scipy import ndimage as nd


def find(img, px, most=6):
    """[(u, v, signal, diameter in um)] in picture pixels, strongest first. px in um. The picture must be level and not filtered."""
    a = img.astype(np.float32) / np.iinfo(img.dtype).max
    a = np.minimum(a, np.percentile(a, 99.95) + .02)
    wide = int(round(4. / px)) | 1
    rows = nd.median_filter(a, size=(1, wide), mode='nearest')      # the layout
    r0 = a - rows
    r = cv2.GaussianBlur(r0, (0, 0), max(.7, .11 / px))
    s = 1.48 * np.median(abs(r - np.median(r)))
    lo, hi = np.percentile(rows, [3, 80])
    soft = cv2.blur(rows, (1, 3))
    k = int(round(3.5 / px))                                        # a gap: dark, with a finger above and one below
    up = nd.maximum_filter1d(soft, k, axis=0, origin=k // 2 - 1 + k % 2)
    dn = nd.maximum_filter1d(soft, k, axis=0, origin=-(k // 2))
    level = (lo + hi) / 2
    gap = (soft < level) & (up > level) & (dn > level)
    if px <= .04:
        # At verification magnification the local gap floor may have risen above
        # the global cutoff. Require evidence of two brighter finger edges.
        gap = np.minimum(up, dn) - soft > .25 * max(hi - lo, .02)
    if gap.sum() < 200:
        return []
    inside = r[gap]                                                 # the noise of the gaps themselves, dashes and grain do not count
    noise = 1.48 * np.median(abs(inside - np.median(inside)))
    z = r / max(noise, .3 * s, 1e-4)
    top = (z == nd.maximum_filter(z, int(round(1. / px)) | 1)) & (z > 5) & gap
    edge = 6
    top[:edge] = top[-edge:] = False
    top[:, :edge] = top[:, -edge:] = False
    out = []
    for v, u in sorted(zip(*np.nonzero(top)), key=lambda q: -z[q]):
        n = max(3, int(round(.9 / px)))
        y0, x0 = max(v - n, 0), max(u - n, 0)
        c = r0[y0:v + n + 1, x0:u + n + 1]
        g = cv2.GaussianBlur(c, (0, 0), .6)
        peak = g[v - y0 - 1:v - y0 + 2, u - x0 - 1:u - x0 + 2].max()
        lab, _ = nd.label(g > .45 * peak)
        i = lab[v - y0, u - x0]
        if not i:
            continue
        vv, uu = np.nonzero(lab == i)
        h, w = np.ptp(vv) + 1, np.ptp(uu) + 1
        # each of three rows must hold part of the signal: a dash has it all in one row, two touching dashes in two
        band = r0[v - 2:v + 3, max(0, u - w // 2 - 1):u + w // 2 + 2].mean(1)
        three = np.sort(np.clip(band, 0, None))[::-1]
        if h < max(2, .22 / px) or w > 2.2 * h or max(h, w) * px > 1.5 or three[2] < .22 * three[0]:
            continue
        if px <= .04:
            # A round grain stands above the gap floor on BOTH sides. A corner
            # can have a large residual on one side alone.
            r1 = max(2, int(round(.12 / px)))
            dx = int(round(.75 / px))
            if u < dx + r1 or u + dx + r1 >= a.shape[1] or v < r1 or v + r1 >= a.shape[0]:
                continue
            def sample(x):
                return np.median(a[v-r1:v+r1+1, x-r1:x+r1+1])
            left, centre, right = sample(u-dx), sample(u), sample(u+dx)
            if centre - max(left, right) <= max(.25 * (hi-lo), abs(left-right), .02):
                continue
        q = np.clip(g[vv, uu], 0, None)
        out.append((float(x0 + (q * uu).sum() / q.sum()), float(y0 + (q * vv).sum() / q.sum()), float(z[v, u]), float(2 * np.sqrt(len(vv) / np.pi) * px)))
        if len(out) >= most:
            break
    return out


def again(img, px, reach=.8):
    """(u, v, signal, diameter in um) of the grain in the middle of a picture centred on it, or None. It does not ask for the fingers around it:
    after a few pictures the charge turns their contrast round, and `find` then saw no gap (17 December: a grain of signal 84 was lost)."""
    a = img.astype(np.float32) / np.iinfo(img.dtype).max
    h, w = a.shape
    n, m = int(round(reach / px)), int(round(2.5 / px))
    y0, x0 = h // 2 - n, w // 2 - n
    b = cv2.medianBlur(a[y0:y0 + 2 * n, x0:x0 + 2 * n], 3)       # takes out the dashes, which are one row high
    g = cv2.GaussianBlur(b, (0, 0), max(.7, .06 / px))
    ring = np.concatenate([a[y0:y0 + 2 * n, max(0, x0 - m):x0], a[y0:y0 + 2 * n, x0 + 2 * n:x0 + 2 * n + m]], 1)
    base = np.median(ring, 1)[:, None]                           # row by row: the fingers run along the rows
    d = g - cv2.blur(base, (1, 5)).reshape(-1, 1)
    noise = 1.48 * np.median(abs(cv2.GaussianBlur(ring, (0, 0), max(.7, .06 / px)) - cv2.blur(base, (1, 5)).reshape(-1, 1))) + 1e-5
    v, u = np.unravel_index(np.argmax(d), d.shape)
    lab, _ = nd.label(d > .5 * d[v, u])
    vv, uu = np.nonzero(lab == lab[v, u])
    size = 2 * np.sqrt(len(vv) / np.pi) * px
    hh, ww = np.ptp(vv) + 1, np.ptp(uu) + 1
    if not .15 < size < 1. or max(hh, ww) > 2 * min(hh, ww) or not (0 < vv.min() and vv.max() < 2 * n - 1 and 0 < uu.min() and uu.max() < 2 * n - 1):
        return None
    q = d[vv, uu]
    return float(x0 + (q * uu).sum() / q.sum()), float(y0 + (q * vv).sum() / q.sum()), float(d[v, u] / noise), float(size)


SEARCH, LOOK = 1250., 4000.
STIG_TOUCH = 0.                                                  # speed variant (jie_gap col_stig_touch): after the grain focus, 3-point stigX and
                                                                 # stigY scans of +-STIG_TOUCH at the grain (0 = off, as in Jie's solver)
STIG_EXT = 2                                                     # extra steps when the touch-up best is at an end (col_stig_ext)
ACROSS = 18                                                     # pixels of the grain in the last picture: the server wants at least 15


def solve(session, out, send, note=print):
    """Overview, both combs at 1250x, a closer look at each candidate, focus on the grain, position. `session` must show true places
    (column.Undrift) and original pictures. About 20 settings."""
    from lab.col_align import BEAM
    from lab.recog.comb import find_combs

    shots = [0]

    def shot(x, y, mag, dwell=1e-6, **v):
        session.set(stageX=float(x), stageY=float(y), mag=float(mag), dwell=dwell, **v)
        img, ro = session.acquire()
        shots[0] += 1
        cv2.imwrite(str(out / f'{shots[0]:02d}_{mag:.0f}x.png'), img)
        return img, ro

    def places(img, ro, least=5.):
        p = ro['pixel'] * 1e6
        h, w = img.shape
        return [(ro['stage']['x'] - (u - w / 2) * p * 1e-6, ro['stage']['y'] - (v - h / 2) * p * 1e-6, z, d)
                for u, v, z, d in find(img, p) if z >= least]

    def here(img, ro):
        """The grain in the middle of a closer picture, as a list like `places` gives."""
        p = ro['pixel'] * 1e6
        q = again(img, p)
        h, w = img.shape
        return [(ro['stage']['x'] - (q[0] - w / 2) * p * 1e-6, ro['stage']['y'] - (q[1] - h / 2) * p * 1e-6, q[2], q[3])] if q and q[2] >= 8 else []

    c = session.get()
    focus = float(c['focus'])
    beam = dict(hv=BEAM['hv'], spot=BEAM['spot'], contrast=BEAM['contrast'], brightness=BEAM['brightness'], detector='bse', res='1024x768',
                tilt=0., bsX=0., bsY=0., srot=math.remainder(-float(c.get('rot', 0.)), 2 * math.pi), reduced=False)
    img, ro = shot(0., 0., 200., **beam)
    boxes = find_combs(img, ro['pixel'], (ro['stage']['x'], ro['stage']['y']))
    note(f'  grain: {len(boxes)} combs')
    if not boxes:
        return
    for mag in (SEARCH, 1.4 * SEARCH):                           # the second round only when the first finds nothing
        tried = []  # keep a separate verification budget for the higher-resolution survey
        fx = .127 / mag
        fy, found = .75 * fx, []
        for b in boxes:
            nx, ny = (max(1, math.ceil((q + 4e-6) / f)) for q, f in ((b.x1 - b.x0, fx * .96), (b.y1 - b.y0, fy * .94)))
            mid = lambda a, b, n: (a + b) / 2 + (np.arange(n) - (n - 1) / 2) * ((b - a + 4e-6) / n)
            for i, y in enumerate(mid(b.y0, b.y1, ny)):
                for x in mid(b.x0, b.x1, nx)[::-1 if i % 2 else 1]:
                    found += places(*shot(x, y, mag, focus=focus))
        found.sort(key=lambda q: -q[2])
        note('  grain candidates [um, signal]: ' + ', '.join(f'({x * 1e6:.1f}, {y * 1e6:.1f}) {z:.1f}' for x, y, z, _ in found[:5]))
        for x, y, z, _ in found:
            if len(tried) >= (6 if mag == SEARCH else 2) or any(math.hypot(x - a, y - b) < 1.5e-6 for a, b in tried):
                continue
            tried.append((x, y))
            near = [q for q in places(*shot(x, y, LOOK, focus=focus), least=12.) if math.hypot(q[0] - x, q[1] - y) < 1.5e-6]
            if not near:
                continue
            x, y, z2, size = near[0]
            last_mag = float(np.clip(ACROSS * .127e6 / 1024 / size, 4500, 8000))
            E, offs = [], np.array((-12., -6., 0., 6., 12.))
            for o in offs:                                       # sharpest rim of the grain itself: both directions at once
                img, ro = shot(x, y, last_mag, focus=focus + o * 1e-6)
                n = int(.9e-6 / ro['pixel'])
                q = cv2.GaussianBlur(img[384 - n:384 + n, 512 - n:512 + n].astype('f'), (0, 0), 1.2)
                gx, gy = np.gradient(q)
                E.append(float(np.percentile(np.hypot(gx, gy), 98)))
            i = int(np.argmax(E))
            best = offs[i]
            if 0 < i < 4 and 2 * E[i] > E[i - 1] + E[i + 1]:
                best += 3. * (E[i + 1] - E[i - 1]) / (2 * E[i] - E[i - 1] - E[i + 1])
            if STIG_TOUCH > 0:                                   # a short stigmator touch-up on the grain, scored like the focus
                c0 = session.get()
                st = {'stigX': float(c0.get('stigX', 0.)), 'stigY': float(c0.get('stigY', 0.))}
                for k in ('stigX', 'stigY'):
                    S, ds = [], np.array((-STIG_TOUCH, 0., STIG_TOUCH))
                    for d in ds:
                        img, ro = shot(x, y, last_mag, focus=focus + float(best) * 1e-6, **{**st, k: st[k] + float(d)})
                        n = int(.9e-6 / ro['pixel'])
                        q = cv2.GaussianBlur(img[384 - n:384 + n, 512 - n:512 + n].astype('f'), (0, 0), 1.2)
                        gx, gy = np.gradient(q)
                        S.append(float(np.percentile(np.hypot(gx, gy), 98)))
                    for _ in range(STIG_EXT):                    # adaptive: best at an end of the scan -> one more step that way
                        j = int(np.argmax(S))
                        if 0 < j < len(ds) - 1:
                            break
                        d = float(ds[j] + (STIG_TOUCH if j == len(ds) - 1 else -STIG_TOUCH))
                        img, ro = shot(x, y, last_mag, focus=focus + float(best) * 1e-6, **{**st, k: st[k] + d})
                        n = int(.9e-6 / ro['pixel'])
                        q = cv2.GaussianBlur(img[384 - n:384 + n, 512 - n:512 + n].astype('f'), (0, 0), 1.2)
                        gx, gy = np.gradient(q)
                        e = float(np.percentile(np.hypot(gx, gy), 98))
                        ds, S = (np.r_[ds, d], S + [e]) if j == len(ds) - 1 else (np.r_[d, ds], [e] + S)
                    j = int(np.argmax(S))
                    v = float(ds[j])
                    if 0 < j < len(ds) - 1 and 2 * S[j] > S[j - 1] + S[j + 1]:
                        v = float(ds[j] + np.clip(STIG_TOUCH * (S[j + 1] - S[j - 1]) / (2 * (2 * S[j] - S[j - 1] - S[j + 1])), -STIG_TOUCH, STIG_TOUCH))
                    st[k] = st[k] + v
                    note(f"  stig touch {k}: {[round(e) for e in S]} -> {v:+.3f}")
                session.set(**st)
            img, ro = shot(x, y, last_mag, focus=focus + float(best) * 1e-6)
            last = [q for q in here(img, ro) if math.hypot(q[0] - x, q[1] - y) < .6e-6]
            note(f"  grain at ({x * 1e6:.2f}, {y * 1e6:.2f}) um: signal {z:.1f}, {z2:.1f}, {last[0][2] if last else 0:.1f}; focus {best:+.1f} um, "
                 f"sharpness {[round(e) for e in E]}")
            if last:
                across = last[0][3] * 1e-6 / ro['pixel']
                if across < 15:
                    # One more view only if the required span is achievable.
                    mag2 = min(8000., last_mag * ACROSS / max(.1, across))
                    if across * mag2 / last_mag < 15:
                        continue
                    img, ro = shot(last[0][0], last[0][1], mag2)
                    last = [q for q in here(img, ro) if math.hypot(q[0] - x, q[1] - y) < .45e-6
                            and q[3] * 1e-6 / ro['pixel'] >= 15]
                    if not last:
                        continue
                send(sure=0 < i < 4 and E[i] > max(E[0], E[-1]), seen=True, x=float(last[0][0]), y=float(last[0][1]))
                return
        if found and found[0][2] > 18:                            # something clear was there but did not hold: more of the same does not help
            break
