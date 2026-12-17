"""Focus and both stigmators from two focal series, once per run, through the lab session API (set, get, readouts, acquire).

With astigmatism, edges across the fast scan axis and along it come to focus at different working distances when stigX is off,
edges on the two diagonals when stigY is off; astigmatism is fixed in the image frame. Measured on the public simulator with
known errors:  centre(x edges) - centre(y edges) = +238 um * stigX error   (layout level in the frame)
               centre(d1) - centre(d2)           = -240 um * stigY error   (layout turned by 45 degrees, by srot)
One series with the layout level gives stigX, one with the scan turned by 45 degrees gives stigY, both with their signs; both
are fitted together (common focus and width). 14 frames, 15 writes. Edge energies are cross products of the even and the odd
rows (no noise floor, no line streaks). Never writes wd. Skipped on metalens (the patch hunts are sharp without it).

    info = align_column(session, "soimems")      # before the policy starts: it reads stigX, stigY with get()
"""
import math

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares, nnls

# um; asic: edge of a gold pad, far from the track window; soimems, mems: etch holes. (high, low) smoothing [px]: the ratio
# cancels the contrast fading of charging; skip: frames left out of the first series (asic pads: plain energy works better)
FIELD = {"soimems": dict(xy=(0.0, -10.0), hi=2.5, lo=8.0, skip=1), "asic": dict(xy=(-61.0, -522.0), hi=1.5, lo=None, skip=0),
         "mems": dict(xy=(300.0, 0.0), hi=2.5, lo=8.0, skip=1)}
BEAM = dict(hv=5500, spot=5, contrast=60.0, brightness=11.0, detector="bse", dwell=1e-6, res="1024x768")
OFFS = (0, -90, 90, -60, 60, -30, 30)


def cross(a, s):
    a = np.asarray(a, float); a = a / (65535.0 if a.max() > 255 else 255.0); h = []
    for k in (0, 1):
        g = nd.gaussian_filter(a[k::2], (s / 2, s)); gy, gx = np.gradient(g); h.append((gx, gy / 2))
    (x, y), (X, Y) = h
    return np.array([(x*X).mean(), (y*Y).mean(), ((x+y)*(X+Y)).mean()/2, ((x-y)*(X-Y)).mean()/2])
def joint(dA, RA, dB, RB, fr=30):
    """RA[k,2]: x, y edges (level); RB[k,2]: d1, d2 (turned). Returns f0, ax, ay, w, rms."""
    scA, scB = RA.max(0), RB.max(0); YA, YB = RA / scA, RB / scB
    def lin(d, y, c, w):
        X = np.c_[1 / (1 + ((d - c) / w) ** 2), np.ones_like(d)]; p, r = nnls(X, y); return r * r
    best = {}
    for w in (12, 18, 27, 40, 60, 90):
        for f0 in np.arange(-fr, fr + 1, 5.0):
            cs = np.arange(-0.5, 0.51, 0.05)
            a = [lin(dA, YA[:, 0], f0 + 119*v, w) + lin(dA, YA[:, 1], f0 - 119*v, w) for v in cs]
            b = [lin(dB, YB[:, 0], f0 - 120*v, w) + lin(dB, YB[:, 1], f0 + 120*v, w) for v in cs]
            i, j = int(np.argmin(a)), int(np.argmin(b)); best[(a[i] + b[j])] = (f0, cs[i], cs[j], w)
    v = min(best); p = np.array(best[v], float)
    def res(q):
        f0, ax, ay, w = q; o = []
        for d, y, c in ((dA, YA[:, 0], f0 + 119*ax), (dA, YA[:, 1], f0 - 119*ax), (dB, YB[:, 0], f0 - 120*ay), (dB, YB[:, 1], f0 + 120*ay)):
            X = np.c_[1 / (1 + ((d - c) / w) ** 2), np.ones_like(d)]; k, _ = nnls(X, y); o.append(X @ k - y)
        return np.concatenate(o)
    r = least_squares(res, p, bounds=([-fr-10, -.6, -.6, 8], [fr+10, .6, .6, 140]), x_scale=[10, .1, .1, 20], diff_step=1e-2)
    return (*r.x, float(np.sqrt(2 * r.cost / len(r.fun))))

def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def find_specimen(s, min_conf=0.25):
    """Name of the specimen from one overview at stage (0, 0), for the hunts that do not say."""
    from lab.recog.specimen import identify_specimen

    c, ro = s.get(), s.readouts()
    s.set(**BEAM, mag=150.0, srot=_wrap(-float(c.get("rot", 0.0))), tilt=0.0, bsX=0.0, bsY=0.0, stageX=0.0, stageY=0.0,
          focus=float(ro["stage"]["wd"]) - 87e-6)
    img = np.asarray(s.acquire()[0], float)
    name, conf, _ = identify_specimen((img / (65535.0 if img.max() > 255 else 255.0)).astype(np.float32), 0.127 / 150.0 / 1024)
    return (str(name) if conf >= min_conf else "unknown"), float(conf)


def align_column(s, spec, mag=2000.0, max_rms=0.2):
    info, a0, t0 = {"spec": spec}, s.actions, s.t
    phase, s.phase = s.phase, "column"
    c = s.get()
    start = {k: c[k] for k in ("hv", "spot", "contrast", "brightness", "detector", "dwell") if k in c}
    if spec == "varies":
        spec, info["conf"] = find_specimen(s)
        info["spec"] = spec
    if spec in FIELD:
        F = FIELD[spec]
        wd = float(s.readouts()["stage"]["wd"])
        level, d = _wrap(-float(c.get("rot", 0.0))), np.array(OFFS, float)
        turned, R, first = _wrap(level + math.pi / 4), [], dict(BEAM, tilt=0.0, bsX=0.0, bsY=0.0, mag=mag, stageX=F["xy"][0] * 1e-6, stageY=F["xy"][1] * 1e-6)
        for srot in (level, turned):
            first["srot"] = srot
            for o in d:
                s.set(**first, focus=wd + (o - 88.0) * 1e-6)
                first = {}
                a = s.acquire()[0]
                e = cross(a, F["hi"])
                R.append(e / np.maximum(cross(a, F["lo"]), 1e-12) if F["lo"] else e)
        R = np.array(R)
        R = np.clip(R, 0, np.percentile(R, 95) * 3)
        n, k = len(d), F["skip"]
        f0, ax, ay, w, rms = joint(d[k:], R[k:n, :2], d, R[n:, 2:])
        ok = bool(rms < max_rms and max(abs(ax), abs(ay)) < 0.55)
        back = {q: v for q, v in start.items()}
        back["srot"] = level
        if ok:
            back.update(stigX=float(np.clip(float(c.get("stigX", 0.0)) - ax, -1, 1)), stigY=float(np.clip(float(c.get("stigY", 0.0)) - ay, -1, 1)))
        s.set(**back)                              # the start beam settings again: the policies read them
        info.update(ok=ok, ax=round(ax, 3), ay=round(ay, 3), f0=round(f0, 1), w=round(w, 1), rms=round(rms, 3))
    elif "conf" in info:
        s.set(**start)
    s.phase = phase
    info.update(actions=s.actions - a0, t=round(s.t - t0, 1))
    return info
