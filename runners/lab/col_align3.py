"""col_align3: rounds of capped corrections (see align_column). Focus and both stigmators from two focal series, once per run, through the lab session API (set, get, readouts, acquire).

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
def joint(dA, RA, dB, RB, fr=30, amax=0.9):
    """RA[k,2]: x, y edges (level); RB[k,2]: d1, d2 (turned). Returns f0, ax, ay, w, rms."""
    scA, scB = RA.max(0), RB.max(0); YA, YB = RA / scA, RB / scB
    def lin(d, y, c, w):
        X = np.c_[1 / (1 + ((d - c) / w) ** 2), np.ones_like(d)]; p, r = nnls(X, y); return r * r
    best = {}
    for w in (12, 18, 27, 40, 60, 90):
        for f0 in np.arange(-fr, fr + 1, 5.0):
            cs = np.arange(-amax, amax + 1e-9, 0.05)
            a = [lin(dA, YA[:, 0], f0 + 119*v, w) + lin(dA, YA[:, 1], f0 - 119*v, w) for v in cs]
            b = [lin(dB, YB[:, 0], f0 - 120*v, w) + lin(dB, YB[:, 1], f0 + 120*v, w) for v in cs]
            i, j = int(np.argmin(a)), int(np.argmin(b)); best[(a[i] + b[j])] = (f0, cs[i], cs[j], w)
    v = min(best); p = np.array(best[v], float)
    def res(q):
        f0, ax, ay, w = q; o = []
        for d, y, c in ((dA, YA[:, 0], f0 + 119*ax), (dA, YA[:, 1], f0 - 119*ax), (dB, YB[:, 0], f0 - 120*ay), (dB, YB[:, 1], f0 + 120*ay)):
            X = np.c_[1 / (1 + ((d - c) / w) ** 2), np.ones_like(d)]; k, _ = nnls(X, y); o.append(X @ k - y)
        return np.concatenate(o)
    r = least_squares(res, p, bounds=([-fr-10, -amax-.05, -amax-.05, 8], [fr+10, amax+.05, amax+.05, 140]), x_scale=[10, .1, .1, 20], diff_step=1e-2)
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


def _series(s, F, level, turned, centre_um, wd, first, d):
    """Both focal series around wd + centre_um; returns the fit and the frame means."""
    M, R = [], []
    for srot in (level, turned):
        first["srot"] = srot
        for o in d:
            s.set(**first, focus=wd + (o + centre_um) * 1e-6)
            first = {}
            a = s.acquire()[0]
            M.append(float(np.mean(a)))
            e = cross(a, F["hi"])
            R.append(e / np.maximum(cross(a, F["lo"]), 1e-12) if F["lo"] else e)
    R = np.clip(np.array(R), 0, np.percentile(np.array(R), 95) * 3)
    n, k = len(d), F["skip"]
    f0, ax, ay, w, rms = joint(d[k:], R[k:n, :2], d, R[n:, 2:], fr=45)
    M = np.array(M)
    drift = float(max(M[:n].max() / max(M[:n].min(), 1e-9), M[n:].max() / max(M[n:].min(), 1e-9)))
    return f0, ax, ay, w, rms, drift


def align_column(s, spec, mag=2000.0, max_rms=0.2, max_drift=1.15, passes=3, step_max=0.5, done_at=0.35,
                 min_left=40, xy=None, dwell=None, res=None):
    """Up to ``passes`` rounds. A round that measures |a| <= done_at writes the whole correction and ends; a larger one
    writes at most step_max along the measured direction (large errors are measured too large, but in the right
    direction: ENGINE 0.6-0.9 starts) and measures again around the focus it found. A round with a bad fit (rms, w at
    its bound, a mean that drifts: charging) ends without writing."""
    info, a0, t0 = {"spec": spec, "rounds": []}, s.actions, s.t
    phase, s.phase = s.phase, "column"
    c = s.get()
    start = {k: c[k] for k in ("hv", "spot", "contrast", "brightness", "detector", "dwell", "res") if k in c}
    if spec == "varies":
        spec, info["conf"] = find_specimen(s)
        info["spec"] = spec
    if spec in FIELD:
        F = dict(FIELD[spec], **({"xy": tuple(xy)} if xy else {}))          # xy: another site [um]
        info["xy"] = list(F["xy"])
        wd = float(s.readouts()["stage"]["wd"])
        level, d = _wrap(-float(c.get("rot", 0.0))), np.array(OFFS, float)
        turned = _wrap(level + math.pi / 4)
        first = dict(BEAM, tilt=0.0, bsX=0.0, bsY=0.0, mag=mag, stageX=F["xy"][0] * 1e-6, stageY=F["xy"][1] * 1e-6)
        if dwell:                                  # lower dose per area against charging (asic: ENGINE 1000x 0.3 us
            first["dwell"] = float(dwell)          # passes at 3 of 4 sites, 1 us at none)
        if res:
            first["res"] = str(res)
        info["beam"] = {"mag": mag, "dwell": first["dwell"], "res": first["res"]}
        pend = {}
        sx, sy, centre, ok, wrote = float(c.get("stigX", 0.0)), float(c.get("stigY", 0.0)), -88.0, False, False
        for k in range(passes):
            if k and getattr(getattr(s, "task", None), "action_budget", 150) - s.actions < min_left:
                break
            f0, ax, ay, w, rms, drift = _series(s, F, level, turned, centre, wd, first, d)
            first, pend = {}, {}
            why = "rms" if rms >= max_rms else "w" if w <= 10 else "drift" if drift > max_drift else ""
            rd = {"ax": round(ax, 3), "ay": round(ay, 3), "f0": round(f0, 1), "w": round(w, 1), "rms": round(rms, 3),
                  "drift": round(drift, 3), "why": why}
            info["rounds"].append(rd)
            if why:
                break
            n = math.hypot(ax, ay)
            f = 1.0 if n <= done_at else step_max / n
            rd["wrote"], rd["left_est"] = round(f * n, 3), round((1 - f) * n, 3)   # |a| written, |a| this round leaves
            sx, sy = float(np.clip(sx - f * ax, -1, 1)), float(np.clip(sy - f * ay, -1, 1))
            pend = first = {"stigX": sx, "stigY": sy}     # goes with the next write (next series or the restore)
            wrote = True
            centre += f0
            if f == 1.0:
                ok = True
                break
        back = dict(start, srot=level, **({"stigX": sx, "stigY": sy} if wrote else {}))
        s.set(**back)                              # the start beam settings again: the policies read them
        last = info["rounds"][-1] if info["rounds"] else {}
        info.update(ok=ok, partial=bool(wrote and not ok),
                    stigX=round(sx, 4), stigY=round(sy, 4), **{q: last.get(q) for q in ("ax", "ay", "f0", "w", "rms", "drift", "why")})
    elif "conf" in info:
        s.set(**start)
    s.phase = phase
    info.update(actions=s.actions - a0, t=round(s.t - t0, 1))
    return info
