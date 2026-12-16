"""agent.py - autonomous SEM hunt agent (Virtual SEM by Diogo Aguiam & Joana Santos, INL).
Usage:  set SEM_KEY=...      python agent.py list | python agent.py run <challenge-id> [--submit]
Validated end-to-end on try-hunt-particle-find (solved).
"""
import sys, json, math, numpy as np
from sem import req, Sess, log
from align import align_column, autocb, grab, sharp
from nav import goto_px
from blobs import blobs
from big import big_object
import cv2
from PIL import Image

def s2(im):   # focus metric that holds up in noisy, low-kV frames (validated)
    m = cv2.medianBlur((np.clip(im, 0, 1) * 255).astype(np.uint8), 5).astype(np.float32)
    m = cv2.resize(m, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    d = cv2.GaussianBlur(m, (0, 0), 1.5) - cv2.GaussianBlur(m, (0, 0), 5)
    return float((d * d).mean() / (m.mean() ** 2 + 1)) * 1e4

def focus(x, centre, span, n):
    r = []
    for f in np.linspace(centre - span, centre + span, n):
        x.set(focus=float(f)); im, _ = grab(x, settle=1.2); r.append((s2(im), float(f)))
    s = np.array([a for a, _ in r]); f = np.array([b for _, b in r]); i = int(np.argmax(s))
    sl = slice(max(0, i - 3), i + 4); p = np.polyfit(f[sl], s[sl], 2)
    best = -p[1] / (2 * p[0]) if p[0] < 0 else f[i]
    best = float(np.clip(best, f.min(), f.max())); x.set(focus=best); log(ev="focus", sweep=r, best=best); return best

def stig(x, span=0.2, n=5):
    c = x.get()
    for k in ("stigX", "stigY"):
        vs = np.linspace(c[k] - span, c[k] + span, n); sc = []
        for v in vs:
            x.set(**{k: float(np.clip(v, -1, 1))}); im, _ = grab(x, settle=1.2); sc.append(s2(im))
        c[k] = float(vs[int(np.argmax(sc))]); x.set(**{k: c[k]})

def setup(x):
    """Undo the start offsets, align the column from the panel meters, find the sample at 100x."""
    c = x.get()
    x.set(rot=0, tilt=0, srot=0, bsX=0, bsY=0, stageX=0, stageY=0, focus=c["wd"] - 1e-4,
          stigX=0, stigY=0, mag=2000, res="512x384", dwell=1e-6)
    m = align_column(x); log(ev="column", sw=m["sw"], sc=m["sc"], gun=m["gun"])
    x.set(mag=300, dwell=2e-6); focus(x, c["wd"] - 1e-4, 3e-4, 13)
    x.set(mag=100, res="1024x768"); autocb(x)
    return grab(x, "run/overview.png", settle=1.5)

def zoom_on(x, u, v, ro, mags=(400, 1500, 2500)):
    goto_px(x, u, v, ro)
    for mag in mags:
        x.set(mag=mag); im, ro = grab(x, settle=1.0)
        b = big_object(im)
        if b and not b["touches"]: goto_px(x, b["u"], b["v"], ro)
    f0 = x.get()["focus"]; f = focus(x, f0, 1e-4, 9); stig(x); focus(x, f, 3e-5, 9); autocb(x)
    im, ro = grab(x, settle=1.2); b = big_object(im)
    if b: goto_px(x, b["u"], b["v"], ro)
    im, ro = grab(x, "run/final.png", settle=1.2)
    return im, ro, big_object(im)

def solve(cid, submit=False):
    d = req("GET", f"/v1/challenges/{cid}"); kind = d["answer_format"]["type"]
    x = Sess(req("POST", f"/v1/challenges/{cid}/start")["id"])
    im, ro = setup(x)
    cands = blobs(im)                       # classical detector; swap in unet.detect(im) once trained
    log(ev="candidates", c=cands[:10])
    if not cands: return print("no candidate")
    b = cands[0]
    im, ro, obj = zoom_on(x, b["u"], b["v"], ro)
    c = x.get(); pix = ro["hfw"] / im.shape[1]
    result = dict(challenge=cid, stage=(c["stageX"], c["stageY"]), diameter_m=obj["deq"] * pix if obj else None)
    print(json.dumps(result)); log(ev="result", **result)
    if submit:
        ans = dict(x=c["stageX"], y=c["stageY"]) if kind == "locate" else dict(value=result["diameter_m"])
        print(x.submit(**ans))

if __name__ == "__main__":
    import os; os.makedirs("run", exist_ok=True)
    if sys.argv[1] == "list":
        for c in req("GET", "/v1/challenges")["challenges"]: print(c["id"], c["status"], c["answer"])
    else: solve(sys.argv[2], "--submit" in sys.argv)
