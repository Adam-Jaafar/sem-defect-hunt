"""Per target frame: deviation of ours from the consensus of Yichen and Adam (both accepted and within 0.3*tol of each
other). Error of each against the reference. Run-level: which frame our policy answered from (zoom) vs verify."""
import json, math, sys, statistics as st
SUF = sys.argv[1] if len(sys.argv) > 1 else "_engine"
M = {f["file"]: f for f in json.load(open(f"manifest{SUF}.json"))["frames"]}
D = {m: {o["file"]: o for o in json.load(open(f"dets_{m}{SUF}.json"))} for m in ["ours", "yichen", "adam"]}
def first(o):
    a = [d for d in (o["dets"] or []) if d.get("found")]; return a[0]["xy"] if a else None
dist = lambda p, q: math.hypot(p[0]-q[0], p[1]-q[1])
seen=set(); stats = {}
for fn, f in M.items():
    if f["cat"] != "target" or f["md5"] in seen: continue
    seen.add(f["md5"])
    o, y, a = (first(D[m][fn]) for m in ["ours", "yichen", "adam"])
    t = f["task"]; tol = f["tol_um"]; ref = f["app_um"]
    s = stats.setdefault(t, dict(n=0, cons=0, dev=0, dev_ours_closer=0, dev_cons_closer=0, rows=[]))
    s["n"] += 1
    if not (y and a) or dist(y, a) > 0.3 * tol: continue
    c = [(y[0]+a[0])/2, (y[1]+a[1])/2]; s["cons"] += 1
    if o is None or dist(o, c) > 0.3 * tol:
        s["dev"] += 1
        eo = dist(o, ref) if o else None; ec = dist(c, ref)
        if eo is not None and eo < ec: s["dev_ours_closer"] += 1
        else: s["dev_cons_closer"] += 1
        s["rows"].append((f["run"].split("_",1)[1], f["file"].split("/")[-1], f["phase"], round(eo,3) if eo else None, round(ec,3), tol))
for t, s in stats.items():
    print(t, {k: v for k, v in s.items() if k != "rows"})
    for r in s["rows"]: print("   ", r)
