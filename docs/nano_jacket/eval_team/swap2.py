"""ENGINE counterfactual with the same drift correction: answer_m = our submitted answer + (method xy - ours xy) on the
frame our policy answered from (last zoom frame). True target from runs.jsonl. q = 1 - 0.5 err/tol, 0 if outside."""
import json, math, statistics as st, sys
M = json.load(open("manifest_engine.json"))["frames"]
D = {m: {o["file"]: o for o in json.load(open(f"dets_{m}_engine.json"))} for m in ["ours", "yichen", "adam", "olivia"]}
runs = {f'{r["hunt"]}_{r["spec"]}_{r["seed"]}_{r["mode"]}': r for r in map(json.loads, open("engine/runs.jsonl"))}
def first(o):
    a = [d for d in (o["dets"] or []) if d.get("found")]; return a[0]["xy"] if a else None
q = lambda e, tol: 0.0 if e is None or e > tol else 1 - 0.5 * e / tol
for task in ("hunt-track-short", "hunt-track-crack", "hunt-pad-crack", "hunt-particle-find"):
    res = {}
    for name, r in sorted(runs.items()):
        if r["hunt"] != task: continue
        tol = r["tol"] * 1e6; T = r["target_um"]; A = [r["answer"]["x"] * 1e6, r["answer"]["y"] * 1e6]
        zoom = [f for f in M if f["run"] == name and f["cat"] == "target" and f["phase"] == "zoom"]
        po = first(D["ours"][zoom[-1]["file"]]) if zoom else None
        res.setdefault("ours (submitted)", []).append((math.hypot(A[0]-T[0], A[1]-T[1]), tol))
        for m in ("yichen", "adam", "olivia"):
            pm = first(D[m][zoom[-1]["file"]]) if zoom else None
            if po and pm:
                B = [A[0] + pm[0] - po[0], A[1] + pm[1] - po[1]]; e = math.hypot(B[0]-T[0], B[1]-T[1])
            else:
                e = None
            res.setdefault(m + " on answer frame", []).append((e, tol))
        # fallback rule: Yichen if it disagrees with ours by > 0.3 tol and Adam agrees with Yichen, else ours
        py, pa = (first(D[m][zoom[-1]["file"]]) if zoom else None for m in ("yichen", "adam"))
        if po and py and pa and math.hypot(py[0]-pa[0], py[1]-pa[1]) < 0.3*tol and math.hypot(po[0]-py[0], po[1]-py[1]) > 0.3*tol:
            B = [A[0] + py[0] - po[0], A[1] + py[1] - po[1]]; e = math.hypot(B[0]-T[0], B[1]-T[1])
        else:
            e = math.hypot(A[0]-T[0], A[1]-T[1])
        res.setdefault("rule: consensus override", []).append((e, tol))
    print(task)
    for k, L in res.items():
        ok = sum(1 for e, t in L if e is not None and e <= t)
        print(f"   {k:28s} within tol {ok}/{len(L)}  mean q {st.mean(q(e,t) for e,t in L):.3f}   errs " + " ".join(f"{e:.2f}" if e is not None else "-" for e, t in L))
