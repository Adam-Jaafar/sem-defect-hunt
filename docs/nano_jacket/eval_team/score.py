"""Score the detector outputs dets_<method>.json against the manifest references. Writes scores.json (tables) and
rows.json (one row per frame and method). Error = distance of the method's first ACCEPTED detection to the apparent
reference position of the frame (ref + d0 n)."""
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import os

HERE = Path(__file__).resolve().parent
SET = os.environ.get("NJ_SET", "")
SUF = "_" + SET if SET else ""
M = json.load(open(HERE / f"manifest{SUF}.json"))
METHODS = ["ours", "adam", "yichen", "olivia"]
TASKS = ["hunt-track-short", "hunt-track-crack", "hunt-pad-crack", "hunt-patch-etched", "hunt-particle-find"]
frames, seen = {}, set()
for f in M["frames"]:                     # identical frames (repeat runs of one sample) count once
    if f["cat"] and f["md5"] not in seen:
        seen.add(f["md5"])
        frames[f["file"]] = f
dets = {m: {o["file"]: o for o in json.load(open(HERE / f"dets_{m}{SUF}.json"))} for m in METHODS}


def err_um(f, d):
    return math.hypot(d["xy"][0] - f["app_um"][0], d["xy"][1] - f["app_um"][1])


rows = []
for m in METHODS:
    for fn, f in frames.items():
        o = dets[m][fn]
        ds = o["dets"]
        if ds is None:                                   # method not applicable to this frame (olivia on surveys)
            continue
        acc = [d for d in ds if d.get("found")]
        top = acc[0] if acc else None
        rows.append(dict(method=m, task=f["task"], run=f["run"], sample=f["sample"], file=Path(fn).name, cat=f["cat"],
                         phase=f["phase"], mag=f["mag"], tol_um=f["tol_um"], d0_um=f["d0_um"], exception=bool(o["error"]),
                         found=top is not None, err_um=round(err_um(f, top), 3) if top else None,
                         top_any_err_um=round(err_um(f, ds[0]), 3) if ds else None,
                         any_acc_within_tol=any(err_um(f, d) <= f["tol_um"] for d in acc),
                         n_acc=len(acc), score=top.get("score") if top else None, kind=top.get("kind") if top else None,
                         confident=bool(top.get("confident")) if top and "confident" in top else None))


def med(v):
    return round(statistics.median(v), 3) if v else None


tables = {}
for t in TASKS:
    tables[t] = {}
    for m in METHODS:
        R = [r for r in rows if r["task"] == t and r["method"] == m]
        tg = [r for r in R if r["cat"] == "target"]
        sw = [r for r in R if r["cat"] == "survey_with"]
        so = [r for r in R if r["cat"] == "survey_without"]
        errs = [r["err_um"] for r in tg if r["found"]]
        tol = tg[0]["tol_um"] if tg else None
        # run level: the method's best accepted survey sighting over the whole run (its own ranking score)
        runs = defaultdict(list)
        for r in sw + so:
            runs[r["run"]].append(r)
        top1 = []
        for run, rr in runs.items():
            best = None
            for r in rr:
                if r["found"] and (best is None or (r["score"] or 0) > (best["score"] or 0)):
                    best = r
            top1.append(best is not None and best["cat"] == "survey_with" and best["err_um"] <= best["tol_um"])
        tables[t][m] = dict(
            n_target=len(tg), found=sum(r["found"] for r in tg),
            median_err_um=med(errs), median_err_over_tol=med([e / tol for e in errs]) if tol else None,
            max_err_um=round(max(errs), 3) if errs else None,
            within_tol=sum(1 for r in tg if r["found"] and r["err_um"] <= r["tol_um"]),
            n_survey_with=len(sw), survey_found_at_target=sum(r["any_acc_within_tol"] for r in sw),
            survey_top_is_target=sum(1 for r in sw if r["found"] and r["err_um"] <= r["tol_um"]),
            n_survey_without=len(so), false_hits=sum(r["found"] for r in so) if so else None,
            false_hits_confident=sum(bool(r["confident"]) for r in so) if m == "adam" and so else None,
            runs_with_survey=len(top1), run_top1_correct=sum(top1),
            exceptions=sum(r["exception"] for r in R))
json.dump(rows, open(HERE / f"rows{SUF}.json", "w"), indent=1)
json.dump(dict(set=SET or "live", tables=tables, runs=[{k: v for k, v in r.items() if k != "params"} for r in M["runs"]]),
          open(HERE / f"scores{SUF}.json", "w"), indent=1)
for t in TASKS:
    print(t)
    for m in METHODS:
        print("  ", m, tables[t][m])
