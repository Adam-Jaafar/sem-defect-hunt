"""Markdown tables from scores.json / scores_engine.json (and the Jie engine runs) -> tables.md."""
import json
import math
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ["hunt-track-short", "hunt-track-crack", "hunt-pad-crack", "hunt-patch-etched", "hunt-particle-find"]
TOL = {"hunt-track-short": 0.6, "hunt-track-crack": 0.6, "hunt-pad-crack": 1.5, "hunt-patch-etched": 3.0,
       "hunt-particle-find": 2.0}
NAME = {"ours": "ours (shipped)", "adam": "Adam VoidAndDefectDetector", "yichen": "Yichen V8", "olivia": "Olivia auto_measure"}


def f(v, nd=2):
    return "–" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def table(sc, task):
    out = [f"| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | "
           f"false hits (tiles without target) | runs: best survey sighting = target |",
           "|---|---|---|---|---|---|---|---|---|"]
    for m in ("ours", "adam", "yichen", "olivia"):
        d = sc["tables"][task][m]
        fh = "n/a (centring only)" if m == "olivia" else (
            "–" if not d["n_survey_without"] else f'{d["false_hits"]}/{d["n_survey_without"]}' +
            (f' ({d["false_hits_confident"]} confident)' if d["false_hits_confident"] is not None else ""))
        sw = "n/a" if m == "olivia" else ("–" if not d["n_survey_with"] else f'{d["survey_found_at_target"]}/{d["n_survey_with"]}')
        rt = "n/a" if m == "olivia" else ("–" if not d["runs_with_survey"] else f'{d["run_top1_correct"]}/{d["runs_with_survey"]}')
        out.append(f'| {NAME[m]} | {d["n_target"]} | {d["found"]}/{d["n_target"]} | {f(d["median_err_um"])} | '
                   f'{f(d["median_err_over_tol"])} | {d["within_tol"]}/{d["n_target"]} | {sw} | {fh} | {rt} |')
    return "\n".join(out)


md = []
for name, fn in (("LIVE", "scores.json"), ("ENGINE", "scores_engine.json")):
    p = HERE / fn
    if not p.exists():
        continue
    sc = json.load(open(p))
    md.append(f"## {name}\n")
    for t in TASKS:
        md.append(f"### {name} {t} (tolerance {TOL[t]} µm)\n\n" + table(sc, t) + "\n")
jp = HERE / "engine/jie/jie_info.jsonl"
rp = HERE / "engine/jie/runs.jsonl"
if jp.exists() and rp.exists():
    info = {(r["hunt"], r["seed"], r.get("cfg")): r for r in map(json.loads, open(jp))}
    runs = [json.loads(l) for l in open(rp)]
    md.append("## ENGINE: Jie's DecisionAgent end to end\n")
    md.append("| config | detector chosen by his plan | hunt | runs | proposal made | verified by the agent | engine: correct | verified and correct | "
              "median err µm (proposals) | median actions |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for cfg in ("A", "B", "C", "D"):
        for t in TASKS:
            rr = [r for r in runs if r["hunt"] == t and r.get("tag") == "jie" + cfg]
            if not rr:
                continue
            ii = [info.get((t, r["seed"], cfg), {}) for r in rr]
            errs = [r["err"] * 1e6 for r in rr if r.get("err") is not None]
            ver = [i.get("status") == "verified" for i in ii]
            dn = sorted({i.get("detector", "?") for i in ii})
            md.append(f'| {cfg} | {", ".join(dn)} | {t} | {len(rr)} | {sum(r["answered"] for r in rr)} | {sum(ver)} | '
                      f'{sum(r["correct"] for r in rr)} | {sum(v and r["correct"] for v, r in zip(ver, rr))} | '
                      f'{f(statistics.median(errs)) if errs else "–"} | {statistics.median([r["actions"] for r in rr]):.0f} |')
    st = {}
    for i in info.values():
        st[(i.get("cfg"), i.get("status") or ("error: " + str(i.get("agent_error", "?"))[:60]))] = \
            st.get((i.get("cfg"), i.get("status") or ("error: " + str(i.get("agent_error", "?"))[:60])), 0) + 1
    md.append("\nAgent status counts: " + ", ".join(f"{c} {s}: {n}" for (c, s), n in sorted(st.items(), key=str)))
eo = HERE / "engine/runs.jsonl"
if eo.exists():
    runs = [json.loads(l) for l in open(eo)]
    md.append("\n## ENGINE: our shipped policy end to end on the same seeds (the runs that produced the ENGINE frames)\n")
    md.append("| hunt | runs | correct | median err µm |")
    md.append("|---|---|---|---|")
    for t in TASKS:
        rr = [r for r in runs if r["hunt"] == t]
        errs = [r["err"] * 1e6 for r in rr if r.get("err") is not None]
        md.append(f'| {t} | {len(rr)} | {sum(r["correct"] for r in rr)} | {f(statistics.median(errs)) if errs else "–"} |')
(HERE / "tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
