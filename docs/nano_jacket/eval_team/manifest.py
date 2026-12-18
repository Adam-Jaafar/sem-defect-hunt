"""Frame manifest for the offline localisation benchmark (read only on results/practice).

For every live practice run of a locate hunt whose specimen sample has at least one CORRECT run, list the frames
taken after levelling (survey, zoom, verify, focus, stig, drift frames) with: stage position, magnification, pixel
size, the drift reading at the start of the frame (d0 = reading of the previous frame, as nj_fsm uses it), the run's
drift direction n (nj_fsm's estimate, from its policy log), and where the reference target appears in the frame.

Reference = mean answer of the correct runs of the same sample (sample = md5 of frame 001, as in
gpu_test/practice_samples.py). The apparent position in a frame is ref + d0 * n (drift convention apparent = true + d n).
Writes manifest.json beside this script.
"""
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

HOME = Path.home()
R = HOME / "nano_jacket/results/practice"
OUT = Path(__file__).resolve().parent
TOL_UM = {"hunt-track-short": 0.6, "hunt-track-crack": 0.6, "hunt-pad-crack": 1.5, "hunt-patch-etched": 3.0,
          "hunt-particle-find": 2.0}
KEEP = {"survey", "zoom", "verify", "focus", "stig", "drift_seed", "drift_ref", "stig_probe"}
TARGET_PHASES = {"zoom", "verify"}          # stig_probe frames are shifted on purpose (stigmator offsets): left out


def task_of(name: str) -> str | None:
    t = "hunt-" + name.split("_try-hunt-")[1].rsplit("_", 1)[0].replace("_bak", "")
    return t if t in TOL_UM else None


runs = []
for d in sorted(R.iterdir()):
    if "_try-hunt-" not in d.name:
        continue
    task = task_of(d.name)
    fr = sorted((d / "frames").glob("001_*")) if (d / "frames").exists() else []
    if task is None or not fr or not (d / "rehearsal.json").exists():
        continue
    reh = json.loads((d / "rehearsal.json").read_text())
    sub = reh.get("submission") or {}
    resp = sub.get("response") or {}
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    n = None
    for e in reh.get("policy_log") or []:
        if isinstance(e, dict) and e.get("direction"):
            n = [float(v) for v in e["direction"]]
    runs.append(dict(run=d.name, task=task, sample=hashlib.md5(fr[0].read_bytes()).hexdigest()[:8],
                     correct=bool(resp.get("correct")), reason=resp.get("reason"),
                     answer=[sub["answer"]["x"] * 1e6, sub["answer"]["y"] * 1e6] if sub.get("answer") else None,
                     n=n, params=cfg.get("params", {}), policy=cfg.get("policy"), log=reh.get("log") or []))

refs = defaultdict(list)
for r in runs:
    if r["correct"] and r["answer"]:
        refs[(r["task"], r["sample"])].append(r["answer"])
ref = {}
for k, v in refs.items():
    mx, my = sum(a[0] for a in v) / len(v), sum(a[1] for a in v) / len(v)
    ref[k] = dict(xy=[mx, my], n_correct=len(v), spread_um=max(math.hypot(a[0] - mx, a[1] - my) for a in v))

frames, run_rows = [], []
for r in runs:
    k = (r["task"], r["sample"])
    if k not in ref:
        continue
    rx, ry = ref[k]["xy"]
    run_rows.append({q: r[q] for q in ("run", "task", "sample", "correct", "reason", "answer", "n", "policy")}
                    | {"ref_um": [rx, ry], "ref_n_correct": ref[k]["n_correct"], "ref_spread_um": ref[k]["spread_um"],
                       "params": r["params"]})
    prev_d = 0.0
    for e in r["log"]:
        if e.get("kind") != "frame":
            continue
        d_end = float(e.get("drift_m") or 0.0) * 1e6
        d0, prev_d = prev_d, d_end
        if e.get("phase") not in KEEP or not e.get("stage_um") or not e.get("mag"):
            continue
        mag = float(e["mag"])
        pix_um = 0.127 / mag / 1024 * 1e6
        sx, sy = (float(v) for v in e["stage_um"])
        nx, ny = r["n"] or (0.0, 0.0)
        ax, ay = rx + d0 * nx, ry + d0 * ny            # apparent target position in this frame
        u, v = 511.5 - (ax - sx) / pix_um, 383.5 - (ay - sy) / pix_um
        inside = 0.02 * 1024 <= u <= 0.98 * 1024 - 1 and 0.02 * 768 <= v <= 0.98 * 768 - 1
        cat = None
        if e["phase"] in TARGET_PHASES and inside:
            cat = "target"
        elif e["phase"] == "survey":
            cat = "survey_with" if inside else "survey_without"
        frames.append(dict(md5=hashlib.md5(Path(str(R / r["run"] / "frames" / e["file"])).read_bytes()).hexdigest(), run=r["run"], task=r["task"], sample=r["sample"], file=str(R / r["run"] / "frames" / e["file"]),
                           phase=e["phase"], mag=mag, pix_um=pix_um, stage_um=[sx, sy], d0_um=d0, n=r["n"],
                           ref_um=[rx, ry], app_um=[ax, ay], target_px=[u, v], inside=inside, cat=cat,
                           tol_um=TOL_UM[r["task"]]))

json.dump(dict(runs=run_rows, frames=frames), open(OUT / "manifest.json", "w"), indent=1)
by = defaultdict(lambda: defaultdict(int))
for f in frames:
    by[f["task"]][f["cat"]] += 1
for t, c in sorted(by.items()):
    print(t, dict(c), "runs", sum(1 for r in run_rows if r["task"] == t))
for r in run_rows:
    print(r["run"][:15], r["task"], r["sample"], r["correct"], "n" if r["n"] else "-", "ref spread %.2f um (%d correct)"
          % (r["ref_spread_um"], r["ref_n_correct"]))
