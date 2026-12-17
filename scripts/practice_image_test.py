"""Test our image optimisation (v2.2) in practice runs. Never submits.

For each practice challenge (id ``try-hunt-*`` and title ``Practice (0 points)``, checked against the
track by `PracticeClient.verify_practice`): start (or resume) a run and, from the challenge's own start
state (misaligned column, out of focus, tilted stage, autos locked):

1. record the start controls, the schema (locked controls) and one frame at the start settings;
2. v2.2 at 2000x (charging guard, focus; stigmators skipped below 5000x);
3. v2.2 at 10,000x (focus, line-focus walk, stigmators);
4. verification at 10,000x (autoFocus / autoStig are locked, so no reference): focus at -25, -12, +12,
   +25 um around the result and the stigmators at +-0.03 on each axis; the result should be the best;
5. one 1024 x 768 frame at the result.

The run is left open: no submit, no give-up, no restart (the client refuses them). Outputs in
outputs/practice/<challenge>/ (images, result.json) and one summary line per run.

    PYTHONPATH=src python scripts/practice_image_test.py                 # the nine practice challenges
    PYTHONPATH=src python scripts/practice_image_test.py try-hunt-patch-etched
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sem_defect_hunt.image_control import quality  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.practice import PracticeBlocked, PracticeClient  # noqa: E402
from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: E402
from sem_defect_hunt.provider_baseline import sharpness_objective  # noqa: E402

OUT = ROOT / "outputs" / "practice"
OPTICS = ("focus", "stigX", "stigY", "brightness", "contrast")


def png(img: np.ndarray, path: Path) -> None:
    import matplotlib.pyplot as plt
    a = img.astype(float)
    lo, hi = np.percentile(a, (0.5, 99.5))
    if hi - lo < 64:  # (nearly) uniform, e.g. a saturated frame: absolute scale, so white stays white
        lo, hi = 0.0, 65535.0
    plt.imsave(path, np.clip((a - lo) / max(hi - lo, 1.0), 0, 1), cmap="gray", vmin=0, vmax=1)


def frame_stats(img: np.ndarray) -> dict:
    q = quality(img)
    return {"sharpness": float(sharpness_objective(img)), "median": float(q.median), "low_clip": float(q.low_clip),
            "high_clip": float(q.high_clip), "texture_ratio": float(q.texture_ratio),
            "direction_ratio": float(q.direction_ratio), "usable": bool(q.usable_exposure)}


def cost(live: LiveAlignmentSession) -> dict:
    c = live.cost
    return {"frames": c.frames, "writes": c.writes, "requests": c.requests, "sim_s": round(c.sim_s, 2),
            "wall_s": round(c.wall_s, 1)}


def align(live: LiveAlignmentSession, mag: float, remedy: str, fast_res: str, survey_mag: float = 500.0,
          **cal_kw) -> dict:
    live.set(mag=mag)
    live.reset_cost()
    t0 = time.time()
    cal = PreparedCalibrator(remedy=remedy, fast_res=fast_res, survey_mag=survey_mag, **cal_kw)
    err = ""
    try:
        cal.align_column(live)
    except Exception as exc:  # record and go on
        err = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    r = cal.last_result
    return {"mag": mag, "status": r.status if r else "error", "stigmation": r.stigmation if r else "",
            "error": err, "prep": r.prep if r else None, "line_foci": r.line_foci if r else None,
            "moved_um": r.moved_um if r else None, **cost(live), "elapsed_s": round(time.time() - t0, 1),
            "end": {k: float(live.get()[k]) for k in OPTICS}}


def verify(live: LiveAlignmentSession, fast_res: str) -> dict:
    """Frames around the result at 10,000x: is the result the best focus and stigmator setting?"""
    end = {k: float(live.get()[k]) for k in OPTICS}
    live.set(res=fast_res, dwell=3e-6)
    live.reset_cost()
    out = {"focus_um": {}, "stig": {}}
    for d in (0.0, -25.0, -12.0, 12.0, 25.0):
        live.set(focus=end["focus"] + d * 1e-6)
        out["focus_um"][d] = float(sharpness_objective(live.acquire()[0]))
    live.set(focus=end["focus"])
    for axis in ("stigX", "stigY"):
        for d in (-0.03, 0.03):
            live.set(**{axis: float(np.clip(end[axis] + d, -1, 1))})
            out["stig"][f"{axis}{d:+.2f}"] = float(sharpness_objective(live.acquire()[0]))
        live.set(**{axis: end[axis]})
    s0 = out["focus_um"][0.0]
    best_f = max(out["focus_um"], key=out["focus_um"].get)
    out.update(best_focus_offset_um=best_f, focus_gain=max(out["focus_um"].values()) / s0 if s0 else float("nan"),
               stig_gain=max(out["stig"].values()) / s0 if s0 else float("nan"), cost=cost(live))
    return out


def run_challenge(client: PracticeClient, cid: str) -> dict:
    d = OUT / cid
    d.mkdir(parents=True, exist_ok=True)
    detail = client.challenge(cid)
    remedy = "lowvac" if "coat" in (detail.get("locked") or []) else "coat"
    s = client.start(cid)
    live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
    rec: dict = {"challenge": cid, "title": detail.get("title"), "specimen": detail.get("specimen"),
                 "run": s.id, "remedy": remedy, "submitted": False}
    schema = live._call(s.schema)
    (d / "schema.json").write_text(json.dumps(schema, indent=1, default=str), encoding="utf-8")
    res_opts = next((c.get("options") or c.get("values") for c in schema.get("controls", [])
                     if c.get("key") == "res"), None)
    fast_res = "256x192" if not res_opts or "256x192" in res_opts else "512x384"
    rec["start_controls"] = live.get()
    rec["start_readouts"] = live._call(s.readouts)
    img, _ = live.acquire()
    rec["start_frame"] = frame_stats(img)
    np.save(d / "start.npy", img.astype(np.uint16))
    png(img, d / "start.png")
    for mag in (2000, 10000):
        rec[f"align_{mag}"] = a = align(live, mag, remedy, fast_res)
        img, _ = live.acquire()
        png(img, d / f"after_{mag}x.png")
        print(f"[{cid}] {mag}x: {a['status']} {a['stigmation']} | frames {a['frames']} writes {a['writes']} "
              f"requests {a['requests']} sim {a['sim_s']}s wall {a['wall_s']}s | prep "
              f"{[p.get('step') for p in (a['prep'] or [])]} | lf {(a['line_foci'] or {}).get('decision')} "
              f"{a['error'][:80]}", flush=True)
    rec["verify_10000"] = v = verify(live, fast_res)
    live.set(res="1024x768", dwell=1e-6)
    img, _ = live.acquire()
    rec["final_frame"] = frame_stats(img)
    np.save(d / "final_10000x.npy", img.astype(np.uint16))
    png(img, d / "final_10000x.png")
    rec["end_controls"] = live.get()
    rec["end_readouts"] = live._call(s.readouts)
    (d / "result.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    print(f"[{cid}] verify: best focus offset {v['best_focus_offset_um']:+.0f} um (gain {v['focus_gain']:.2f}), "
          f"stig gain {v['stig_gain']:.2f} | final frame sharpness {rec['final_frame']['sharpness']:.3g} "
          f"median {rec['final_frame']['median']:.2f} | run left open, not submitted", flush=True)
    return rec


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with PracticeClient() as client:
        practice = client.verify_practice()
        nine = [e["id"] for e in practice][:9]
        print("practice challenges:", [(e["id"], e["title"]) for e in practice], flush=True)
        if len(nine) != 9 or not all(cid.startswith("try-hunt-") for cid in nine):
            sys.exit("Expected nine practice challenges; stopping.")
        wanted = sys.argv[1:] or nine
        bad = [cid for cid in wanted if cid not in nine]
        if bad:
            sys.exit(f"Not among the nine practice challenges: {bad}; stopping.")
        runs = [(x.id, x.challenge) for x in client.sessions() if x.challenge is not None]
        print("open runs before:", runs, flush=True)
        if any(not str(ch if isinstance(ch, str) else (ch or {}).get("id", "")).startswith("try-hunt-")
               for _, ch in runs):
            sys.exit("A non-practice run is open; not touching anything.")
        for cid in wanted:
            try:
                run_challenge(client, cid)
            except PracticeBlocked as exc:
                print(f"[{cid}] blocked by the guard: {exc}", flush=True)
                raise
            except Exception as exc:  # e.g. the server refuses a second open run
                print(f"[{cid}] stopped: {type(exc).__name__}: {exc}", flush=True)
                traceback.print_exc()
                break


if __name__ == "__main__":
    main()
