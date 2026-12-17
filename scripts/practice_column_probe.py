"""Column preparation in a practice run (never submits): gun alignment, current, a look at the specimen,
then v2.2 at 2000x and 10,000x.

The practice runs start with a misaligned column: on try-hunt-track-short the gun transmission was 0.036
and the probe current 1.2 pA (6 kV, spot 7), and every frame was noise. autoSource is locked. This script
resumes (or starts) the run of one practice challenge and:

1. aligns the gun on the `gunTransmission` read-out (no images): for gtX, gtY, gsX, gsY in turn, three
   settings and the vertex of a parabola in log(transmission) (exact for a Gaussian), two rounds;
2. records the probe current against spot (3, 5, 7) and keeps the challenge's spot unless it is
   current-starved;
3. resets the beam shift (`beamShiftReset`), puts focus at the stage WD prior (WD - 90 um, sandbox) and
   takes 1024 x 768 frames at 200x and 1000x at the start stage position and at the stage centre;
4. runs v2.2 at 2000x and 10,000x with the verification of scripts/practice_image_test.py.

    PYTHONPATH=src python scripts/practice_column_probe.py try-hunt-track-short
    PYTHONPATH=src python scripts/practice_column_probe.py try-hunt-track-short --skip-look --survey-mag 200 --tag s200

Gun alignment is skipped when the transmission is already >= 0.95.

Outputs in outputs/practice/<challenge>/column<_tag>/. Never submits. By default the run is left open;
--restart starts a new run first and --give-up ends the run afterwards (frees the session slot).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from practice_align_trace import contact_sheet  # noqa: E402
from practice_focus_probe import record_focus_probe  # noqa: E402
from practice_image_test import align, frame_stats, png, verify  # noqa: E402

from sem_defect_hunt.live_adapter import LiveAlignmentSession  # noqa: E402
from sem_defect_hunt.practice import PracticeBlocked, PracticeClient  # noqa: E402
from sem_defect_hunt.specimen_prep import align_gun as align_gun_once  # noqa: E402
from sem_defect_hunt.specimen_prep import charging_guard  # noqa: E402

OUT = ROOT / "outputs" / "practice"
GUN = ("gtX", "gtY", "gsX", "gsY")


def transmission(live: LiveAlignmentSession) -> float:
    return float(live._call(live.session.readouts)["gunTransmission"])


def align_gun(live: LiveAlignmentSession, log: list, rounds=((0.3,), (0.1,))) -> float:
    """Coordinate search on the transmission read-out: log-parabola through x - h, x, x + h per axis."""
    t_best = transmission(live)
    log.append({"step": "start", "T": t_best, **{k: float(live.get()[k]) for k in GUN}})
    for (h,) in rounds:
        for key in GUN:
            x0 = float(live.get()[key])
            pts = {x0: t_best}
            for x in (x0 - h, x0 + h):
                x = float(np.clip(x, -1, 1))
                live.set(**{key: x})
                pts[x] = transmission(live)
            xs = sorted(pts)
            ys = [np.log(max(pts[x], 1e-9)) for x in xs]
            a, b, c = xs
            ya, yb, yc = ys
            den = (b - a) * (yb - yc) - (b - c) * (yb - ya)
            cand = max(pts, key=pts.get)
            if den != 0 and len(set(xs)) == 3:
                v = b - 0.5 * ((b - a) ** 2 * (yb - yc) - (b - c) ** 2 * (yb - ya)) / den
                if np.isfinite(v):
                    v = float(np.clip(v, -1, 1))
                    live.set(**{key: v})
                    pts[v] = transmission(live)
                    cand = max(pts, key=pts.get)
            live.set(**{key: cand})
            t_best = pts[cand]
            log.append({"step": f"{key} h={h}", "T": t_best, "points": {round(k, 4): v for k, v in sorted(pts.items())},
                        key: cand})
    return t_best


def frame(live, path: Path, res="1024x768", dwell=1e-6) -> dict:
    live.set(res=res, dwell=dwell)
    img, ro = live.acquire()
    np.save(path.with_suffix(".npy"), img.astype(np.uint16))
    png(img, path.with_suffix(".png"))
    return {**frame_stats(img), "mag": float(ro.get("mag", np.nan)), "probeCurrent": ro.get("probeCurrent")}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("challenge")
    ap.add_argument("--skip-look", action="store_true")
    ap.add_argument("--survey-mag", type=float, default=500.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip-spot", action="store_true", help="skip the current-vs-spot read-outs")
    ap.add_argument("--quick-look", action="store_true",
                    help="only a 200x frame at the start position (instead of 200x / 1000x at start and centre)")
    ap.add_argument("--gun-rounds", type=int, default=1, help="1: specimen_prep.align_gun (about 12 writes)")
    ap.add_argument("--record", action="store_true", help="save every alignment frame and a contact sheet")
    ap.add_argument("--restart", action="store_true", help="restart the practice challenge (a new run) first")
    ap.add_argument("--give-up", action="store_true",
                    help="give up this run at the end (frees the session slot; only with the user's approval)")
    ap.add_argument("--look-mags", default="200,1000",
                    help="magnifications of the look frames at the start position and the stage centre")
    ap.add_argument("--aperture", action="store_true", help="v2.2 with aperture alignment (aperture=True)")
    ap.add_argument("--extra-edge", action="store_true",
                    help="after verification: one more v2.2 pass at 2000x with metric='edge' (if budget is left)")
    ap.add_argument("--focus-probe", action="store_true",
                    help="before v2.2: charging guard, then a 2000x focus series and aperture wobble (raw frames)")
    args = ap.parse_args()
    cid = args.challenge
    d = OUT / cid / ("column" + (f"_{args.tag}" if args.tag else ""))
    d.mkdir(parents=True, exist_ok=True)
    rec: dict = {"challenge": cid, "submitted": False}
    with PracticeClient() as client:
        if cid not in [e["id"] for e in client.verify_practice()]:
            sys.exit(f"{cid} is not a practice challenge; stopping.")
        detail = client.challenge(cid)
        remedy = "lowvac" if "coat" in (detail.get("locked") or []) else "coat"
        rec.update({k: detail.get(k) for k in ("title", "brief", "specimen", "locked", "answer", "answer_format", "budget")})
        if args.restart:
            try:
                s = client.restart_practice(cid)
            except PracticeBlocked as exc:  # restarted, but an unexpected reply: resume the new run
                print(f"[{cid}] restart reply not recognised ({exc}); resuming", flush=True)
                client.verify_practice()
                s = client.start(cid)
            rec["restarted"] = True
        else:
            s = client.start(cid)  # resumes the open run
        try:
            live = LiveAlignmentSession(s, settle_frames=0.0, margin_s=0.05)
            ro = live._call(s.readouts)
            rec["before"] = {k: ro.get(k) for k in ("gunTransmission", "probeCurrent", "emission", "spot", "hv", "stage", "t")}
            rec["controls_before"] = live.get()
            rec["checkpoints"] = []

            def checkpoint(label: str) -> None:
                run = dict(live._call(s.state).get("run") or {})
                ro_ = live._call(s.readouts)
                c_ = live.get()
                row = {"label": label, "time_used": round(float(run.get("time_used", -1)), 1),
                       "actions_used": run.get("actions_used"), "T": round(float(ro_["gunTransmission"]), 4),
                       "pA": round(float(ro_["probeCurrent"]) * 1e12, 2), "t_sim": ro_.get("t"),
                       **{k: round(float(c_[k]), 4) for k in GUN}}
                rec["checkpoints"].append(row)
                print(f"[{cid}] checkpoint {json.dumps(row)}", flush=True)

            checkpoint("resume")
            if not (d / "start.png").exists():
                rec["start_frame"] = frame(live, d / "start", res=str(rec["controls_before"].get("res", "512x384")))
            t0 = time.time()
            live.reset_cost()
            gun_log: list = []
            if rec["before"]["gunTransmission"] >= 0.95:
                rec["gun_T"] = rec["before"]["gunTransmission"]
            elif args.gun_rounds == 1:
                g = align_gun_once(live)
                gun_log.append(g)
                rec["gun_T"] = g["T"]
            else:
                rec["gun_T"] = align_gun(live, gun_log)
            rec["gun_log"], rec["gun_cost"] = gun_log, {"writes": live.cost.writes, "requests": live.cost.requests,
                                                        "wall_s": round(time.time() - t0, 1)}
            print(f"[{cid}] gun transmission {rec['before']['gunTransmission']:.3f} -> {rec['gun_T']:.3f} "
                  f"({live.cost.writes} writes, {live.cost.requests} requests)", flush=True)
            checkpoint("gun aligned")
            spot0 = int(live.get()["spot"])
            rec["current_vs_spot"] = {}
            for sp in (() if args.skip_spot else (3, 5, 7)):
                live.set(spot=sp)
                rec["current_vs_spot"][sp] = float(live._call(s.readouts)["probeCurrent"])
            if not args.skip_spot:
                live.set(spot=spot0)
                print(f"[{cid}] probe current vs spot {rec['current_vs_spot']} (kept spot {spot0})", flush=True)
            live._call(s.act, "beamShiftReset")
            wd = float(live._call(s.readouts)["stage"]["wd"])
            live.set(focus=wd - 90e-6)
            st0 = {k: float(live.get()[k]) for k in ("stageX", "stageY")}
            rec["look"] = {}
            looks = (() if args.skip_look else (("start", st0),) if args.quick_look
                     else (("start", st0), ("centre", {"stageX": 0.0, "stageY": 0.0})))
            mag0 = float(live.get()["mag"])
            rec["after_gun_frame"] = f = frame(live, d / "after_gun")
            print(f"[{cid}] after gun at {mag0:.0f}x: sharpness {f['sharpness']:.3g} median {f['median']:.2f} "
                  f"texture {f['texture_ratio']:.2f} current {f['probeCurrent']}", flush=True)
            for where, pos in looks:
                live.set(**pos)
                for mag in ((200,) if args.quick_look else tuple(int(m) for m in args.look_mags.split(","))):
                    live.set(mag=mag)
                    rec["look"][f"{where}_{mag}x"] = f = frame(live, d / f"look_{where}_{mag}x")
                    print(f"[{cid}] look {where} {mag}x: sharpness {f['sharpness']:.3g} median {f['median']:.2f} "
                          f"texture {f['texture_ratio']:.2f} current {f['probeCurrent']}", flush=True)
            live.set(**st0)  # align where the challenge put us (the hunt flow decides where to go)
            if args.focus_probe:
                from sem_defect_hunt.specimen_prep import PrepLog
                plog = PrepLog()
                live.set(mag=2000, res="256x192", dwell=3e-6)
                try:  # a probe failure must not cost the v2.2 test
                    rec["probe_guard"] = charging_guard(live, remedy=remedy, log=plog)
                    rec["probe_guard_log"] = plog.steps
                    rec["focus_probe"] = record_focus_probe(live, d / "focus_probe_2000x", 2000.0, wd)
                    print(f"[{cid}] focus probe done (guard: {rec['probe_guard']})", flush=True)
                except Exception as exc:
                    rec["focus_probe_error"] = f"{type(exc).__name__}: {exc}"
                    print(f"[{cid}] focus probe failed: {rec['focus_probe_error']}", flush=True)
                checkpoint("focus probe")
            rec["gun_events"] = []

            def gun_guarded():
                """Outside v2.2 (verification, record frames): re-align the gun when a frame shows T < 0.9."""
                inner = live.acquire

                def acq():
                    img, ro_ = inner()
                    t = ro_.get("gunTransmission")
                    if t is not None and float(t) < 0.9:
                        g = align_gun_once(live)
                        rec["gun_events"].append({"T_before": float(t), "T_after": g["T"], "writes": g["writes"],
                                                  **{k: g.get(k) for k in GUN}})
                        print(f"[{cid}] gun re-aligned outside v2.2: T {float(t):.4f} -> {g['T']:.3f}", flush=True)
                        img, ro_ = inner()
                    return img, ro_
                return inner, acq

            for mag in (2000, 10000):
                frames_rec: list = []
                frames_meta: list = []
                inner_acq, inner_set = live.acquire, live.set
                if args.record:
                    (d / f"frames_{mag}x").mkdir(exist_ok=True)
                    last: dict = {}  # last value written for each control (no extra request)

                    def rec_set(inner_set=inner_set, last=last, **c):
                        last.update(c)
                        return inner_set(**c)

                    def rec_acq(inner_acq=inner_acq, frames_rec=frames_rec, frames_meta=frames_meta, mag=mag,
                                last=last):
                        img, ro_ = inner_acq()
                        i = len(frames_rec) + 1
                        png(img, d / f"frames_{mag}x" / f"{i:03d}.png")
                        frames_rec.append({"i": i, "img": np.asarray(img), "mag": float(ro_.get("mag", mag)),
                                           "focus": float(ro_.get("focus", np.nan)), "wd": wd,
                                           "T": float(ro_.get("gunTransmission", np.nan))})
                        a_ = np.asarray(img, dtype=float) / 65535.0
                        frames_meta.append({"i": i, "t": ro_.get("t"), "T": ro_.get("gunTransmission"),
                                            "median": float(np.median(a_)), "black": float(np.mean(a_ <= 0.002)),
                                            "white": float(np.mean(a_ >= 0.998)), "charging": ro_.get("charging"),
                                            "set": {k: v for k, v in last.items()}})
                        return img, ro_
                    live.acquire, live.set = rec_acq, rec_set
                try:
                    rec[f"align_{mag}"] = a = align(live, mag, remedy, "256x192", survey_mag=args.survey_mag,
                                                    **({"aperture": True} if args.aperture else {}))
                finally:
                    live.acquire, live.set = inner_acq, inner_set
                if frames_rec:
                    contact_sheet(frames_rec, d / f"contact_{mag}x.png")
                    (d / f"frames_{mag}x" / "frames.json").write_text(json.dumps(frames_meta, indent=0, default=str),
                                                                       encoding="utf-8")
                rec[f"after_{mag}x"] = frame(live, d / f"after_{mag}x", res="512x384")
                print(f"[{cid}] {mag}x: {a['status']} {a['stigmation']} | frames {a['frames']} writes {a['writes']} "
                      f"requests {a['requests']} sim {a['sim_s']}s wall {a['wall_s']}s | prep "
                      f"{[p.get('step') for p in (a['prep'] or [])]} | lf {(a['line_foci'] or {}).get('decision')}",
                      flush=True)
                for p_ in a["prep"] or []:
                    if p_.get("trigger"):
                        print(f"[{cid}] {mag}x gun watchdog: {p_['trigger']} -> T {p_.get('T')}", flush=True)
                checkpoint(f"after {mag}x")
            inner_acq, guarded = gun_guarded()
            live.acquire = guarded
            try:
                rec["verify_10000"] = v = verify(live, "256x192")
                rec["final"] = frame(live, d / "final_10000x")
            finally:
                live.acquire = inner_acq
            rec["controls_after"] = live.get()
            checkpoint("end")
            last = rec["checkpoints"][-1]
            if args.extra_edge and (last["actions_used"] or 0) < 320 and last["time_used"] < 900:
                frames_rec = []
                inner_acq = live.acquire
                (d / "frames_2000x_edge").mkdir(exist_ok=True)

                def rec_edge(inner_acq=inner_acq, frames_rec=frames_rec):
                    img, ro_ = inner_acq()
                    i = len(frames_rec) + 1
                    png(img, d / "frames_2000x_edge" / f"{i:03d}.png")
                    frames_rec.append({"i": i, "img": np.asarray(img), "mag": float(ro_.get("mag", 2000)),
                                       "focus": float(ro_.get("focus", np.nan)), "wd": wd,
                                       "T": float(ro_.get("gunTransmission", np.nan))})
                    return img, ro_
                live.acquire = rec_edge
                try:
                    rec["align_2000_edge"] = a = align(live, 2000, remedy, "256x192", survey_mag=args.survey_mag,
                                                       metric="edge")
                finally:
                    live.acquire = inner_acq
                    (d / "result.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
                if frames_rec:
                    contact_sheet(frames_rec, d / "contact_2000x_edge.png")
                rec["after_2000x_edge"] = frame(live, d / "after_2000x_edge", res="512x384")
                print(f"[{cid}] 2000x edge metric: {a['status']} | frames {a['frames']} writes {a['writes']} "
                      f"wall {a['wall_s']}s | end focus {(a['end']['focus'] - wd) * 1e6:+.0f} um from WD", flush=True)
                checkpoint("after 2000x edge")
                (d / "result.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
            (d / "result.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
            print(f"[{cid}] verify: best focus offset {v['best_focus_offset_um']:+.0f} um (gain {v['focus_gain']:.2f}), "
                  f"stig gain {v['stig_gain']:.2f} | run left open, not submitted", flush=True)

        except Exception as exc:  # record, free the slot, then re-raise
            rec["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if args.give_up:  # approved: free the session slot (0 points; no attempt used)
                try:
                    rec["give_up"] = client.give_up_practice(cid)
                    print(f"[{cid}] given up (slot freed)", flush=True)
                except Exception as exc:
                    rec["give_up_error"] = f"{type(exc).__name__}: {exc}"
                    print(f"[{cid}] give-up failed: {rec['give_up_error']}", flush=True)
            (d / "result.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")

if __name__ == "__main__":
    main()
