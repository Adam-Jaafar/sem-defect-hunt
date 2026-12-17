"""Validate the alignment controllers on the live virtual SEM (unscored sandbox only).

For each specimen:
  1. Reference: the sandbox's own autoCB -> (autoFocus -> autoStig) x2 -> autoFocus.
     These procedures are locked in scored runs but available in the sandbox.
  2. Independent check of the reference: high-SNR sweeps of focus, stigX and stigY
     (256 x 192, 4 us dwell) around it; the fitted peaks are a second reference.
  3. Freshness test: does a frame taken one frame time after a focus step show it?
  4. Paired trials: the same perturbed start (focus, stigmators, brightness,
     contrast) is given to the provider ColumnCalibrator, v1 optimize_sem and v2
     DirectionalSplitCalibrator, in random order (also v2.1 "v21" and v2.2 "v22"). Each run is costed in frames,
     writes, requests, instrument time and wall time. Its end state is compared
     with the reference, and an optical-quality frame is taken at the end focus and
     stigmators with the reference brightness/contrast (not counted as cost).

    python scripts/sandbox_validate_alignment.py --specimens cpu resist --trials 5

Writes outputs/sandbox/validation/<tag>/trials.csv (one row per method run, written
as it completes), reference_<specimen>.json and example PNGs. Uses SandboxClient,
which blocks challenge endpoints, submit and give-up. Closes its session at the end.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sem_defect_hunt.coarse_to_fine_alignment import CoarseToFineCalibrator  # noqa: E402
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator  # noqa: E402
from sem_defect_hunt.image_control import Settings, optimize_sem, quality  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession, capture_from_session  # noqa: E402
from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: E402
from sem_defect_hunt.provider_baseline import ColumnCalibrator  # noqa: E402
from sem_defect_hunt.sandbox import SandboxClient  # noqa: E402

OPTICS = ("focus", "stigX", "stigY", "brightness", "contrast")
FAST = {"res": "256x192", "dwell": 1e-6}
CHECK = {"res": "256x192", "dwell": 4e-6}


def sharp(img: np.ndarray) -> float:
    return float(quality(img).tenengrad)


def png(img: np.ndarray, path: Path) -> None:
    a = img.astype(float)
    lo, hi = np.percentile(a, (0.5, 99.5))
    Image.fromarray(np.clip((a - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)).save(path)


def optics(live: LiveAlignmentSession) -> dict:
    c = live.get()
    return {k: float(c[k]) for k in OPTICS}


def run_auto(live: LiveAlignmentSession, name: str) -> dict:
    """Press an automatic procedure and wait until the controls stop changing."""
    live._call(live.session.act, name)
    trace = []
    for _ in range(60):
        w = live.wait(0.5)
        trace.append(tuple(round(float(w["controls"][k]), 10) for k in OPTICS))
        if len(trace) >= 3 and trace[-1] == trace[-2] == trace[-3]:
            break
    return {"name": name, "waits": len(trace), "result": dict(zip(OPTICS, trace[-1]))}


def peak(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Vertex of a parabola through log(sharpness) at the best point and its neighbours; also FWHM-like width."""
    x, y = np.asarray(xs), np.log(np.maximum(np.asarray(ys, float), 1e-12))
    k = int(np.argmax(y))
    if not np.all(np.isfinite(y)) or np.ptp(y) == 0:
        return float(x[k]), float("nan")
    lo, hi = max(k - 2, 0), min(k + 3, len(x))
    if hi - lo < 3:
        return float(x[k]), float("nan")
    c2, c1, _ = np.polyfit(x[lo:hi], y[lo:hi], 2)
    if not np.isfinite(c2) or c2 >= 0:
        return float(x[k]), float("nan")
    v = float(np.clip(-c1 / (2 * c2), x[lo], x[hi - 1]))
    return v, float(2 * np.sqrt(np.log(2) / -c2))


def sweep(live: LiveAlignmentSession, base: dict, key: str, offsets: np.ndarray) -> dict:
    ys = []
    for o in offsets:
        live.set(**{key: float(np.clip(base[key] + o, -1, 1) if key != "focus" else base[key] + o)})
        ys.append(sharp(live.acquire()[0]))
    live.set(**{key: base[key]})
    v, width = peak(list(offsets), ys)
    return {"key": key, "offsets": [float(o) for o in offsets], "sharp": ys, "peak_offset": v, "width": width}


def reference(live: LiveAlignmentSession, out: Path, name: str) -> dict:
    ref: dict = {"autos": []}
    for a in ("autoCB", "autoFocus", "autoStig", "autoFocus", "autoStig", "autoFocus"):
        ref["autos"].append(run_auto(live, a))
    ref["auto"] = optics(live)
    focus_runs = [a["result"]["focus"] for a in ref["autos"] if a["name"] == "autoFocus"]
    stig_runs = [(a["result"]["stigX"], a["result"]["stigY"]) for a in ref["autos"] if a["name"] == "autoStig"]
    ref["auto_focus_last_change_um"] = abs(focus_runs[-1] - focus_runs[-2]) * 1e6
    ref["auto_stig_last_change"] = float(np.hypot(*np.subtract(stig_runs[-1], stig_runs[-2])))

    # Independent check with high-SNR sweeps around the auto reference.
    base = dict(ref["auto"])
    live.set(**CHECK)
    img = live.acquire()[0]
    png(img, out / f"reference_{name}.png")
    q = quality(img)
    ref["field"] = {"texture_ratio": q.texture_ratio, "direction_ratio": q.direction_ratio,
                    "median": q.median, "p01": q.p01, "p99": q.p99}
    coarse = sweep(live, base, "focus", np.arange(-400e-6, 401e-6, 50e-6))
    fine_c = coarse["peak_offset"] if np.isfinite(coarse["peak_offset"]) else 0.0
    fine = sweep(live, base, "focus", fine_c + np.arange(-60e-6, 61e-6, 15e-6))
    focus_sweep = base["focus"] + fine["peak_offset"]
    live.set(focus=focus_sweep)
    sx = sweep(live, {**base, "focus": focus_sweep}, "stigX", np.arange(-0.3, 0.301, 0.075))
    sy = sweep(live, {**base, "focus": focus_sweep}, "stigY", np.arange(-0.3, 0.301, 0.075))
    ref["sweeps"] = [coarse, fine, sx, sy]
    ref["sweep"] = {"focus": focus_sweep, "stigX": base["stigX"] + sx["peak_offset"],
                    "stigY": base["stigY"] + sy["peak_offset"]}
    ref["sweep_minus_auto"] = {"focus_um": (focus_sweep - base["focus"]) * 1e6,
                               "stigX": sx["peak_offset"], "stigY": sy["peak_offset"]}
    ref["focus_curve_width_um"] = coarse["width"] * 1e6

    # Optical-quality reference at the auto settings (two frames, for noise).
    live.set(**base)
    ref["check_sharp_ref"] = [sharp(live.acquire()[0]) for _ in range(2)]
    return ref


def freshness(live: LiveAlignmentSession, base: dict, step_m: float) -> dict:
    """Successive frames after a focus step, each taken one frame time (+0.05 s) after the last."""
    live.set(**FAST, **base)
    live.acquire()
    old_settle, old_margin = live.settle_frames, live.margin_s
    live.settle_frames, live.margin_s = 0.0, 0.05
    try:
        at_ref = [sharp(live.acquire()[0]) for _ in range(2)]
        live.set(focus=base["focus"] + step_m)
        after = []
        for _ in range(4):
            n = live.acquire()[0]
            after.append({"sharp": sharp(n), "bands": [sharp(n[r:r + 48]) for r in range(0, n.shape[0], 48)]})
        live.set(focus=base["focus"])
        back = [sharp(live.acquire()[0]) for _ in range(3)]
    finally:
        live.settle_frames, live.margin_s = old_settle, old_margin
    return {"step_um": step_m * 1e6, "at_ref": at_ref, "after_step": after, "back": back}


def run_method(method: str, live: LiveAlignmentSession, start: dict,
               log_path: Path | None = None) -> tuple[str, str, float]:
    """Run one controller from `start`; returns (status, stigmator mode, texture ratio of its first frame)."""
    init = {k: start[k] for k in OPTICS}
    if method in ("v21", "v21_np"):
        # v2.1 reads the magnification and the stage WD (focus prior) from the read-outs.
        stage = live._call(live.session.readouts).get("stage")
        cal = CoarseToFineCalibrator(use_wd_prior=method == "v21")
        try:
            cal.align_column(live, init_readouts={**init, "mag": float(live.get()["mag"]), "stage": stage})
        finally:
            if log_path is not None:
                log_path.write_text(json.dumps(cal.last_log, indent=0), encoding="utf-8")
        r = cal.last_result
        return r.status, r.stigmation, r.trace[0].quality.texture_ratio
    if method in ("v22", "v22_nolfa", "v22_walk", "v22_probe", "v221", "v221_d10", "v221_d30"):
        # v2.2 reads everything from the live session (it may coat, moves the stage and returns it).
        # "v22" / "v22_walk": v2.2 as validated in v22w_10k_far (walk, no streak gate, no remedy retry);
        # "v22_probe": the line-focus probe (v22_10k_far); "v221": the current defaults (v2.2.1: streak
        # gate and remedy retry on).
        # "v221_d10" / "v221_d30": v2.2.1 with a 10 / 30 us fast-scan dwell (low-signal test).
        v221 = method.startswith("v221")
        cal = PreparedCalibrator(line_focus=method != "v22_nolfa",
                                 lfa_method="probe" if method == "v22_probe" else "walk",
                                 streak_gate=v221, retry_remedy=v221,
                                 fast_dwell_s={"v221_d10": 10e-6, "v221_d30": 30e-6}.get(method, 3e-6))
        try:
            cal.align_column(live)
        finally:
            if log_path is not None:
                r = cal.last_result
                log_path.write_text(json.dumps({"prep": r.prep if r else None, "line_foci": r.line_foci if r else None,
                                                "moved_um": r.moved_um if r else None, "trace": r.log if r else None},
                                               indent=0, default=str), encoding="utf-8")
        r = cal.last_result
        return r.status, r.stigmation, r.focus_stage.trace[0].quality.texture_ratio if r.focus_stage else float("nan")
    if method == "provider":
        ColumnCalibrator().align_column(live, init_readouts=dict(init))
        return "n/a", "n/a", float("nan")
    if method == "v1":
        s0 = Settings(start["focus"], start["brightness"], start["contrast"], start["stigX"], start["stigY"])
        r = optimize_sem(capture_from_session(live), s0)
        return r.status, r.stigmation, r.trace[0].quality.texture_ratio
    # "v2" uses the shipped defaults (1 us dwell); "v2_d3" only changes the scan dwell to 3 us.
    cal = DirectionalSplitCalibrator(fast_dwell_s=3e-6) if method == "v2_d3" else DirectionalSplitCalibrator()
    cal.align_column(live, init_readouts=dict(init))
    r = cal.last_result
    return r.status, r.stigmation, r.trace[0].quality.texture_ratio


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specimens", nargs="+", default=["cpu", "resist", "mems", "asic"])
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--mag", type=float, default=2000)
    ap.add_argument("--settle", type=float, default=0.0,
                    help="extra frame times after a write (pilot: frames were fresh after one frame time)")
    ap.add_argument("--margin", type=float, default=0.05, help="extra instrument time per acquire [s]")
    ap.add_argument("--methods", nargs="+", default=["provider", "v1", "v2"])
    ap.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--skip-sweeps", action="store_true")
    ap.add_argument("--defocus-um", nargs=2, type=float, default=[100, 300], help="start defocus range (random sign)")
    ap.add_argument("--stig-range", nargs=2, type=float, default=[0.1, 0.3], help="start stigmator error range")
    ap.add_argument("--draw-as", type=int, default=0, metavar="N",
                    help="draw the method order as if there were N methods (N >= number of methods), so a "
                         "run with fewer methods gets the same starts as an earlier run with N methods")
    ap.add_argument("--column", nargs="*", default=[], metavar="KEY=VALUE",
                    help="column settings for the methods (e.g. detector=bse hv=4000 spot=6), applied after the "
                         "reference; the optical-quality frame goes back to the reference column")
    ap.add_argument("--coat", nargs="*", default=[], metavar="SPECIMEN",
                    help="Au-coat these specimens before the reference, so every method sees the same coated "
                         "specimen (the start draws depend on the specimen order only)")
    args = ap.parse_args()
    column = {}
    for kv in args.column:
        key, val = kv.split("=", 1)
        try:
            column[key] = int(val) if val.lstrip("-").isdigit() else float(val)
        except ValueError:
            column[key] = val

    out = ROOT / "outputs" / "sandbox" / "validation" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1), encoding="utf-8")
    csv_path = out / "trials.csv"
    writer = None
    fh = csv_path.open("a", newline="", encoding="utf-8")

    with SandboxClient() as client:
        for wait_round in range(41):  # never touch another client's sandbox; wait for the slot instead
            if not client.sandbox_sessions():
                break
            if wait_round == 40:
                sys.exit("A sandbox session stayed open for 20 min; not touching it.")
            print("sandbox slot in use by another client; waiting 30 s", flush=True)
            time.sleep(30)
        for si, name in enumerate(args.specimens):
            for wait_round in range(40):  # the slot may be taken briefly (one sandbox per operator)
                try:
                    s = client.session(name, args.seed)
                    break
                except Exception as exc:
                    if getattr(exc, "status", None) != 429 or wait_round == 39:
                        raise
                    print(f"[{name}] sandbox slot busy (429); retrying in 30 s", flush=True)
                    time.sleep(30)
            live = LiveAlignmentSession(s, settle_frames=args.settle, margin_s=args.margin)
            try:
                live.set(mag=args.mag, res="1024x768", dwell=1e-6, fastMove=False, detector="etd")
                live.acquire()
                coat_t = None
                if name in args.coat:
                    from sem_defect_hunt.specimen_prep import coat
                    coat_t = coat(live)
                    live.acquire()
                stage0 = {k: float(live.get()[k]) for k in ("stageX", "stageY")}
                t0 = time.time()
                if args.skip_sweeps:
                    ref = {"autos": [run_auto(live, a) for a in ("autoCB", "autoFocus", "autoStig", "autoFocus")]}
                    ref["auto"] = optics(live)
                    live.set(**CHECK)
                    ref["check_sharp_ref"] = [sharp(live.acquire()[0]) for _ in range(2)]
                else:
                    ref = reference(live, out, name)
                    ref["freshness"] = freshness(live, ref["auto"], 150e-6)
                ref["setup_wall_s"] = time.time() - t0
                ref["coat"] = coat_t
                ref["readouts_end"] = {k: s.readouts().get(k) for k in ("charging", "t", "hfw", "pixel", "stage")}
                (out / f"reference_{name}.json").write_text(json.dumps(ref, indent=1, default=str), encoding="utf-8")
                base = ref["auto"]
                sweep_ref = ref.get("sweep", base)
                ref_column = {kk: live.get()[kk] for kk in column}
                if column:  # does the column change move the best focus? (the simulator's autos there)
                    live.set(**column)
                    live.acquire()
                    ref["autos_column"] = [run_auto(live, a) for a in ("autoCB", "autoFocus", "autoStig", "autoFocus")]
                    ref["auto_column"] = optics(live)
                    live.set(**ref_column, **{kk: base[kk] for kk in OPTICS})
                    live.acquire()
                    (out / f"reference_{name}.json").write_text(json.dumps(ref, indent=1, default=str), encoding="utf-8")
                    print(f"[{name}] reference under {column}: {ref['auto_column']}", flush=True)
                sharp_ref = float(np.mean(ref["check_sharp_ref"]))
                fr = ref.get("freshness", {})
                print(f"[{name}] reference {base} | sweep-auto {ref.get('sweep_minus_auto')} | "
                      f"curve width {ref.get('focus_curve_width_um', float('nan')):.0f} um | field {ref.get('field')} | "
                      f"fresh at_ref {fr.get('at_ref')} after {[round(a['sharp'], 6) for a in fr.get('after_step', [])]}",
                      flush=True)

                rng = np.random.default_rng(1000 * args.seed + si)
                for k in range(args.trials):
                    df = rng.choice([-1, 1]) * rng.uniform(*args.defocus_um) * 1e-6
                    sm, sa = rng.uniform(*args.stig_range), rng.uniform(0, 2 * np.pi)
                    start = {"focus": base["focus"] + df,
                             "stigX": float(np.clip(base["stigX"] + sm * np.cos(sa), -1, 1)),
                             "stigY": float(np.clip(base["stigY"] + sm * np.sin(sa), -1, 1)),
                             "brightness": float(np.clip(base["brightness"] + rng.uniform(-15, 15), -50, 50)),
                             "contrast": float(np.clip(base["contrast"] + rng.uniform(-12, 12), 0, 100))}
                    order = rng.permutation(max(len(args.methods), args.draw_as))
                    for method in [args.methods[i] for i in order if i < len(args.methods)]:
                        live.set(**FAST, mag=args.mag, **start, **stage0, **column)  # v2.2 moves the stage
                        live.acquire()
                        live.reset_cost()
                        err, texture0 = "", float("nan")
                        try:
                            status, stig_mode, texture0 = run_method(
                                str(method), live, start, out / f"log_{name}_t{k}_{method}.json")
                        except Exception as exc:  # record and continue with the next method
                            status, stig_mode, err = "error", "error", f"{type(exc).__name__}: {exc}"
                            traceback.print_exc()
                        cost = live.cost
                        end = optics(live)
                        stage_end = {k: float(live.get()[k]) for k in ("stageX", "stageY")}
                        if stage_end != stage0:  # judge every method on the start field
                            live.set(**stage0)
                        if column:
                            live.set(**ref_column)
                        live.set(**CHECK, brightness=base["brightness"], contrast=base["contrast"],
                                 focus=end["focus"], stigX=end["stigX"], stigY=end["stigY"])
                        img = live.acquire()[0]
                        if k == 0:
                            png(img, out / f"{name}_trial0_{method}.png")
                        row = {"specimen": name, "seed": args.seed, "trial": k, "method": str(method),
                               "status": status, "stig_mode": stig_mode, "error": err,
                               "frames": cost.frames, "writes": cost.writes, "requests": cost.requests,
                               "sim_s": round(cost.sim_s, 3), "wall_s": round(cost.wall_s, 2),
                               "start_focus_err_um": df * 1e6,
                               "start_stig_err": sm,
                               "focus_err_um": (end["focus"] - base["focus"]) * 1e6,
                               "stig_err": float(np.hypot(end["stigX"] - base["stigX"], end["stigY"] - base["stigY"])),
                               "focus_err_sweep_um": (end["focus"] - sweep_ref["focus"]) * 1e6,
                               "stig_err_sweep": float(np.hypot(end["stigX"] - sweep_ref["stigX"],
                                                                end["stigY"] - sweep_ref["stigY"])),
                               "optical_quality": sharp(img) / sharp_ref if sharp_ref > 0 else float("nan"),
                               "texture0": texture0,
                               "stage_end_off_um": float(np.hypot(stage_end["stageX"] - stage0["stageX"],
                                                                  stage_end["stageY"] - stage0["stageY"]) * 1e6),
                               **{f"end_{k2}": v for k2, v in end.items()},
                               **{f"start_{k2}": v for k2, v in start.items()},
                               **{f"ref_{k2}": v for k2, v in base.items()}}
                        if writer is None:
                            writer = csv.DictWriter(fh, fieldnames=list(row))
                            if fh.tell() == 0:
                                writer.writeheader()
                        writer.writerow(row)
                        fh.flush()
                        print(f"[{name} t{k}] {method:8s} frames {cost.frames:2d} writes {cost.writes:2d} "
                              f"sim {cost.sim_s:5.2f}s wall {cost.wall_s:5.1f}s | focus {row['focus_err_um']:+7.1f} um "
                              f"stig {row['stig_err']:.3f} | OQ {row['optical_quality']:.2f} | {status} {err[:60]}",
                              flush=True)
            finally:
                s.close()
    fh.close()
    print("Results in", out)


if __name__ == "__main__":
    main()
