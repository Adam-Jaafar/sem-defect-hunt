"""Paired MEMS sandbox timing on fixed regions of the reference specimen.

All coordinates are prescribed before scanning. The comparison isolates the
cost of the scan plan, and does not time autonomous navigation. Each adjacent
pair uses one full and one accelerated route. The order balances every two
pairs. No service calls occur on import or in the analysis pass.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter as clock

import numpy as np
from PIL import Image

from live_routes import Sandbox, controls, quick_controls, readout, write_json

# Fixed stage centers (µm) from the previous MEMS seed 731 reference images.
POSITIONS = {
    "survey": (0, 0, 100),
    "detail": (-496.09375, -157.509765625, 1700),
    "repeat": (-496.4247510347, -158.2552219091, 2220),
}


def plan(pairs):
    if not 1 <= pairs <= 4:
        raise ValueError("Use one to four paired measurements")
    for i in range(1, pairs + 1):
        for arm in ("fast", "full") if i % 2 else ("full", "fast"):
            yield (
                i,
                arm,
                ("survey", "detail", "repeat")
                if arm == "full"
                else ("survey", "detail"),
            )


def capture(client, folder, pair, arm, step):
    quick = arm == "fast" and step == "survey"
    x, y, mag = POSITIONS[step]
    frame = f"p{pair}_{arm}_{step}"
    client.frame = frame
    target = quick_controls() if quick else controls(x, y, mag)
    start = clock()
    response = (
        client._send("quick_scan") if quick else client._send("scan", x, y, mag, False)
    )
    if response.get("errors"):
        raise RuntimeError("Instrument rejected a requested control")
    waited = client._send("quick_wait" if quick else "wait")
    raw = waited.get("readouts", waited)
    if not all(k in raw for k in ("stage", "hfw", "pixel", "mag")):
        raw = client._send("readouts")
    ro = readout(raw)
    seconds = 0.65 if quick else 1.95
    if ro["frameTime"] > seconds:
        raise ValueError("Wait interval shorter than one instrument frame")
    if not np.allclose(
        [ro["mag"], ro["stage"]["x"], ro["stage"]["y"], ro["dwell"]],
        [mag, x * 1e-6, y * 1e-6, target["dwell"]],
        rtol=1e-5,
        atol=1e-10,
    ):
        raise ValueError("Stationary stage or dwell did not match the plan")
    img = client._send("image")
    elapsed = clock() - start
    with (folder / f"{frame}.png").open("xb") as stream:
        Image.fromarray(img).save(stream, format="PNG")
    scan = raw.get("scan", {})
    meta = {
        "id": frame,
        "pair": pair,
        "arm": arm,
        "step": step,
        "target": target,
        "read": ro,
        "png_width": img.shape[1],
        "png_height": img.shape[0],
        "wait_sim_s": seconds,
        "wall_no_save_s": elapsed,
        "scan_frame": int(scan.get("frame", -1)),
        "scan_progress": float(scan.get("progress", -1)),
    }
    write_json(folder / f"{frame}.json", meta)
    client.log(op="frame", id=frame, s=clock() - start)
    print(
        frame,
        "instrument",
        round(ro["frameTime"], 4),
        "elapsed",
        round(elapsed, 3),
        flush=True,
    )
    return frame


def acquire(folder, pairs):
    folder.mkdir(parents=True, exist_ok=False)
    client = Sandbox(folder / "trace.jsonl")
    start = clock()
    try:
        with client.session("mems"):
            for pair, arm, steps in plan(pairs):
                begin = clock()
                frames = [capture(client, folder, pair, arm, step) for step in steps]
                client.log(
                    op="route", pair=pair, arm=arm, frames=frames, s=clock() - begin
                )
    finally:
        client.finish()
    client.log(op="session_total", connections=client._conn.count, s=clock() - start)


def survey_review(folder, *, archive):
    """Rerank surveys without presenting stage coordinates or detailed views.

    For archived images compare four choices of the retained pixel in each
    2x2 block. This sensitivity analysis cannot model different electron doses.
    A distance to a repeated natural rim is an agreement metric only.
    """
    import csv

    from intent import get
    from particle_policy import agreement, rank_survey, verify_rim

    policies = [get("sadl", s) for s in (17, 29, 43)]
    results = []

    def read(name):
        with Image.open(folder / f"{name}.png") as source:
            arr = np.array(source)
        return arr, json.loads((folder / f"{name}.json").read_text())["read"]

    for path in sorted(folder.glob("*_survey.png")):
        stem = path.stem.removesuffix("_survey")
        image, ro = read(path.stem)
        views = {"original": image}
        if archive:
            for r in range(2):
                for c in range(2):
                    views[f"decimate_{r}{c}"] = np.repeat(
                        np.repeat(image[r::2, c::2], 2, axis=0), 2, axis=1
                    )
        # The 16-bit image returned by this service spans 1024 columns even
        # when the number of raster samples is smaller.
        m = dict(ro, pixel=ro["hfw"] / image.shape[1])
        ranks = {name: rank_survey(img, m, policies) for name, img in views.items()}
        if not (folder / f"{stem}_detail.png").is_file():
            continue
        fit = verify_rim(*read(stem + "_detail"))
        repeat = None
        if (folder / f"{stem}_repeat.png").is_file():
            repeat = verify_rim(*read(stem + "_repeat"))
        for name, items in ranks.items():
            best = items[0] if items else {}
            distance, second = None, None
            if items and fit:
                distance = float(np.hypot(best["x"] - fit["x"], best["y"] - fit["y"]))
                if len(items) > 1:
                    other = items[1]
                    second = float(
                        np.hypot(other["x"] - fit["x"], other["y"] - fit["y"])
                    )
            results.append(
                {
                    "route": stem,
                    "variant": name,
                    "candidates": len(items),
                    "x_um": best.get("x"),
                    "y_um": best.get("y"),
                    "reference_x_um": fit and fit["x"],
                    "reference_y_um": fit and fit["y"],
                    "detail_ok": bool(fit and fit["ok"]),
                    "reference_diameter_um": fit and fit["diam"],
                    "repeat_diameter_um": repeat and repeat["diam"],
                    "repeatable": agreement(fit, repeat)["repeatable"]
                    if repeat
                    else None,
                    "distance_um": distance,
                    "within_2um": bool(
                        distance is not None and fit["ok"] and distance <= 2.0
                    ),
                    "second_distance_um": second,
                    "score": best.get("score"),
                    "second_score": items[1]["score"] if len(items) > 1 else None,
                    "second_x_um": items[1]["x"] if len(items) > 1 else None,
                    "second_y_um": items[1]["y"] if len(items) > 1 else None,
                }
            )
    if not results:
        raise ValueError("No completed survey and detail pairs")
    with (folder / "review.csv").open("x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return results


def transitions(folder):
    """Index each pair of consecutively acquired views using stage readbacks."""
    import csv

    def read(name):
        return json.loads((folder / f"{name}.json").read_text())["read"]

    rows = []
    for survey in sorted(folder.glob("*_survey.json")):
        stem = survey.stem.removesuffix("_survey")
        for a, b in (("survey", "detail"), ("detail", "repeat")):
            f0, f1 = f"{stem}_{a}", f"{stem}_{b}"
            if not (folder / f"{f1}.json").exists():
                continue
            prev, cur = read(f0), read(f1)
            px = prev["hfw"] / 1024
            dx = cur["stage"]["x"] - prev["stage"]["x"]
            dy = cur["stage"]["y"] - prev["stage"]["y"]
            rows.append(
                {
                    "seed": int(stem[1:]) if stem.startswith("s") else 731,
                    "from_frame": f0,
                    "to_frame": f1,
                    "x0_um": prev["stage"]["x"] * 1e6,
                    "y0_um": prev["stage"]["y"] * 1e6,
                    "dx_um": dx * 1e6,
                    "dy_um": dy * 1e6,
                    "to_center_on_from_u_px": 512 - dx / px,
                    "to_center_on_from_v_px": 384 - dy / px,
                    "initial_mag": prev["mag"],
                    "final_mag": cur["mag"],
                    "zoom_factor": cur["mag"] / prev["mag"],
                    "initial_dwell_us": prev["dwell"] * 1e6,
                    "final_dwell_us": cur["dwell"] * 1e6,
                    "initial_frame_s": prev["frameTime"],
                    "final_frame_s": cur["frameTime"],
                    "initial_hfw_um": prev["hfw"] * 1e6,
                    "final_hfw_um": cur["hfw"] * 1e6,
                    "focus_change_um": (cur["focus"] - prev["focus"]) * 1e6,
                    "detector_change": cur["detector"] != prev["detector"],
                }
            )
    if rows:
        with (folder / "transitions.csv").open(
            "x", newline="", encoding="utf-8"
        ) as output:
            w = csv.DictWriter(output, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def fit_cycle(folder):
    """Estimate raster timing only, extrapolating below the archived dwell range.

    Count each dwell setting once, no matter how often it was requested.
    Estimates exclude control, stage, network, compute and session latency.
    At the smaller resolution assume four times fewer scan samples, following
    the player guide. The server always returns a 1024 x 768 pixel PNG.
    """
    import pandas as pd

    data = pd.read_csv(folder / "archived_times.csv")
    if set(data["res"]) != {"1024x768"}:
        raise ValueError("Calibrate with full-size raster readouts only")
    grid = data.groupby("dwell_us").frame_s.median()
    dwell, measured = grid.index.to_numpy(), grid.to_numpy()
    if len(grid) < 3 or np.any(dwell <= 0) or np.any(measured <= 0):
        raise ValueError("Expected at least three positive dwell and time settings")
    slope, intercept = np.polyfit(np.log(dwell), measured, 1)

    def predicted(us):
        return intercept + slope * np.log(us)

    full, quick = predicted(1.15), predicted(0.30) / 4
    if min(full, quick) <= 0:
        raise ValueError("Timing estimate outside the physical domain")
    summary = {
        "log_slope": slope,
        "intercept": intercept,
        "max_abs_fit_error_s": max(abs(measured - predicted(dwell))),
        "n": len(data),
        "settings": len(grid),
        "dwell_range_us": [float(dwell.min()), float(dwell.max())],
        "FAST_EXTRAPOLATED_frameTime_s": quick,
        "full_frameTime_s": full,
        "estimated_survey_speedup": full / quick,
        "estimated_two_vs_three_frame_cycle_speedup": 3 * full / (full + quick),
    }
    write_json(folder / "dwell_estimate.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sandbox", action="store_true")
    mode.add_argument("--review", choices=("live", "archive", "timing"))
    parser.add_argument("--pairs", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.sandbox:
        acquire(args.out, args.pairs)
    elif args.review == "timing":
        fit_cycle(args.out)
    else:
        survey_review(args.out, archive=args.review == "archive")
        transitions(args.out)


if __name__ == "__main__":
    main()
