"""Sequential inspection decisions. Only preview pixels enter planning.

A detail provider returns an image and its detector response for the requested
field, pose and tilt. Precomputed and on-demand providers share this interface.
The policy receives no labels, specimen IDs or metadata about other fields.
"""

import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
from scipy import ndimage as nd

import infer
import readout
import v3_rim
from final_replay import BASE, SADL, VISUAL, Policy, thresholds
from scenes import KIND, MEAS, SCALE, X, Y
from v3_action import Navigator

U, J, A, G = "U-Net", "JEPA V2", "JEPA V3", "ChatGPT"
FULL, STOP = "Verified pair", "Adaptive fixed"
MAIN = (U, J, A, G)
MODES = MAIN + (FULL, STOP)
CALIBRATED = (0, 4, 5, 7)
CENTER = (47.5, 47.5, 1.0)
STAGES = (
    "preview",
    "rank",
    "detail1",
    "check1",
    "detail2",
    "check2",
    "select",
    "tilt",
    "measure",
    "record",
)


def crop_pose(image, pose):
    cx, cy, zoom = pose
    if pose == CENTER:
        return image
    return nd.map_coordinates(
        image, [cy + (Y - 47.5) / zoom, cx + (X - 47.5) / zoom], order=1, mode="nearest"
    )


def backproject(x, y, pose):
    cx, cy, zoom = pose
    return cx + (x - 47.5) / zoom, cy + (y - 47.5) / zoom


def confirm(image, heat, score, k, cut, cv_cut, rim):
    """Validate the particular feature selected by segmentation, before stopping."""
    initial = readout.component(heat, k, False)[0]
    x, y = initial
    value = np.nan
    if k in (4, 5):
        from v3_lens import analyze

        v = analyze(image, k)
        x, y = v["x"], v["y"]
        strength = v["score"]
        ok = bool(v["accept"])
        if k == 5:
            value = v["side"] * SCALE[5]
        strong = ok and strength >= 0.65
        criterion = "square"
    elif k == 0:
        x, y, value, strength = v3_rim.fit(image, initial, rim)
        ok = score > cut and strength >= 0.7 and 7 < value < 24
        strong = ok and strength >= 0.85 and score > cut + 0.5
        criterion = "rim"
    else:
        q = infer.classical(image, k)
        region = (X - x) ** 2 + (Y - y) ** 2 < 9**2
        near = q[region]
        strength = float(np.partition(near, -18)[-18:].mean()) / cv_cut
        ok = score > cut and strength > 1.0
        strong = ok and score > cut + 1.5 and strength > 1.15
        criterion = "contrast"
    return {
        "ok": bool(ok),
        "strong": bool(strong),
        "strength": float(strength),
        "x": float(x),
        "y": float(y),
        "value": float(value),
        "test": criterion,
    }


def decide(method, task, route, fetch, cutoffs, rim, elapsed=None):
    """One to two detail views and the second taper angle, with no label access."""
    k = KIND[task - 1]
    cut, cv_cut = cutoffs
    verified = method in (A, FULL, STOP)
    timed = elapsed is not None
    if timed:
        t0 = perf_counter_ns()
    seen = []
    first = route[0]
    pose = CENTER
    if method == A and k not in CALIBRATED:
        pose = (first["x"], first["y"], first["zoom"])
    for pos, step in enumerate(route[:2], 1):
        field = int(step["field"])
        camera = pose if pos == 1 else CENTER
        img, heat, score = fetch(field, camera, False)
        if timed:
            t1 = perf_counter_ns()
            elapsed["detail" + str(pos)] = (t1 - t0) / 1e6
        if verified:
            result = confirm(img, heat, score, k, cut, cv_cut, rim)
        else:
            result = {
                "ok": score > cut,
                "strong": False,
                "strength": np.nan,
                "test": "detector",
            }
        seen.append(
            dict(
                field=field,
                pose=camera,
                img=img,
                heat=heat,
                score=float(score),
                **result,
            )
        )
        if timed:
            t0 = perf_counter_ns()
            elapsed["check" + str(pos)] = (t0 - t1) / 1e6
        if pos == 1 and method in (A, STOP) and result["strong"]:
            break
    if verified and k in (4, 5):
        best = max(seen, key=lambda d: (d["ok"], d["strength"]))
    else:
        best = max(seen, key=lambda d: (d["ok"], d["score"]))
    if timed:
        t1 = perf_counter_ns()
        elapsed["select"] = (t1 - t0) / 1e6
    second = fetch(best["field"], CENTER, True)[1] if k == 7 else None
    if timed:
        t0 = perf_counter_ns()
        elapsed["tilt"] = (t0 - t1) / 1e6 if k == 7 else 0.0
    if not verified or k == 7:
        x, y, val, _ = readout.measure(best["img"], best["heat"], k, False, second)
    else:
        x, y, val = best["x"], best["y"], best["value"]
    x, y = backproject(x, y, best["pose"])
    if timed:
        t1 = perf_counter_ns()
        elapsed["measure"] = (t1 - t0) / 1e6
    row = {
        "method": method,
        "task": task,
        "order": "-".join(str(z["field"] + 1) for z in seen),
        "tile": best["field"] + 1,
        "score": best["score"],
        "cut": cut,
        "alarm": int(best["ok"]),
        "x": float(x),
        "y": float(y),
        "value": float(val) if task - 1 in MEAS else np.nan,
        "visits": len(seen),
        "scans": 1 + len(seen) + int(k == 7),
        "zx": pose[0],
        "zy": pose[1],
        "zoom": pose[2],
        "criterion": best["test"],
        "strength": best["strength"],
        "first_score": seen[0]["score"],
        "first_check": seen[0]["strength"],
        "second_score": seen[1]["score"] if len(seen) > 1 else np.nan,
        "second_check": seen[1]["strength"] if len(seen) > 1 else np.nan,
        "proposed_zoom": first.get("zoom", np.nan) if method == A else np.nan,
        "proposed_x": first.get("x", np.nan) if method == A else np.nan,
        "proposed_y": first.get("y", np.nan) if method == A else np.nan,
        "proposal_confidence": first.get("confidence", np.nan)
        if method == A
        else np.nan,
        "proposal_utility": first.get("utility", np.nan) if method == A else np.nan,
    }
    if timed:
        elapsed["record"] = (perf_counter_ns() - t1) / 1e6
    return row


def cuts_all():
    raw = thresholds(Path("results/cuts.csv"))
    return {
        (m, j): raw[BASE if m == U else SADL, j] for m in MODES for j in range(1, 10)
    }


def pair(seq):
    fields = list(map(int, seq))
    if len(fields) != 2 or len(set(fields)) != 2 or not set(fields) <= {0, 1, 2, 3}:
        raise ValueError("Expected two distinct preview choices from fields 0..3")
    return [{"field": f} for f in fields]


class Inspector:
    """Uncached CPU runner, also suitable for a sandbox camera callback."""

    def __init__(self, method):
        if method not in MODES:
            raise ValueError(method)
        self.method = method
        self.base = Policy(BASE if method == U else VISUAL if method == G else SADL)
        self.nav = Navigator(self.base.actors) if method == A else None
        self.rim = json.loads(Path("checkpoints/rim.json").read_text())
        self.cuts = cuts_all()

    @torch.inference_mode()
    def inspect(self, task, get_preview, get_image, visual=None):
        start = perf_counter_ns()
        elapsed = {x: 0.0 for x in STAGES}
        k = KIND[task - 1]
        low = get_preview()
        if low.shape != (4, 48, 48):
            raise ValueError("Expected four 48x48 previews")
        kinds = np.full(4, k)
        t = perf_counter_ns()
        if self.method == A:
            route = self.nav.plan(low, k)
        elif self.method == G:
            route = pair(visual)
        else:
            route = pair(self.base.rank(low, kinds))
        elapsed["preview"] = (t - start) / 1e6
        elapsed["rank"] = (perf_counter_ns() - t) / 1e6

        def fetch(field, pose, tilt):
            img = get_image(field, pose, tilt)
            heat, score = self.base.segment(img[None], kinds[:1])
            return img, heat, score

        r = decide(
            self.method,
            task,
            route,
            fetch,
            self.cuts[self.method, task],
            self.rim,
            elapsed,
        )
        elapsed["total"] = (perf_counter_ns() - start) / 1e6
        return r, elapsed

    def replay(self, task, images, idx, visual=None):
        a = idx * 4
        return self.inspect(
            task,
            lambda: images["lo"][a : a + 4],
            lambda f, p, t: crop_pose(images["alt" if t else "hi"][a + f], p),
            visual,
        )
