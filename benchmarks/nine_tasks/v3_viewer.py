"""Build the self-contained SEM field viewer from the V3 run directory.

    python /path/to/v3_viewer.py

Predictions stay in the original 96-pixel coordinate system. Only display
copies of the fields and acquisition frames are compressed. No acquisition
logs, connection information or arbitrary CSV strings enter the HTML.
"""

import base64
import csv
import io
import json
import math
from itertools import chain
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

from scenes import KIND, MEAS, SCALE, TASKS, TOL, X, Y

METHODS = ("U-Net", "JEPA V2", "V3 zoom", "V3 fixed scale", "ChatGPT")
ALIASES = {"JEPA V3": "V3 zoom", "Adaptive fixed": "V3 fixed scale"}
PANELS = ("rotation", "sandbox", "legacy")
GOALS = (
    "Locate the center of the large loose particle on the MEMS device.",
    "Measure the outer diameter of the large loose particle on the MEMS device.",
    "Locate the midpoint of a narrow crack in a gold contact pad on the SOI MEMS sensor.",
    "Locate a complete break in a fourth-layer (M4) wire on the chip.",
    "Locate the particle bridging two adjacent third-layer (M3) wires on the chip.",
    "Locate the center of the square missing both film and pillars on the metalens.",
    "Measure the side of the square with flat film but no pillars on the metalens.",
    "Locate the particle smaller than 1 µm between the electrode fingers.",
    "Measure the pillar sidewall angle from vertical for a pillar 0.60 µm tall.",
)
SOURCES = {"mems", "pads0", "pads1", "fine3", "fine4", "lens", "fingers"}


def rows(name):
    with Path("results", name).open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def image(array):
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, "JPEG", quality=89, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def source_frames():
    """Project only onto level frames for which a source crop is documented."""
    frames = {}
    fields = {}
    for row in rows("field_locations.csv"):
        task, field = int(row["task"]), int(row["field"])
        key = row["source"]
        if key not in SOURCES:
            raise ValueError(f"Unexpected source for task {task}")
        if key not in frames:
            a = np.asarray(Image.open(Path("captures", key + ".png")), dtype=np.float32)
            if a.shape != (768, 1024):
                raise ValueError(f"Unexpected capture shape for {key}")
            lo, hi = np.percentile(a, [0.2, 99.87])
            frames[key] = image(
                np.uint8(np.clip((a - lo) * 235 / max(1, hi - lo) + 10, 0, 255))
            )
        loc = {k: float(row[k]) for k in ("u", "v", "scale", "raw_scale", "x", "y")}
        loc.update(frame=key, swap=boolean(row["transpose"]))
        fields.setdefault(task, {})[field] = loc
    return frames, fields


def number(text):
    if text.strip().lower() in {"", "none", "na", "null", "nan"}:
        return None
    x = float(text)
    return x if math.isfinite(x) else None


def boolean(text):
    value = text.lower().strip()
    if value in ("true", "1", "1.0"):
        return True
    if value in ("false", "0", "0.0"):
        return False
    raise ValueError("Invalid binary value")


def predictions():
    data = {key: {} for key in PANELS}
    files = ["predictions.csv", "ablations.csv"]
    if Path("results/confirm.csv").exists():
        data["confirm"] = {}
        files.append("confirm.csv")
    for row in chain.from_iterable(rows(name) for name in files):
        panel, method = row["panel"], row["method"]
        method = ALIASES.get(method, method)
        if panel not in data or method not in METHODS:
            continue
        idx, task, target = (int(row[k]) for k in ("idx", "task", "target_tile"))
        case = data[panel].setdefault(
            idx, {"idx": idx, "task": task, "target": target, "methods": {}}
        )
        if (task, target) != (case["task"], case["target"]) or method in case[
            "methods"
        ]:
            raise ValueError(f"Inconsistent or repeated case {panel} {idx} {method}")
        path = [int(n) for n in row["order"].split("-")]
        if not path or not set(path) <= {1, 2, 3, 4} or len(path) != len(set(path)):
            raise ValueError(f"Invalid visit order at {panel} {idx} {method}")
        q = {
            k: number(row[k]) for k in ("x", "y", "value", "error", "zx", "zy", "zoom")
        }
        q.update(order=path, tile=int(row["tile"]), alarm=boolean(row["alarm"]))
        q["pass"] = boolean(row["success"])
        if q["tile"] not in path or (not target and q["alarm"] == q["pass"]):
            raise ValueError(f"Inconsistent decision at {panel} {idx} {method}")
        if q["zoom"] != 1 and not (
            method == "V3 zoom" and task in (3, 4, 5, 8) and q["zoom"] == 1.5
        ):
            raise ValueError(f"Unexpected zoom at {panel} {idx} {method}")
        case["methods"][method] = q
    return data


def cases(panel, records, cards):
    """One JPEG per scene, arranged in 8-pixel-aligned blocks for display."""
    with np.load(Path("work", panel + ".npz"), allow_pickle=False) as archive:
        keys = ("hi", "lo", "alt", "target", "truth", "kind")
        hi, lo, alt, target, truth, kind = (archive[k] for k in keys)
    if len(records) * 4 != len(hi):
        raise ValueError(f"Missing scenes for {panel}")
    required = set(METHODS)
    if panel in ("sandbox", "confirm"):
        required.remove("ChatGPT")
    if panel == "confirm":
        required.remove("U-Net")
    counts = {}
    for idx in range(len(records)):
        r = records[idx]
        i, t, n = idx * 4, r["task"], r["target"]
        if set(r["methods"]) != required:
            raise ValueError(f"Incomplete methods for {panel} scene {idx}")
        if int(target[i]) + 1 != n or kind[i] != KIND[t - 1]:
            raise ValueError(f"Scene labels do not match at {panel} scene {idx}")
        counts[t] = counts.get(t, 0) + 1
        r["seq"] = counts[t]
        if panel == "rotation":
            r["card"] = cards.get(idx)
        if n:
            x, y, val = map(float, truth[i + n - 1])
            r["ref"] = {"x": x, "y": y, "value": val}
        # Pack the preview strip as top and bottom halves side by side.
        # Each part is aligned to JPEG block boundaries.
        preview = np.hstack(lo[i : i + 4])
        strips = [np.hstack(hi[i : i + 4]), np.hstack([preview[:24], preview[24:]])]
        if t == 9:
            strips.append(np.hstack(alt[i : i + 4]))
        # Reconstruct the V3 first exposure before display compression with
        # the same sampling rule as v3_policy.crop_pose.
        q = r["methods"]["V3 zoom"]
        if q["zoom"] > 1:
            src = hi[i + q["order"][0] - 1]
            y = q["zy"] + (Y - 47.5) / q["zoom"]
            x = q["zx"] + (X - 47.5) / q["zoom"]
            exposure = map_coordinates(src, [y, x], order=1, mode="nearest")
            strips.append(np.pad(exposure, ((0, 0), (0, 288))))
        r["im"] = image(np.vstack(strips))
        yield r


def build():
    frames, fields = source_frames()
    tasks = {
        i + 1: {
            "name": name,
            "goal": GOALS[i],
            "measure": i in MEAS,
            "scale": float(SCALE[KIND[i]]),
            "tol": float(TOL[i] * (100 if i in MEAS else 1)),
            "fields": fields.get(i + 1),
        }
        for i, name in enumerate(TASKS)
    }
    cards = {}
    if Path("results/mapping.csv").exists():
        cards = {int(r["idx"]): int(r["card"]) for r in rows("mapping.csv")}
    data = predictions()
    groups = {key: list(cases(key, data[key], cards)) for key in data}
    payload = {"methods": METHODS, "tasks": tasks, "frames": frames, "groups": groups}
    template = Path(__file__).with_name("v3_view.tpl").read_text(encoding="utf-8")
    output = Path("SEM_V3_Viewer.html")
    # All string inputs are constants or base64-encoded JPEGs.
    txt = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    output.write_text(template.replace("/*DATA*/", txt), encoding="utf-8")
    print(
        f"{output} · {sum(map(len, groups.values()))} scenes · {output.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    build()
