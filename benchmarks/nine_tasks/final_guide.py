"""Link the four local fields and measured positions to the saved level sandbox frames."""

import base64
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from final_replay import BASE, CHECK, JEPA, PRE, SADL, VISUAL
from scenes import KIND, MEAS, SCALE, TASKS, TOL

METHODS = {
    BASE: "U-Net",
    SADL: "JEPA V2",
    JEPA: "Original JEPA",
    VISUAL: "ChatGPT guide",
    PRE: "Pretrained U-Net",
    BASE + CHECK: "U-Net + check",
    SADL + CHECK: "JEPA V2 + check",
}
GOALS = [
    "Find the center of the large loose particle on the MEMS device.",
    "Measure the diameter of a large loose particle in micrometers.",
    "Find the midpoint of a narrow crack in a gold contact pad on the SOI MEMS sensor.",
    "Find the center of a complete break in a fourth-layer (M4) wire. A surface scratch does not count.",
    "Find the center of a metal particle bridging two neighboring third-layer (M3) wires.",
    "Find the center of the square where both the film and the pillars are missing.",
    "Measure the side length of the square where flat film remains and pillars are absent.",
    "Find the center of a particle smaller than 1 µm in the gap between electrode fingers.",
    "Measure the angle of a pillar sidewall from vertical. Pillar height is 0.60 µm.",
]
GUIDES = [
    "Scan the upper row of the MEMS survey. Look for a raised circular rim away from the periodic structures.",
    "Compare the lower row of fields. Fit the outer rim of the selected particle and check the diameter.",
    "Move to the pads on the left edge. Inspect two pairs from top to bottom and distinguish a line from a speck.",
    "Go to the stepped window at the right of the chip. Follow the wider vertical tracks across each gap. The local views are transposed.",
    "In the same window, move left to the narrower horizontal tracks. A bridge must touch both conductors.",
    "Inspect the interior of the circular lens. Look for a dark square that interrupts the regular texture.",
    "Compare the four square fields within the lens. Locate the film before estimating its side length.",
    "Follow the left comb to its parallel fingers. Inspect each gap for a compact bright particle.",
    "Use the square test patch above and to the right of the lens. The scored local test uses synthetic profiles at 30° and 45° and has no stage location.",
]
CONTEXT = [
    ["mems", "detail", "second"],
    ["mems", "detail", "second"],
    ["soi", "pads0", "pads1"],
    ["chip", "chip0", "fine4"],
    ["chip", "chip0", "fine3"],
    ["optic", "disc", "lens"],
    ["optic", "disc", "lens"],
    ["soi", "comb0", "fingers"],
    ["optic", "disc", "patch", "tilt0", "tilt30", "tilt45"],
]
SAMPLES = {"mems": "MEMS", "soimems": "SOI MEMS", "asic": "ASIC", "metalens": "Metalens"}


def b64(a, photo=False):
    buf = io.BytesIO()
    tp = "jpeg" if photo else "png"
    Image.fromarray(a).save(buf, format=tp, quality=92)
    return f"data:image/{tp};base64," + base64.b64encode(buf.getvalue()).decode()


def val(z, deg=False):
    if z is None or pd.isna(z):
        return None
    return float(np.degrees(z) if deg else z)


def position(t, u, v):
    if not t:
        return None, None
    du, dv = (u - 47.5) * t["scale"], (v - 47.5) * t["scale"]
    if t["transpose"]:
        du, dv = dv, du
    return t["x"] - du, t["y"] - dv


def project(source):
    m = json.loads((Path("captures") / (source["source"] + ".json")).read_text())["read"]
    assert m["stage"]["tilt"] == m["stage"]["rot"] == 0
    xy = [
        m["stage"][k] * 1e6 - (source[key] - mid) * m["pixel"] * 1e6
        for k, key, mid in [("x", "u", 512), ("y", "v", 384)]
    ]
    return dict(source, x=xy[0], y=xy[1])


def raster(path):
    a = np.array(Image.open(path), dtype=np.float32)
    p, q = np.percentile(a, [0.2, 99.87])
    return np.uint8(np.clip((a - p) * 235 / max(q - p, 1) + 10, 0, 255))


def frames():
    rows = []
    for log in ("sessions", "trace_U", "trace_J"):
        f = Path("logs") / (log + ".jsonl")
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r["op"] != "frame":
                continue
            i = r["id"]
            p = Path("captures") / (i + ".png")
            if not p.exists():
                raise FileNotFoundError(p)
            v = json.loads(p.with_suffix(".json").read_text())
            m = v["read"]
            label = r.get("label")
            if label is None:
                model = "U-Net" if r["arm"] == "U" else "JEPA V2"
                q = i[1:]
                action = (
                    ("zoom " + q[-1] if q[-1] != "3" else "second angle")
                    if q.isnumeric()
                    else "survey"
                )
                label = f"{model} · T{r['task']} {action}"
            if i in ["patch", "tilt0", "tilt30", "tilt45"]:
                label = "Off target · " + label
            rows.append(
                dict(
                    id=i,
                    label=label,
                    sample=SAMPLES[r["sample"]],
                    mag=m["mag"],
                    x=1e6 * m["stage"]["x"],
                    y=1e6 * m["stage"]["y"],
                    w=m["hfw"] * 1e6,
                    tilt=np.degrees(m["stage"]["tilt"]),
                    sec=r["s"],
                    raw=None,
                    im=b64(raster(p), True),
                )
            )
    return rows


def build():
    fr = frames()
    index = {v["id"]: v for v in fr}
    with np.load("work/nine.npz") as a, np.load("work/untouched.npz") as b:
        pos, neg = dict(a), dict(b)
    src = [project(t) for t in json.loads(Path("results/source_fields.json").read_text())]
    pd.DataFrame(src).to_csv("results/field_locations.csv", index=False)
    df = pd.read_csv("results/predictions.csv", dtype={"order": str}).set_index(
        ["split", "method", "task"]
    )
    tm = pd.read_csv("results/timing_by_case_ms.csv").set_index(["method", "task"])
    cases = []
    coords = []
    for j, name in enumerate(TASKS):
        n = j + 1
        k = KIND[j]
        measure = j in MEAS
        deg = n == 9
        tol = float(TOL[j] * (100 if measure else 1))
        unit = "%" if measure else "µm"
        ctx = CONTEXT[j]
        t = dict(
            id=n,
            name=name,
            sample=index[ctx[0]]["sample"],
            overview=ctx[0],
            context=ctx,
            goal=GOALS[j],
            guide=GUIDES[j],
            tol=tol,
            unit=unit,
            width=96 * SCALE[k],
            measureUnit=("°" if deg else "µm") if measure else "",
            tiles=[],
            results=[],
        )
        for i in range(4):
            f = 4 * j + i
            v = src[f] if not deg else {}
            t["tiles"].append(
                dict(
                    frame=v.get("source"),
                    x=v.get("x"),
                    y=v.get("y"),
                    transpose=v.get("transpose", False),
                    low=b64(pos["lo"][f]),
                    high=b64(pos["hi"][f]),
                    controlLow=None if deg else b64(neg["lo"][f]),
                    control=None if deg else b64(neg["hi"][f]),
                    alt=b64(pos["alt"][f]) if deg else None,
                )
            )
        target = int(pos["target"][4 * j])
        f = 4 * j + target
        u, v, q = pos["truth"][f]
        x, y = position(src[f] if not deg else None, u, v)
        t["truth"] = dict(
            tile=target + 1, u=u, v=v, x=x, y=y, value=val(q, deg) if measure else None
        )
        for method, label in METHODS.items():
            if ("nine", method, n) not in df.index:
                if method == VISUAL:
                    continue
                raise ValueError("Missing policy results for " + method)
            a = df.loc["nine", method, n]
            times = tm.loc[method, n]
            ctrl = df.loc["untouched", method, n] if not deg else None
            tile = int(a.tile)
            vmap = src[4 * j + tile - 1] if not deg else None
            px, py = position(vmap, a.x, a.y)
            why = (
                "Pass"
                if a.success
                else "No alarm"
                if not a.alarm
                else "Wrong field"
                if tile != target + 1
                else "No estimate"
                if pd.isna(a.error)
                else "Outside tolerance"
            )
            timing = {
                s: val(times[s])
                for s in ["rank", "zoom1", "zoom2", "second_angle", "measure", "verify"]
            }
            if method == VISUAL:
                timing["rank"] = None
            row = dict(
                method=label,
                order=list(map(int, a.order.split("-"))),
                tile=tile,
                u=a.x,
                v=a.y,
                x=px,
                y=py,
                value=val(a.value, deg),
                error=val(a.error),
                alarm=bool(a.alarm),
                control=bool(ctrl.alarm) if ctrl is not None else None,
                why=why,
                ms=val(times.total) if method != VISUAL else None,
                timing=timing,
            )
            if not deg:
                row.update(
                    controlOrder=list(map(int, ctrl.order.split("-"))),
                    controlTile=int(ctrl.tile),
                    controlU=ctrl.x,
                    controlV=ctrl.y,
                )
            row["pass"] = bool(a.success)
            assert row["pass"] == (
                tile == target + 1
                and row["alarm"]
                and row["error"] is not None
                and row["error"] <= tol
            )
            if n < 9 and not measure and tile == target + 1:
                assert np.isclose(np.hypot(px - x, py - y), a.error)
            coords.append(
                dict(
                    task=n,
                    name=name,
                    method=label,
                    field=tile,
                    order=a.order,
                    target=target + 1,
                    reference_x_um=x,
                    reference_y_um=y,
                    candidate_x_um=px,
                    candidate_y_um=py,
                    measurement_unit=t["measureUnit"],
                    reference=t["truth"]["value"],
                    estimate=row["value"],
                    error=row["error"],
                    units=unit,
                    limit=tol,
                    result=why,
                    control_alarm=row["control"],
                )
            )
            t["results"].append(row)
        cases.append(t)
    pd.DataFrame(coords).to_csv("results/stage_predictions.csv", index=False)
    pd.DataFrame([{k: v for k, v in f.items() if k not in ("im", "raw")} for f in fr]).to_csv(
        "results/frame_index.csv", index=False
    )
    return dict(methods=[r["method"] for r in cases[0]["results"]], frames=fr, tasks=cases)


if __name__ == "__main__":
    payload = build()
    txt = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    Path("payload.json").write_text(txt)
    template = Path(__file__).with_name("final_view.tpl")
    if not template.exists():
        template = Path("view.tpl")
    if template.exists():
        Path("SEM_Nine_Field_Viewer.html").write_text(
            template.read_text().replace("/*PAYLOAD*/", txt)
        )
    print(len(payload["frames"]), "live frames,", len(txt), "bytes")
