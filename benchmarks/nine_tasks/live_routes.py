"""Optional live sandbox collection. Nothing is sent when imported.

Run from the experiment directory, with SEMTWIN_KEY set in the environment.
Run "python live_routes.py --sandbox setup" first to acquire the reference
frames and build the fields. Then run one new process for each of "U" (U-Net)
and "J" (Intent + SADL) in place of "setup". Each command opens four
unscored sessions. It never starts a challenge or submits a result.

Use a clean output directory. Partial captures are retained on failure and
never silently mixed with a new run. Times are in seconds, coordinates in µm
unless a value is a raw instrument control or readout (SI units).
"""

import argparse
import http.client
import io
import json
import math
import os
import re
import time
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from pathlib import Path
from time import perf_counter as clock

START = clock()  # Count image and ML imports in the command timer.

import numpy as np
from PIL import Image

HOST = "virtual-sem-hackathon.bracara-photonics.com"
SEED = 731
TASKS = {"mems": (1, 2), "soimems": (3, 8), "asic": (4, 5), "metalens": (6, 7, 9)}
# ID, x (µm), y (µm), magnification. Only these survey positions are reused.
SURVEYS = {
    "mems": {"mems": (0, 0, 100)},
    "soimems": {
        "soi": (0, 0, 100),
        "pads0": (520, 200, 500),
        "pads1": (520, 0, 500),
        "comb0": (192, 19, 825),
        "fingers": (164, 26.67, 5100),
    },
    "asic": {
        "chip": (0, 0, 100),
        "chip0": (-444, 50, 680),
        "fine4": (-468, 50, 2350),
        "fine3": (-420, 50, 2350),
    },
    "metalens": {
        "optic": (0, 0, 100),
        "disc": (-34, 19, 217),
        "lens": (12, -13, 800),
        "patch": (-214, -23, 3200),
    },
}
LABELS = {
    "mems": "MEMS device",
    "detail": "Natural particle candidate",
    "second": "Candidate confirmation",
    "soi": "SOI device",
    "pads0": "Upper pad pair",
    "pads1": "Middle pad pair",
    "comb0": "Electrode bank",
    "fingers": "Interdigitated fingers",
    "chip": "ASIC device",
    "chip0": "Wiring region",
    "fine4": "Wider tracks",
    "fine3": "Narrower tracks",
    "optic": "Metalens and test patch",
    "disc": "Lens perimeter",
    "lens": "Interior array",
    "patch": "Adjacent test area",
    **{f"tilt{t}": f"Test area at {t}°" for t in (0, 30, 45)},
}
RESULTS, LOGS, CAPTURES, WORK = map(Path, ("results", "logs", "captures", "work"))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2, allow_nan=False)


def retry_seconds(value):
    """Honor both Retry-After formats. Use a minute if the header is missing."""
    if value and value.isascii() and value.isdecimal():
        return int(value)
    if value:
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError, OSError):
            pass
    return 60


class Connection(http.client.HTTPSConnection):
    """The standard TLS client verifies host certificates and follows no redirects."""

    count = 0

    def connect(self):
        super().connect()
        self.count += 1


def controls(x, y, mag, tip=False):
    if not (abs(x) <= 600 and abs(y) <= 600 and 100 <= mag <= 83000 and int(mag) == mag):
        raise ValueError("Out-of-range stage or magnification")
    return {
        "hv": 1000 if tip else 15000,
        "stageX": float(x) * 1e-6,
        "stageY": float(y) * 1e-6,
        "mag": int(mag),
        "detector": "etd",
        "dwell": 1.15e-6,
        "focus": (9.918 if tip else 10.0) * 0.001,
        "res": "1024x768",
        "contrast": 38 if tip else 50,
        "brightness": -4 if tip else 0,
    }


def quick_controls():
    """One fixed low-dose view of the stage origin for the timing experiment."""
    return dict(controls(0, 0, 100), res="512x384", dwell=0.30e-6)


def readout(raw):
    """Only retain numeric instrument fields. Never copy a raw server response."""
    stage = {axis: float(raw["stage"][axis]) for axis in ("x", "y")}
    for axis in ("tilt", "rot"):
        if axis in raw["stage"]:
            stage[axis] = float(raw["stage"][axis])
    data = {key: float(raw[key]) for key in ("mag", "pixel", "hfw")}
    for key in ("frameTime", "dwell", "focus", "t", "srot", "wd"):
        if isinstance(raw.get(key), (float, int)):
            data[key] = raw[key]
    if data["pixel"] <= 0 or not all(map(math.isfinite, [*stage.values(), *data.values()])):
        raise ValueError("Invalid instrument readout")
    data["stage"] = stage
    if raw.get("detector") == "etd":
        data["detector"] = "etd"
    return data


class Sandbox:
    """Only named operations within this client's own active sandbox are possible."""

    def __init__(self, log):
        key = os.environ.get("SEMTWIN_KEY", "")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{20,128}", key):
            raise ValueError("Set SEMTWIN_KEY to a valid sandbox key")
        self._key = key
        self._conn = Connection(HOST, timeout=65)
        self._path = None
        self.trace = log
        self.frame = None
        self.requests = 0

    def log(self, **row):
        with self.trace.open("a", encoding="utf-8") as file:
            print(json.dumps(row, allow_nan=False), file=file)

    def _send(self, op, *args):
        # Neither a URL, an HTTP verb, a session ID nor a raw body is accepted.
        if op == "sessions" and self._path is None and len(args) == 1 and args[0] in TASKS:
            verb, path, body = "POST", "/sessions", {"specimen": args[0], "seed": SEED}
        elif not self._path:
            raise PermissionError("No active sandbox")
        elif op == "scan" and len(args) == 4:
            verb, path, body = "POST", self._path + "/controls", {"values": controls(*args)}
        elif op == "quick_scan" and not args:
            verb, path, body = "POST", self._path + "/controls", {"values": quick_controls()}
        elif op == "quick_wait" and not args:
            verb, path, body = "POST", self._path + "/wait", {"seconds": 0.65}
        elif op == "tilt" and args in ((30,), (45,)):
            verb, path, body = (
                "POST",
                self._path + "/controls",
                {"values": {"tilt": math.radians(args[0])}},
            )
        elif op == "wait" and not args:
            verb, path, body = "POST", self._path + "/wait", {"seconds": 1.95}
        elif op in ("image", "readouts") and not args:
            verb, path, body = "GET", self._path + "/" + op, None
        elif op == "close" and not args:
            verb, path, body = "DELETE", self._path, None
        else:
            raise PermissionError("Operation is outside the sandbox route")
        payload = json.dumps(body, allow_nan=False).encode() if body is not None else None
        headers = {"X-API-Key": self._key, "Content-Type": "application/json"}
        start = clock()
        label = {
            "quick_wait": "wait",
            "quick_scan": "controls",
            "scan": "controls",
            "tilt": "controls",
        }.get(op, op)
        try:
            for attempt in range(3):
                self.requests += 1
                try:
                    self._conn.request(verb, "/v1" + path, payload, headers)
                    response = self._conn.getresponse()
                    raw = response.read(4_500_001)
                except (OSError, http.client.HTTPException):
                    # The server may already have applied a control or created a
                    # session. Never repeat a request after an ambiguous failure.
                    self._conn.close()
                    raise RuntimeError(
                        f"Transport failed during {label}, outcome unknown"
                    ) from None
                if isinstance(response.length, int) and response.length > 0:
                    self._conn.close()
                    raise RuntimeError(f"Incomplete response during {label}, outcome unknown")
                if len(raw) > 4_500_000:
                    self._conn.close()
                    raise RuntimeError("Oversized response")
                if response.status == 503 and attempt < 2:
                    delay = retry_seconds(response.getheader("Retry-After"))
                    self.log(op="availability", id=self.frame, s=clock() - start, wait=delay)
                    # A long Retry-After can exceed the server's idle timeout.
                    self._conn.close()
                    time.sleep(delay)
                    continue
                if response.status not in (200, 201, 204):
                    self.log(op="refusal", id=self.frame, action=label, status=response.status)
                    raise RuntimeError(f"Sandbox {label} returned HTTP {response.status}")
                if op == "image":
                    with Image.open(io.BytesIO(raw)) as image:
                        if image.size != (1024, 768) or len(image.getbands()) != 1:
                            raise ValueError("Expected one 1024×768 grayscale frame")
                        return np.array(image)
                data = json.loads(raw) if raw else {}
                if not isinstance(data, dict) or data.get("ok") is False:
                    raise RuntimeError(f"Sandbox refused {label}")
                return data
        finally:
            self.log(op=label, id=self.frame, s=clock() - start)

    @contextmanager
    def session(self, sample):
        self.frame = None
        response = self._send("sessions", sample)
        sid = next(
            (
                response[k]
                for k in ("session_id", "id", "sid", "session")
                if isinstance(response.get(k), str)
                and re.fullmatch(r"[A-Za-z0-9_-]{22}", response[k])
            ),
            None,
        )
        if (
            not sid
            or response.get("mode", "sandbox") != "sandbox"
            or any(response.get(k) for k in ("challenge", "challenge_id", "practice", "scored"))
        ):
            raise RuntimeError("Unexpected sandbox response")
        self._path = "/sessions/" + sid
        try:
            yield
        finally:
            self.frame = None
            try:
                self._send("close")
            finally:
                self._path = None

    def finish(self):
        self._conn.close()

    def snap(self, name, x, y, mag, tilt=None, tip=False):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Invalid capture name")
        png, meta = CAPTURES / f"{name}.png", CAPTURES / f"{name}.json"
        if png.exists() or meta.exists():
            raise FileExistsError(f"Capture already present: {name}")
        target = controls(x, y, mag, tip)
        self.frame = name
        if tilt is not None:
            self._send("tilt", tilt)
        start = clock()
        self._send("scan", x, y, mag, tip)
        waited = self._send("wait")
        raw = waited.get("readouts", waited)
        if not all(k in raw for k in ("stage", "hfw", "pixel", "mag")):
            raw = self._send("readouts")
        ro = readout(raw)
        arr = self._send("image")
        write_json(meta, {"id": name, "target": target, "read": ro, "wall": clock() - start})
        with png.open("xb") as file:
            Image.fromarray(arr).save(file, format="PNG")
        return arr, ro


def setup(client):
    """Collect calibration frames and build the paired cases and field map."""
    from final_cases import make
    from intent import get
    from particle_policy import agreement, rank_survey, verify_rim

    for sample, surveys in SURVEYS.items():
        with client.session(sample):

            def shoot(name, x, y, mag, sample=sample, **settings):
                start = clock()
                result = client.snap(name, x, y, mag, **settings)
                client.log(
                    op="frame", id=name, sample=sample, label=LABELS[name], s=clock() - start
                )
                return result

            for name, position in surveys.items():
                arr, ro = shoot(name, *position)
            if sample == "mems":
                net = [get("sadl", s) for s in (17, 29, 43)]
                candidates = rank_survey(arr, ro, net)
                result = {"candidates": candidates}
                if candidates:
                    c = candidates[0]
                    fit = verify_rim(*shoot("detail", c["x"], c["y"], 1700))
                    if fit and fit["ok"]:
                        c = fit
                    other = verify_rim(*shoot("second", c["x"], c["y"], 2220))
                    result.update(fit=fit, fit2=other, **agreement(fit, other))
                write_json(RESULTS / "natural.json", result)
            elif sample == "metalens":
                for tilt in (0, 30, 45):
                    shoot(f"tilt{tilt}", -213.7, -19.6, 22500, tip=True, tilt=tilt or None)
    make()


def center(field, ro):
    return (
        (ro["stage"]["x"] - (field["u"] - 512) * ro["pixel"]) * 1e6,
        (ro["stage"]["y"] - (field["v"] - 384) * ro["pixel"]) * 1e6,
    )


def route(client, arm, start):
    import torch

    from final_cases import KIND, SCALE, patch
    from final_replay import BASE, SADL, Policy, thresholds
    from final_replay import readout as geometry

    method = BASE if arm == "U" else SADL
    cuts = thresholds(RESULTS / "cuts.csv")
    fields = json.loads((RESULTS / "source_fields.json").read_text())
    if len(fields) != 32:
        raise ValueError("Run setup to build 32 survey fields")
    reports = {"method": method, "imports": clock() - start, "cases": [], "sessions": []}
    t = clock()
    model = Policy(method)
    reports["load"] = clock() - t

    def frame(tag, x, y, mag, tilt=None, tip=False):
        t = clock()
        name = arm + tag
        arr, ro = client.snap(name, x, y, mag, tilt, tip)
        entry = {
            "op": "frame",
            "id": name,
            "arm": arm,
            "sample": sample,
            "task": task,
            "s": clock() - t,
        }
        client.log(**entry)
        case["frames"].append(entry)
        p, q = np.percentile(arr, [1.0, 99.7])
        if q <= p:
            raise ValueError("Flat survey or detail image")
        return np.clip(34 + (arr.astype("f") - p) * 133 / (q - p), 0, 239), ro

    def panel(task):
        if task == 9:
            source["test"] = frame("test", -266, 88, 18300, tip=True)
            loc = [
                {"source": "test", "u": u, "v": v, "transpose": False, "scale": 0.012}
                for v in (235, 535)
                for u in (315, 709)
            ]
        else:
            loc = fields[4 * (task - 1) : 4 * task]
        low = []
        for field in loc:
            key = field["source"]
            if key not in source:
                source[key] = frame(key, *SURVEYS[sample][key])
            image, ro = source[key]
            tile = patch(image, field["u"], field["v"], field["scale"] / (ro["pixel"] * 1e6))
            if field["transpose"]:
                tile = tile.T
            low.append(tile.reshape(48, 2, 48, 2).mean((1, 3)))
        return loc, np.uint8(np.clip(low, 0, 255))

    @torch.inference_mode()
    def run(task, case):
        k = KIND[task - 1]
        scale = SCALE[k]
        kinds = np.repeat(k, 4)
        s = clock()
        loc, low = panel(task)
        case["prep_and_survey"] = clock() - s
        t = clock()
        pick = model.rank(low, kinds)
        case["rank"] = clock() - t
        case["order"] = [int(i) + 1 for i in pick]
        mag = round(127000 * 0.75 / (scale * 96))

        def detail(tag, x, y, flip, tilt, step):
            high, ro = frame(tag, x, y, mag, tilt, k == 7)
            t = clock()
            tile = np.uint8(np.clip(patch(high, 512, 384, scale / (1.0e6 * ro["pixel"])), 0, 255))
            if flip:
                tile = tile.T.copy()
            heat, score = model.segment(tile[None], kinds[:1])
            case[step] = clock() - t
            return score, tile, heat

        detections = []
        for pos, i in enumerate(pick, 1):
            f = loc[i]
            x, y = center(f, source[f["source"]][1])
            flip = f["transpose"]
            tilt = 30 if k == 7 and pos == 1 else None
            score, tile, heat = detail(f"{task}{pos}", x, y, flip, tilt, f"zoom{pos}")
            detections.append((score, tile, heat, int(i), x, y, flip))
        score, tile, heat, i, x, y, flip = max(detections, key=lambda r: r[0])
        case["angle"] = 0.0
        extra = detail("93", x, y, False, 45, "angle")[2] if k == 7 else None
        t = clock()
        u, w, val, _ = geometry.measure(tile, heat, k, False, extra)
        delta = (np.array([u, w]) - 47.5) * scale
        if flip:
            delta = delta[::-1]
        cut = cuts[method, task][0]
        case.update(
            tile=i + 1,
            score=score,
            threshold=cut,
            alarm=bool(score > cut),
            value=float(val) if np.isfinite(val) and task in (2, 7, 9) else None,
            stage_center=[x, y],
            candidate=[float(x - delta[0]), float(y - delta[1])] if k != 7 else None,
        )
        case["readout"] = clock() - t
        with (WORK / f"{arm}{task}_inputs.npz").open("xb") as file:
            np.savez_compressed(
                file, lo=low, detail=np.stack([d[1] for d in detections]), order=case["order"]
            )
        case["total"] = clock() - s
        case["acquisition"] = sum(r["s"] for r in case["frames"])
        client.log(op="result", **case)
        print(arm, task, case["order"], case["tile"], round(case["total"], 3), flush=True)

    for sample, tasks in TASKS.items():
        source = {}
        t = clock()
        with client.session(sample):
            session = {"sample": sample, "opening": clock() - t}
            for task in tasks:
                case = {"task": task, "frames": []}
                run(task, case)
                reports["cases"].append(case)
            t = clock()
        session["closing"] = clock() - t
        reports["sessions"].append(session)
    reports.update(total=clock() - start, connections=client._conn.count, requests=client.requests)
    write_json(RESULTS / f"live_{arm}.json", reports)


def main(start):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--sandbox", action="store_true", required=True, help="allow unscored sandbox scans"
    )
    parser.add_argument("command", choices=("setup", "U", "J"))
    args = parser.parse_args()
    arm = args.command
    for folder in (RESULTS, LOGS, CAPTURES, WORK):
        folder.mkdir(exist_ok=True)
    if arm == "setup":
        trace = LOGS / "sessions.jsonl"
        outputs = [
            RESULTS / "source_fields.json",
            RESULTS / "natural.json",
            WORK / "nine.npz",
            WORK / "untouched.npz",
        ]
        outputs.extend(CAPTURES.glob("*.png"))
    else:
        trace = LOGS / f"trace_{arm}.jsonl"
        outputs = [
            RESULTS / f"live_{arm}.json",
            *WORK.glob(f"{arm}*_inputs.npz"),
            *CAPTURES.glob(f"{arm}*.png"),
        ]
    if any(p.exists() for p in [trace, *outputs]):
        raise FileExistsError("Use a clean directory to avoid mixing collection runs")
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    client = Sandbox(trace)
    try:
        if arm == "setup":
            setup(client)
        else:
            route(client, arm, start)
    finally:
        client.finish()


if __name__ == "__main__":
    main(START)
