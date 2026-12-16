"""Sandbox calibration: latency, control response, geometry and a capture set.

    python -m lab.live.calibrate --specimens mems,soimems,asic,metalens --seed 731

Sandbox only (``SandboxClient``); one sandbox at a time, closed in ``finally``.
Per specimen it runs these blocks, each saving what it measured even if a
later block fails:

1. latency: ping, readouts, get, state, single and multi-control set;
2. survey: autoFocus/autoContrast at 300x, 3x3 mosaic over the stage range,
   choice of the most textured tile for the next blocks;
3. geometry: stage steps in X and Y measured by phase correlation at
   srot = 0, srot = 0.8 rad and tilt = 0.45 rad; stage motion timing;
4. focus and stigmator response around the autoFocus/autoStig optimum;
5. frame timing over resolution x dwell, image download size and time,
   wall cost of ``wait`` versus simulated seconds, tvScan;
6. captures: magnification x detector x focus state, plus a misaligned column.

Outputs: ``<out>/requests.jsonl`` (every request), ``<out>/latency.csv``,
``<out>/<specimen>_*.json|csv`` and ``<captures>/<specimen>/*.png`` with
``meta.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from .safe_client import SandboxBusy, SandboxClient, ServerDown, SessionLost, server_capacity

ROOT = Path.home() / "nano_jacket"


# ----------------------------------------------------------------- analysis
def sharpness(img: np.ndarray) -> float:
    """Gradient energy normalised by mean intensity squared (scale-free)."""
    a = ndimage.gaussian_filter(img.astype(np.float64), 1.0)
    gx, gy = ndimage.sobel(a, 1), ndimage.sobel(a, 0)
    return float(np.mean(gx * gx + gy * gy) / (np.mean(a) ** 2 + 1e-9))


def texture(img: np.ndarray) -> float:
    a = img.astype(np.float64)
    return float(np.std(a) / (np.mean(a) + 1e-9))


def phase_shift(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Translation (du, dv) [px] with b(x) ~ a(x - t), and the correlation peak."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa = np.fft.fft2((a - a.mean()) * win)
    fb = np.fft.fft2((b - b.mean()) * win)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-12
    c = np.real(np.fft.ifft2(r))
    v, u = np.unravel_index(np.argmax(c), c.shape)

    def sub(cm, cp, c0):
        den = cm - 2 * c0 + cp
        return 0.0 if abs(den) < 1e-12 else 0.5 * (cm - cp) / den

    h, w = c.shape
    du = u + sub(c[v, (u - 1) % w], c[v, (u + 1) % w], c[v, u])
    dv = v + sub(c[(v - 1) % h, u], c[(v + 1) % h, u], c[v, u])
    du = du - w if du > w / 2 else du
    dv = dv - h if dv > h / 2 else dv
    return float(du), float(dv), float(c[v, u])


# ------------------------------------------------------------------ runner
class Calibrator:
    def __init__(self, client: SandboxClient, box, specimen: str, out: Path, cap_dir: Path) -> None:
        self.c, self.s, self.spec = client, box, specimen
        self.out, self.cap = out, cap_dir
        self.cap.mkdir(parents=True, exist_ok=True)
        self.meta: list[dict] = []
        self.frame_times: dict[tuple[str, float, bool], float] = {}
        self.controls: dict[str, Any] = {}
        self.n = 0

    def ctx(self, **kw: Any) -> None:
        self.c.context = {"specimen": self.spec, **kw}

    def set(self, op: str = "set", **values: Any) -> dict:
        r = self.s.set(op=op, **values)
        self.controls.update(r.get("applied") or values)
        if r.get("errors"):
            print(f"  [{self.spec}] set errors: {r['errors']}", flush=True)
        return r

    def frame_time(self) -> float:
        key = (str(self.controls.get("res")), float(self.controls.get("dwell", 0)), bool(self.controls.get("tvScan")))
        if key not in self.frame_times:
            self.frame_times[key] = float(self.s.readouts()["frameTime"])
        return self.frame_times[key]

    def acquire(self, tag: str | None = None, purpose: str = "") -> tuple[np.ndarray, dict]:
        img, png, reply = self.s.acquire(self.frame_time())
        self.controls.update(reply.get("controls") or {})
        if tag:
            self.n += 1
            name = f"{self.n:03d}_{tag}.png"
            (self.cap / name).write_bytes(png)
            self.meta.append({"file": name, "purpose": purpose, "time": time.time(),
                              "controls": reply.get("controls"), "readouts": reply.get("readouts"),
                              "png_bytes": len(png)})
        return img, reply

    def settle(self, key: str, max_s: float = 30.0, step: float = 2.0) -> float:
        """After an auto procedure, wait until a control stops changing. Returns simulated seconds."""
        last, waited = None, 0.0
        while waited < max_s:
            reply = self.s.wait(step, op="wait_settle")
            waited += step
            val = (reply.get("controls") or {}).get(key)
            if last is not None and val == last:
                break
            last = val
        self.controls.update(self.s.get())
        return waited

    def save_json(self, name: str, obj: Any) -> None:
        (self.out / f"{self.spec}_{name}.json").write_text(json.dumps(obj, indent=1, default=float))

    # ------------------------------------------------------------- blocks
    def block_latency(self) -> None:
        self.ctx(block="latency")
        st = self.s.state()
        self.controls.update(st["controls"])
        self.save_json("state_initial", st)
        self.save_json("schema", self.s.schema())
        for _ in range(20):
            self.s.ping()
        for _ in range(10):
            self.s.readouts()
        for _ in range(5):
            self.s.get()
            self.s.state()
        b = self.controls.get("brightness", 0)
        for _ in range(10):
            self.set(op="set_single", brightness=b)
        for _ in range(5):
            self.set(op="set_multi", brightness=b, contrast=self.controls.get("contrast", 50),
                     dwell=self.controls.get("dwell", 1e-6))

    def block_survey(self) -> dict:
        self.ctx(block="survey")
        self.set(op="set_multi", hv=5000, mag=300, res="1024x768", dwell=1e-6, detector="etd")
        self.s.act("autoFocus")
        af_s = self.settle("focus")
        self.s.act("autoContrast")
        self.settle("contrast", max_s=6.0)
        tiles = []
        for j, y in enumerate((-400e-6, 0.0, 400e-6)):
            for i, x in enumerate((-400e-6, 0.0, 400e-6)):
                self.set(op="set_stage_large", stageX=x, stageY=y)
                img, _ = self.acquire(f"mosaic_r{j}c{i}", purpose="survey mosaic, 300x, etd, autofocus")
                tiles.append({"x": x, "y": y, "texture": texture(img), "sharpness": sharpness(img)})
        best = max(tiles, key=lambda t: t["sharpness"])
        res = {"autofocus_sim_s": af_s, "focus_after_autofocus": self.controls.get("focus"),
               "wd": self.controls.get("wd"), "tiles": tiles, "chosen": best}
        self.save_json("survey", res)
        return best

    def _steps(self, label: str, step_m: float) -> dict:
        """Measure pixel shifts for +X and +Y stage steps at the current settings."""
        x0, y0 = self.controls["stageX"], self.controls["stageY"]
        ref, _ = self.acquire(f"geom_{label}_ref", purpose=f"geometry reference {label}")
        out = {}
        for axis, (dx, dy) in (("x", (step_m, 0.0)), ("y", (0.0, step_m))):
            self.set(op="set_stage_small", stageX=x0 + dx, stageY=y0 + dy)
            img, _ = self.acquire(f"geom_{label}_d{axis}", purpose=f"geometry {label} step +{axis}")
            du, dv, peak = phase_shift(ref, img)
            out[axis] = {"step_m": step_m, "du_px": du, "dv_px": dv, "peak": peak}
            self.set(op="set_stage_small", stageX=x0, stageY=y0)
        return out

    def block_geometry(self, spot: dict) -> dict:
        self.ctx(block="geometry")
        mag = 2000.0
        self.set(op="set_multi", stageX=spot["x"], stageY=spot["y"], mag=mag, res="1024x768", dwell=1e-6,
                 srot=0.0, tilt=0.0, rot=0.0)
        self.s.act("autoFocus")
        self.settle("focus")
        px = 0.127 / mag / 1024
        step = 60 * px  # 60 px nominal shift
        res: dict[str, Any] = {"mag": mag, "pixel_m": px}
        res["srot0"] = self._steps("srot0", step)
        self.set(srot=0.8)
        res["srot0.8"] = self._steps("srot0p8", step)
        self.set(srot=0.0, tilt=0.45)
        self.s.act("autoFocus")
        self.settle("focus")
        res["tilt0.45"] = self._steps("tilt0p45", step)
        _, ro_t = self.acquire()
        res["tilt0.45_readouts_stage"] = ro_t.get("readouts", {}).get("stage")
        self.set(tilt=0.0)
        self.s.act("autoFocus")
        self.settle("focus")
        # stage motion: is a large move instantaneous in simulated time?
        x0 = self.controls["stageX"]
        self.set(op="set_stage_large", stageX=x0 + 200e-6)
        trace = []
        for _ in range(4):
            ro = self.s.readouts()
            trace.append({"t": ro["t"], "stage_x": ro["stage"]["x"]})
            self.s.wait(0.5, op="wait_small")
        res["stage_motion_trace"] = trace
        self.set(op="set_stage_large", stageX=x0)
        self.s.wait(3.0, op="wait_small")
        self.save_json("geometry", res)
        return res

    def block_focus_stig(self, spot: dict) -> dict:
        self.ctx(block="focus_stig")
        self.set(op="set_multi", stageX=spot["x"], stageY=spot["y"], mag=3000, res="512x384", dwell=1e-6,
                 srot=0.0, tilt=0.0)
        self.s.act("autoFocus")
        self.settle("focus")
        self.s.act("autoStig")
        self.settle("stigX")
        self.s.act("autoFocus")
        self.settle("focus")
        f0, sx0, sy0 = self.controls["focus"], self.controls["stigX"], self.controls["stigY"]
        out: dict[str, Any] = {"focus_opt": f0, "stigX_opt": sx0, "stigY_opt": sy0, "wd": self.controls.get("wd"),
                               "focus": [], "stigX": [], "stigY": []}
        for d in (-0.6e-3, -0.3e-3, -0.15e-3, -0.08e-3, -0.04e-3, 0.0, 0.04e-3, 0.08e-3, 0.15e-3, 0.3e-3, 0.6e-3):
            self.set(focus=f0 + d)
            img, _ = self.acquire(f"focus_{d * 1e6:+.0f}um", purpose="focus sweep around autofocus optimum")
            out["focus"].append({"delta_m": d, "sharpness": sharpness(img)})
        self.set(focus=f0)
        for key, base in (("stigX", sx0), ("stigY", sy0)):
            for d in (-0.4, -0.2, -0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1, 0.2, 0.4):
                self.set(**{key: base + d})
                img, _ = self.acquire(f"{key}_{d:+.2f}", purpose=f"{key} sweep around autostig optimum")
                out[key].append({"delta": d, "sharpness": sharpness(img)})
            self.set(**{key: base})
        self.save_json("focus_stig", out)
        return out

    def block_timing(self) -> list[dict]:
        self.ctx(block="timing")
        rows = []
        for res in ("1024x768", "512x384", "256x192", "128x96"):
            for dwell in (0.3e-6, 1e-6, 3e-6):
                self.set(res=res, dwell=dwell, tvScan=False)
                self.ctx(block="timing", res=res, dwell=dwell)
                ro = self.s.readouts()
                ft = float(ro["frameTime"])
                self.frame_times[(res, dwell, False)] = ft
                for _ in range(3):
                    img, _ = self.acquire()
                rows.append({"res": res, "dwell": dwell, "frameTime": ft, "image_shape": list(img.shape)})
        self.set(tvScan=True, dwell=1e-6)
        self.ctx(block="timing", res="tv128x96", dwell=1e-6)
        ft = float(self.s.readouts()["frameTime"])
        self.frame_times[(str(self.controls.get("res")), 1e-6, True)] = ft
        for _ in range(3):
            self.acquire()
        rows.append({"res": "tvScan 128x96", "dwell": 1e-6, "frameTime": ft})
        self.set(tvScan=False)
        for sec in (0.05, 0.5, 2.0, 10.0, 30.0):
            self.ctx(block="timing", wait_s=sec)
            for _ in range(2):
                self.s.wait(sec, op=f"wait_{sec:g}s")
        # mag changes
        self.ctx(block="timing")
        for m in (1000, 5000, 1000, 5000, 1000):
            self.set(op="set_mag", mag=m)
        self.save_json("frame_times", rows)
        return rows

    def block_captures(self, spot: dict) -> None:
        self.ctx(block="captures")
        self.set(op="set_multi", stageX=spot["x"], stageY=spot["y"], res="1024x768", dwell=1e-6, srot=0.0, tilt=0.0)
        for mag in (150, 500, 1500, 5000, 15000):
            self.set(mag=mag, detector="etd")
            self.s.act("autoFocus")
            self.settle("focus")
            f0 = self.controls["focus"]
            for det in ("etd", "bse"):
                self.set(detector=det)
                self.s.act("autoContrast")
                self.settle("contrast", max_s=6.0)
                self.acquire(f"cap_m{mag}_{det}_focused", purpose=f"dataset {mag}x {det} in focus")
                self.set(focus=f0 + 0.3e-3)
                self.acquire(f"cap_m{mag}_{det}_defocus300um", purpose=f"dataset {mag}x {det} defocus +0.3 mm")
                self.set(focus=f0)
        # what a scored start looks like: misaligned column, tilted, rotated scan
        self.set(mag=1200, detector="bse", tilt=0.45, srot=0.9)
        self.s.act("misalign")
        self.s.wait(2.0, op="wait_small")
        st = self.s.state()
        self.save_json("state_misaligned", st)
        self.acquire("cap_misaligned_start", purpose="after misalign, tilt 0.45, srot 0.9 (challenge-like start)")

    def load_meta(self) -> None:
        path = self.cap / "meta.json"
        if path.exists():
            self.meta = json.loads(path.read_text()).get("frames", [])
            self.n = len(self.meta)

    def finish(self) -> None:
        (self.cap / "meta.json").write_text(json.dumps(
            {"specimen": self.spec, "frames": self.meta}, indent=1, default=float))


def summarize_latency(records: list[dict], out: Path) -> None:
    groups: dict[tuple, list[float]] = {}
    for r in records:
        if r["status"] != 200:
            continue
        key = (r.get("specimen", ""), r["op"], r.get("res", ""), r.get("dwell", ""), r.get("wait_s", ""))
        groups.setdefault(key, []).append(r["dt"])
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["specimen", "op", "res", "dwell_s", "wait_s", "n", "median_s", "p90_s", "mean_s", "max_s"])
        for key in sorted(groups, key=lambda k: tuple(str(x) for x in k)):
            d = sorted(groups[key])
            p90 = d[min(len(d) - 1, math.ceil(0.9 * len(d)) - 1)]
            w.writerow([*key, len(d), f"{statistics.median(d):.4f}", f"{p90:.4f}",
                        f"{statistics.fmean(d):.4f}", f"{d[-1]:.4f}"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--specimens", default="mems,soimems,asic,metalens")
    ap.add_argument("--seed", type=int, default=731)
    ap.add_argument("--blocks", default="latency,survey,geometry,focus_stig,timing,captures")
    ap.add_argument("--out", default=str(ROOT / "results" / "calibration"))
    ap.add_argument("--captures", default=str(ROOT / "data" / "live_captures"))
    ap.add_argument("--watch-hours", type=float, default=8.0,
                    help="keep waiting for server capacity and resume unfinished blocks this long")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blocks = args.blocks.split(",")
    client = SandboxClient(log_path=out / "requests.jsonl")
    me = client.me()
    print(f"operator {me.get('operator')} ({me.get('kind')}), team {me.get('team')}", flush=True)
    status_path = out / "run_status.json"
    status: dict[str, Any] = json.loads(status_path.read_text()) if status_path.exists() else {}
    specimens = args.specimens.split(",")
    deadline = time.time() + args.watch_hours * 3600
    hard_fail: dict[str, int] = {}
    while True:
        pending = [sp for sp in specimens if set(blocks) - set(status.get(sp, {}).get("blocks_done", []))]
        if not pending or time.time() > deadline:
            break
        cap = server_capacity(client.url)
        if not cap.get("workers_online") or not cap.get("pages_free"):
            print(f"{time.strftime('%H:%M:%S')} server capacity {cap}; waiting", flush=True)
            time.sleep(60)
            continue
        spec = pending[0]
        run_specimen(client, spec, blocks, args, out, status)
        status_path.write_text(json.dumps(status, indent=1))
        err = status[spec].get("error") or ""
        time.sleep(120)  # leave a window for the owner to use the sandbox between specimens
        if err:
            transient = err.startswith(("ServerDown", "SandboxBusy", "SessionLost", "TwinError: 503", "ReadTimeout",
                                        "ConnectTimeout", "RemoteProtocolError"))
            if not transient:
                hard_fail[spec] = hard_fail.get(spec, 0) + 1
                if hard_fail[spec] >= 2:
                    print(f"[{spec}] failed twice on a non-server error; skipping it", flush=True)
                    specimens.remove(spec)
            time.sleep(60)
    client.context = {}
    summarize_latency(client.records_all(out / "requests.jsonl"), out / "latency.csv")
    status_path.write_text(json.dumps(status, indent=1))
    print("open sessions at end:", len(client.sessions()))
    return 0


def run_specimen(client: SandboxClient, spec: str, blocks: list[str], args, out: Path, status: dict) -> None:
    t0 = time.time()
    st = status.setdefault(spec, {"blocks_done": []})
    st["error"] = None
    done = st["blocks_done"]
    survey_file = out / f"{spec}_survey.json"
    try:
        with client.sandbox(spec, args.seed) as box:
            cal = Calibrator(client, box, spec, out, Path(args.captures) / spec)
            cal.load_meta()
            spot = json.loads(survey_file.read_text())["chosen"] if survey_file.exists() else {"x": 0.0, "y": 0.0}
            try:
                for b in blocks:
                    if b in done:
                        continue
                    print(f"{time.strftime('%H:%M:%S')} [{spec}] {b} ...", flush=True)
                    if b == "latency":
                        cal.block_latency()
                    elif b == "survey":
                        spot = cal.block_survey()
                    elif b == "geometry":
                        cal.block_geometry(spot)
                    elif b == "focus_stig":
                        cal.block_focus_stig(spot)
                    elif b == "timing":
                        cal.block_timing()
                    elif b == "captures":
                        cal.block_captures(spot)
                    done.append(b)
            finally:
                cal.finish()
    except (SandboxBusy, SessionLost, ServerDown) as exc:
        st["error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:  # noqa: BLE001 - keep going; the watcher retries later
        st["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    st["elapsed_s"] = round(st.get("elapsed_s", 0.0) + time.time() - t0, 1)
    print(f"{time.strftime('%H:%M:%S')} [{spec}] {st}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
