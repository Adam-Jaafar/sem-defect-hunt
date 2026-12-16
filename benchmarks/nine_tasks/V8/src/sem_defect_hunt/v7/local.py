"""Offline native two-panel surveys for fixed-seed, blind SEM benchmarks.

Each wide panel is one complete TV exposure on the unmodified public engine.
No detector data is synthesized. The experimental wrapper alone knows the
specimen key and marker. Capture positions and focus depend only on the
requested task family and on public instrument settings.
"""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

from ..v5.policy import Recorder, write_json
from ..v5.standalone import _match, _pixels
from ..v6 import optics
from ..v6.blind import LocalOptics as _Camera
from ..v6.native_check import _PREPARE, TASKS

# One short step produces one complete TV frame. At detail scale keep V6's
# warm-up tick to settle low-pass optics and detector signal after a pose jump.
_SURVEY = """values=>{
    const s=window.semApi;
    if(location.protocol!=="file:" || s.mode!=="engine")throw Error("Local only");
    const applied=s.set(values);
    if(!applied.ok)throw Error("Survey controls were rejected");
    s.stream(true);
    try{
        if(!s.step(.05).ok)throw Error("Failed to capture");
        const lines=s.lines(), r=s.readouts();
        if(lines.dropped || lines.chunks.length!==1 || !r.sampleLoaded || !r.beam
              || !r.scan.tv || r.scan.frozen || r.touchAlarm)
            throw Error("Incomplete native survey");
        const {t,frameTime,mag,hfw,focus,dwell,stage}=r;
        return {read:{t,frameTime,mag,hfw,focus,dwell,stage},
                chunk:lines.chunks[0],applied:applied.applied};
    }finally{s.stream(false)}
}"""


def trial_seed(rep, task):
    if (
        type(task) is not int
        or type(rep) is not int
        or not 1 <= task <= 9
        or not 1 <= rep <= 10
    ):
        raise ValueError("Expected repetition 1 to 10 and task 1 to 9")
    return 1160000 + 100 * rep + task


class LocalOptics(_Camera):
    def prepare(self, task, seed):
        """Set up the evaluator and return its private marker separately."""
        if (
            type(task) is not int
            or not 1 <= task <= 9
            or type(seed) is not int
            or not 1 <= seed <= 2147483647
        ):
            raise ValueError("Invalid task or seed")
        if self._page is None:
            raise RuntimeError("Local microscope is closed")
        _, specimen, flaw, key, _ = TASKS[task - 1]
        ref = self._page.evaluate(
            _PREPARE,
            {
                "task": task,
                "seed": seed,
                "specimen": specimen,
                "flaw": flaw,
                "key": key,
                "anchor": "test_lattice" if task == 9 else flaw,
            },
        )
        self._last_frame = 0
        # Read only public working distance. Never condition the objective
        # or the stage on any reference position or sample-specific dimension.
        self._wd = self._page.evaluate("()=>semApi.readouts().stage.wd")
        self._focus = self._wd - (82 if task in (6, 7, 9) else 88) * 1e-6
        self._stig = {"stigX": 0.0, "stigY": 0.0}
        self._x = self._y = 0.0
        self._width = 1270.0
        return ref

    def prepare_taper(self):
        """Use only a panel action and its two public control readbacks."""
        if self._page is None:
            raise RuntimeError("Local microscope is closed")
        values = self._page.evaluate("""()=>{
            const s=window.semApi;
            if(location.protocol!=="file:" || s.mode!=="engine" || !s.act("autoStig").ok)
                throw Error("Unavailable stigmator");
            return s.get(["stigX","stigY"]);
        }""")
        if set(values) != {"stigX", "stigY"} or any(
            not -1 <= v <= 1 for v in values.values()
        ):
            raise ValueError("Invalid stigmation")
        self._stig = values

    def acquire(self, x_um=None, y_um=None, hfw_um=None, quality=False, tilt_deg=0):
        if self._page is None:
            raise RuntimeError("Local microscope is closed")
        t = time.perf_counter()
        x = self._x if x_um is None else float(x_um)
        y = self._y if y_um is None else float(y_um)
        width = self._width if hfw_um is None else float(hfw_um)
        if quality or tilt_deg or width != 1270 or x != 0 or y not in (-150, 150):
            return super().acquire(x, y, width, quality, tilt_deg)
        if not (
            0.00305 <= self._wd <= 0.04
            and 0.00305 <= self._focus <= 0.04
            and all(-1 <= v <= 1 for v in self._stig.values())
        ):
            raise ValueError("Invalid public optics")
        used = optics.profile(optics.DEFAULTS, False)
        target = used.copy()
        target["tvres"] = target.pop("res")
        target.update(
            tvScan=True,
            stageX=0,
            stageY=y * 1e-6,
            focus=self._focus,
            mag=100,
            tilt=0,
            rot=0,
            **self._stig,
        )
        data = self._page.evaluate(_SURVEY, target)
        _match(data["applied"], target)
        read, chunk = data["read"], data["chunk"]
        _match(
            read,
            {
                "focus": self._focus,
                "hfw": 0.00127,
                "mag": 100,
                "dwell": target["dwell"],
            },
        )
        _match(read["stage"], {"x": 0, "y": y * 1e-6, "tilt": 0})
        _match(
            chunk["settings"],
            {
                k: v
                for k, v in target.items()
                if k not in {"tvScan", "tvres", "stigX", "stigY"}
            },
        )
        if chunk["frame"] <= self._last_frame:
            raise RuntimeError("Stale survey")
        gray = _pixels(chunk, False)
        self._last_frame = chunk["frame"]
        self._x, self._y, self._width = x, y, width
        dt = time.perf_counter() - t
        self.stats["frames"] += 1
        self.stats["engine_s"] += 0.05
        self.events.append({"op": "survey_tv", "frame": self._last_frame, "wall_s": dt})
        read.update(used, **self._stig)
        return dict(
            gray=gray,
            x_um=x,
            y_um=y,
            hfw_um=width,
            pixel_um=width / gray.shape[1],
            tilt_deg=0,
            focus_mm=read["focus"] * 1e3,
            readouts=read,
            wall_s=dt,
            **self._stig,
            **used,
        )


def capture_pair(cam, out, rep, task):
    seed = trial_seed(rep, task)
    name, specimen, _, key, _ = TASKS[task - 1]
    dest = out / f"R{rep:02}" / f"T{task:02}"
    if dest.exists():
        check_pair(dest, seed, task)
        return
    start = time.perf_counter()
    ref = cam.prepare(task, seed)
    ready = time.perf_counter()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        log = Recorder(Path(temp) / "pair")
        for y, role in [(-150, "survey"), (150, "supplement")]:
            log.record(cam.acquire(0, y, 1270), role, specimen)
        stop = time.perf_counter()
        # Ground truth is kept in a separate file outside the public frame list.
        x, h, z = ref["at"]
        report = {
            "task": task,
            "name": name,
            "seed": seed,
            "specimen": specimen,
            "start_um": [0, -150],
            "setup_s": ready - start,
            "begin_s": stop - ready,
            "inspect_s": 0.0,
            "total_s": stop - start,
            "site_x_um": x,
            "site_height_um": h,
            "site_z_um": z,
            "size_um": ref["truth"][key] * 1e6,
            "angle_rad": ref["truth"].get("cone_angle") if task == 9 else None,
            "sha256": [
                hashlib.sha256((log.folder / f"F00{i}.png").read_bytes()).hexdigest()
                for i in (1, 2)
            ],
        }
        write_json(log.folder / "evaluator.json", report)
        check_pair(log.folder, seed, task)
        log.folder.rename(dest)
    print(f"R{rep:02}/T{task:02} ready in {stop - start:.2f} s", flush=True)


def check_pair(path, seed, task):
    ref = json.loads((path / "evaluator.json").read_text())
    frames = json.loads((path / "frames.json").read_text())
    if ref["seed"] != seed or ref["task"] != task or len(frames) != 2:
        raise ValueError("Mismatched cached episode")
    for i, (y, role) in enumerate([(-150, "survey"), (150, "supplement")]):
        f = frames[i]
        _match(
            f,
            {
                "y_um": y,
                "x_um": 0,
                "hfw_um": 1270,
                "role": role,
                "id": f"F00{i + 1}",
                "shape": [384, 512],
            },
        )
        read = f["readouts"]
        _match(read, optics.profile(optics.DEFAULTS, False))
        _match(read["stage"], {"x": 0, "y": y * 1e-6, "tilt": 0, "rot": 0})
        expected_focus = read["stage"]["wd"] - (82 if task in (6, 7, 9) else 88) * 1e-6
        _match(read, {"mag": 100, "hfw": 0.00127, "focus": expected_focus})
        _match(
            f,
            {"focus_mm": expected_focus * 1000, "pixel_um": 1270 / 512, "tilt_deg": 0},
        )
        if f["task"] is not None or any(
            k in f or k in read
            for k in ("seed", "at", "truth", "site_x_um", "size_um", "angle_rad")
        ):
            raise ValueError("Private metadata in a detector frame")
        digest = hashlib.sha256((path / f"F00{i + 1}.png").read_bytes()).hexdigest()
        if digest != ref["sha256"][i] or len(set(ref["sha256"])) != 2:
            raise ValueError("Detector pair failed integrity check")


def _cross_corr(a, b):
    import numpy as np

    a, b = a - a.mean(), b - b.mean()
    return float(np.mean(a * b) / max(1e-9, float(a.std()) * float(b.std())))


def _diagnostics(previous, frames):
    """Compare low-frequency detector residuals before and after one warm step."""
    import cv2
    import numpy as np

    result = {}
    prev = cv2.resize(
        previous.astype("f"),
        (frames[0].shape[1], frames[0].shape[0]),
        interpolation=cv2.INTER_LINEAR,
    )
    for sigma in [0, 2, 8]:

        def smooth(a, sigma=sigma):
            a = a.astype("f")
            return cv2.GaussianBlur(a, (0, 0), sigma) if sigma else a

        first, second, third = (smooth(im) for im in frames)
        early = first - second
        steady = second - third
        m1 = float(np.mean(abs(early)))
        m2 = float(np.mean(abs(steady)))
        result.update(
            {
                f"mae_first_s{sigma}": m1,
                f"mae_settled_s{sigma}": m2,
                f"ratio_s{sigma}": m1 / max(1e-9, m2),
                f"corr_first_previous_s{sigma}": _cross_corr(early, smooth(prev)),
                f"corr_settled_previous_s{sigma}": _cross_corr(steady, smooth(prev)),
            }
        )
    result["passes_screen"] = bool(
        result["ratio_s2"] <= 1.15
        and result["ratio_s8"] <= 1.25
        and abs(result["corr_first_previous_s8"]) < 0.08
    )
    return result


def quality_diagnostics(cam, out):
    """Development-only triple exposures after a move from a different field.

    The current detail frame is compared with two further frames at identical
    settings. The test requires both residuals comparable to repeat-scan noise
    and absence of structure from the previous survey. This function never
    returns a marker or promotes test fields into the holdout.
    """
    import csv

    import cv2

    cv2.setNumThreads(1)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "quality.csv").open("w", newline="") as f:
        writer = None
        for task in (3, 4, 6):
            seed = 1415000 + task
            for width in [120, 90, 7]:
                cam.prepare(task, seed)
                previous = cam.acquire(0, -150, 1270)["gray"]
                target = optics.profile(optics.DEFAULTS, True)
                target["tvres"] = target.pop("res")
                target.update(
                    tvScan=True,
                    stageX=0,
                    stageY=0,
                    focus=cam._focus,
                    mag=round(127000 / width),
                    tilt=0,
                    rot=0,
                    **cam._stig,
                )
                imgs = []
                times = []
                for _ in range(3):
                    begin = time.perf_counter()
                    data = cam._page.evaluate(_SURVEY, target)
                    _match(data["applied"], target)
                    chunk = data["chunk"]
                    _match(
                        chunk["settings"],
                        {
                            k: v
                            for k, v in target.items()
                            if k not in {"tvres", "tvScan", "stigX", "stigY"}
                        },
                    )
                    if chunk["frame"] <= cam._last_frame:
                        raise RuntimeError("Stale diagnostic frame")
                    cam._last_frame = chunk["frame"]
                    imgs.append(_pixels(chunk, True))
                    times.append(time.perf_counter() - begin)
                row = {
                    "task": task,
                    "seed": seed,
                    "hfw_um": width,
                    "actual_hfw_um": data["read"]["hfw"] * 1e6,
                    "focus_mm": cam._focus * 1e3,
                    "first_s": times[0],
                    "second_s": times[1],
                    "third_s": times[2],
                    **_diagnostics(previous, imgs),
                }
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                print(
                    task,
                    width,
                    row["ratio_s2"],
                    row["ratio_s8"],
                    row["corr_first_previous_s8"],
                    row["passes_screen"],
                    flush=True,
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--browser")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--reps", type=int, nargs="+", choices=range(1, 11), default=range(1, 11)
    )
    p.add_argument(
        "--tasks", type=int, nargs="+", choices=range(1, 10), default=range(1, 10)
    )
    p.add_argument(
        "--quality-diagnostics",
        action="store_true",
        help="Run separate native development scans only",
    )
    args = p.parse_args()
    start = time.perf_counter()
    with LocalOptics(args.folder, "mems", 414, args.browser) as camera:
        if args.quality_diagnostics:
            quality_diagnostics(camera, args.out)
            return
        for rep in args.reps:
            for task in args.tasks:
                capture_pair(camera, args.out, rep, task)
    print("Complete", camera.stats, "elapsed", time.perf_counter() - start, flush=True)


if __name__ == "__main__":
    main()
