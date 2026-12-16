"""Fresh frames from a locally cached, unmodified public Virtual SEM.

This instrument uses the browser's unscored TV stream. It runs without a server
or credentials. Input files are deliberately pinned and are not redistributed.
Step time in engine mode is virtual and must not be used as network timing.
"""

from __future__ import annotations

import base64
import hashlib
import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from .instrument import _validate

_HASHES = {
    "hack.html": "1a0e8b8318c2d9c0f218d751403f55f4056be54d9d6fe09eb0854e5e620d8ed9",
    "three.module.js": "76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495",
}
_THREE = "https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js"

# The first TV frame settles after changes. Only the next complete raster is read.
_CAPTURE = """values => {
    const s = window.semApi;
    const answer = s.set(values);
    if (!answer.ok) throw Error("Invalid settings");
    s.stream(false);
    if (!s.step(0.05).ok) throw Error("Failed to settle");
    s.stream(true);
    try {
        if (!s.step(0.05).ok) throw Error("Failed to acquire");
        const lines = s.lines();
        if (lines.dropped || lines.chunks.length !== 1) throw Error("Incomplete raster");
        const r = s.readouts();
        if (r.touchAlarm || !r.beam || !r.sampleLoaded || r.scan.frozen || !r.scan.tv)
            throw Error("Invalid instrument state");
        const {t,frameTime,mag,hfw,focus,dwell,stage} = r;
        return {read: {t,frameTime,mag,hfw,focus,dwell,stage},
                chunk: lines.chunks[0], applied: answer.applied};
    } finally {s.stream(false);}
}"""


def _match(actual, expected):
    for key, value in expected.items():
        result = actual.get(key)
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            ok = result is not None and math.isclose(
                result, value, abs_tol=1e-10, rel_tol=1e-6
            )
        else:
            ok = result == value
        if not ok:
            raise RuntimeError(f"Unconfirmed instrument setting {key}")


def _pixels(chunk, quality):
    stride = 1 if quality else 2
    _match(chunk, {"bits": 16, "col0": 0, "row0": 0, "width": 1024, "rows": 768})
    if chunk.get("step", 1) != stride or chunk["settings"]["res"] != stride:
        raise RuntimeError("Detector pitch differs from requested resolution")
    plane = np.frombuffer(base64.b64decode(chunk["pixels"], validate=True), dtype="<u2")
    if plane.size != (1024 // stride) * (768 // stride):
        raise RuntimeError("Incomplete detector plane")
    return (plane.reshape(768 // stride, 1024 // stride) >> 8).astype(np.uint8)


class Standalone:
    """Local-only adapter implementing the same camera contract as Sandbox."""

    def __init__(self, folder, specimen, seed, executable_path=None):
        _validate(specimen, seed)
        self._folder = Path(folder).resolve()
        self._initial = specimen, seed
        self._executable = executable_path
        self._page = None
        self._last_frame = 0
        self.events = []
        self.stats = {
            "frames": 0,
            "opens": 0,
            "requests": 0,
            "http_s": 0,
            "engine_s": 0.0,
        }

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        if self._page is not None:
            raise RuntimeError("Camera is already open")
        for name, digest in _HASHES.items():
            if hashlib.sha256((self._folder / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unrecognized microscope asset {name}")
        url = (self._folder / "hack.html").as_uri() + "?engine"

        def handle_route(route):
            if route.request.url == _THREE:
                route.fulfill(
                    path=str(self._folder / "three.module.js"),
                    content_type="application/javascript",
                    headers={"Access-Control-Allow-Origin": "*"},
                )
            elif route.request.url == url:
                route.continue_()
            else:
                route.abort()

        with ExitStack() as stack:
            pw = stack.enter_context(sync_playwright())
            browser = pw.chromium.launch(
                executable_path=self._executable,
                args=[
                    "--enable-unsafe-swiftshader",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--disable-background-networking",
                    "--disable-dev-shm-usage",
                ],
            )
            stack.callback(browser.close)
            page = browser.new_page(
                offline=True,
                service_workers="block",
                viewport={"width": 1380, "height": 970},
            )
            page.route("**/*", handle_route)
            page.goto(url, timeout=90000)
            page.wait_for_function(
                "location.protocol === 'file:' && window.semApi?.mode === 'engine'",
                polling=100,
                timeout=40000,
            )
            self._last_frame = 0
            self._page = page
            try:
                self.switch(*self._initial)
            except Exception:
                self._page = None
                raise
            self._stack = stack.pop_all()
        self.stats["opens"] += 1
        return self

    def __exit__(self, *exc):
        self._page = None
        self._stack.close()

    def switch(self, specimen, seed):
        _validate(specimen, seed)
        if self._page is None:
            raise RuntimeError("Local camera is closed")
        settings = {
            "specimen": specimen,
            "seed": seed,
            "tilt": 0,
            "rot": 0,
            "tvScan": True,
            "fastMove": False,
        }
        ans = self._page.evaluate(
            """cfg=>{
            const s = semApi, res = s.set(cfg);
            if (!res.ok) throw Error("Cannot switch specimen");
            return {applied:res.applied,stage:s.readouts().stage};
        }""",
            settings,
        )
        _match(ans["applied"], settings)
        stage = ans["stage"]
        self._wd = self._focus = stage["wd"]
        self._x, self._y = stage["x"] * 1e6, stage["y"] * 1e6
        self._width = 127000 / 300
        self._stig = {"stigX": 0.0, "stigY": 0.0}

    def acquire(self, x_um=None, y_um=None, hfw_um=None, quality=False, tilt_deg=0):
        if self._page is None:
            raise RuntimeError("Local camera is closed")
        start = time.perf_counter()
        x = self._x if x_um is None else float(x_um)
        y = self._y if y_um is None else float(y_um)
        hfw = self._width if hfw_um is None else float(hfw_um)
        if not (
            abs(x) <= 600.00001
            and abs(y) <= 600.00001
            and 1.53 <= hfw <= 1270.00001
            and abs(tilt_deg) <= 45
            and 0.00305 <= self._wd <= 0.04
            and (not tilt_deg or self._wd >= 0.006)
        ):
            raise ValueError("Invalid stage, tilt or field of view")
        target = dict(
            hv=1000 if hfw <= 5.1 else 15000,
            detector="etd",
            contrast=50,
            brightness=0,
            tvres="1024x768" if quality else "512x384",
            tvScan=True,
            dwell=1.15e-6 if quality else 0.30e-6,
            focus=self._focus,
            stageX=x * 1e-6,
            stageY=y * 1e-6,
            tilt=math.radians(tilt_deg),
            rot=0,
            mag=round(127000 / hfw),
            **self._stig,
        )
        data = self._page.evaluate(_CAPTURE, target)
        _match(data["applied"], target)
        read, chunk = data["read"], data["chunk"]
        if chunk["frame"] <= self._last_frame:
            raise RuntimeError("Stale frame")
        _match(
            chunk["settings"],
            {
                k: v
                for k, v in target.items()
                if k not in {"tvres", "tvScan", "stigX", "stigY"}
            },
        )
        _match(read, {k: target[k] for k in ("mag", "focus", "dwell")})
        _match(
            read["stage"],
            dict(x=target["stageX"], y=target["stageY"], tilt=target["tilt"]),
        )
        _match(read, {"hfw": 0.127 / target["mag"]})
        gray = _pixels(chunk, quality)
        self._last_frame = chunk["frame"]
        self._x = read["stage"]["x"] * 1e6
        self._y = read["stage"]["y"] * 1e6
        self._width = read["hfw"] * 1e6
        elapsed = time.perf_counter() - start
        self.stats["frames"] += 1
        self.stats["engine_s"] += 0.10
        self.events.append(dict(op="local_tv", frame=self._last_frame, wall_s=elapsed))
        return dict(
            gray=gray,
            x_um=self._x,
            y_um=self._y,
            hfw_um=self._width,
            pixel_um=self._width / gray.shape[1],
            tilt_deg=math.degrees(read["stage"]["tilt"]),
            focus_mm=read["focus"] * 1000,
            hv=target["hv"],
            readouts=read,
            wall_s=elapsed,
            **self._stig,
        )

    def fine_focus(self, x, y):
        from .instrument import focus_series

        return focus_series(self, x, y)

    def align(self, stig=False):
        """Run the same pixel-based bracket as the remote sandbox adapter."""
        from .instrument import align_camera

        return align_camera(self, stig=stig)
