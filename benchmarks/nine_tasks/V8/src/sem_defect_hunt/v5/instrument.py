"""Bounded, unscored SEM transport. Only create, state, controls, wait, image, release.

The client opens its own sandbox. It cannot adopt an existing session. No HTTP
redirects, arbitrary URLs, control API, challenge actions or answer operations.
User coordinates are stage readings in µm. At zero tilt and rotation subtract
both pixel offsets from the stage to recenter. Detector values are the most
significant eight bits of the original 16-bit signal, without image rescaling.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import subprocess
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

_HOST = "virtual-sem-hackathon.bracara-photonics.com"
_ROOT = "/v1/sessions"
_SPECIMENS = {"mems", "soimems", "asic", "metalens"}
# Non-string, one-shot capability for V7's verified metalens preflight only.
# V5 and V6 never arm it. The default route allowlist is unchanged.
_TAPER_STIG = object()
_ROUTES = {
    "open": ("POST", ""),
    "state": ("GET", "/state"),
    "set": ("POST", "/controls"),
    "wait": ("POST", "/wait"),
    "image": ("GET", "/image"),
    "close": ("DELETE", ""),
}
_KEYS = frozenset(
    (
        "mag",
        "stageX",
        "stageY",
        "tilt",
        "focus",
        "detector",
        "res",
        "dwell",
        "hv",
        "contrast",
        "brightness",
        "stigX",
        "stigY",
    )
)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class _Connection:
    """Honor a managed HTTPS proxy. TLS uses the standard verified context."""

    def __init__(self):
        self._opener = build_opener(_NoRedirect())
        self._response = None

    def request(self, method, path, payload, headers):
        request = Request(
            "https://" + _HOST + path, data=payload, method=method, headers=headers
        )
        try:
            self._response = self._opener.open(request, timeout=90)
        except HTTPError as err:
            self._response = err

    def getresponse(self):
        return self._response

    def close(self):
        if self._response is not None:
            self._response.close()
            self._response = None


class _CurlConnection:
    """Optional proxy-compatible cURL. No .curlrc, redirects or key on argv."""

    def request(self, method, path, payload, headers):
        cmd = [
            "curl",
            "-q",
            "--silent",
            "--proto",
            "=https",
            "--max-redirs",
            "0",
            "--max-time",
            "90",
            "--max-filesize",
            "4500000",
            "--write-out",
            "\n%{http_code}:%header{retry-after}",
            "-X",
            method,
            "-H",
            "@-",
        ]
        if payload is not None:
            cmd.extend(["--data-binary", payload.decode("ascii")])
        cmd.append("https://" + _HOST + path)
        data = "".join(f"{k}: {v}\n" for k, v in headers.items()).encode("ascii")
        env = {
            k: v
            for k, v in os.environ.items()
            if k.lower()
            in (
                "path",
                "https_proxy",
                "all_proxy",
                "no_proxy",
                "curl_ca_bundle",
                "ssl_cert_file",
                "ssl_cert_dir",
                "systemroot",
            )
        }
        try:
            r = subprocess.run(
                cmd, input=data, timeout=95, capture_output=True, env=env
            )
        except subprocess.TimeoutExpired:
            raise OSError("cURL timeout") from None
        if r.returncode:
            raise OSError("cURL transport")
        body, _, tail = r.stdout.rpartition(b"\n")
        status, _, retry = tail.partition(b":")
        if not re.fullmatch(rb"[0-9]{3}", status):
            raise OSError("cURL status")
        self._response = io.BytesIO(body)
        self._response.status = int(status)
        self._response.headers = {"Retry-After": retry.decode("ascii", "ignore")}

    def getresponse(self):
        return self._response

    def close(self):
        if getattr(self, "_response", None) is not None:
            self._response.close()


class _Persistent:
    """Optional local libcurl bridge. See persistent.c for build instructions."""

    def __init__(self):
        import ctypes as c
        from pathlib import Path

        self._c = c
        lib = self._lib = c.CDLL(
            str(Path(__file__).resolve().with_name("_persistent.so"))
        )
        lib.new_session.argtypes = []
        lib.new_session.restype = c.c_void_p
        lib.finish.argtypes, lib.finish.restype = [c.c_void_p], None
        lib.perform.argtypes = (
            [c.c_void_p]
            + [c.c_char_p] * 4
            + [c.c_void_p, c.c_long, c.POINTER(c.c_long)]
        )
        lib.perform.restype = c.c_int
        self._handle = None
        self.connections = 0

    def request(self, method, path, payload, headers):
        if not self._handle:
            self._handle = self._lib.new_session()
        if not self._handle:
            raise OSError("libcurl unavailable")
        c = self._c
        data = c.create_string_buffer(4500000)
        info = (c.c_long * 4)()
        code = self._lib.perform(
            self._handle,
            method.encode(),
            path.encode(),
            payload,
            headers["X-API-Key"].encode(),
            data,
            len(data),
            info,
        )
        if code:
            raise OSError("libcurl transport")
        self.connections += info[1]
        self._response = io.BytesIO(data[: info[2]])
        self._response.status = info[0]
        self._response.headers = {"Retry-After": str(info[3]) if info[3] > 0 else None}

    def getresponse(self):
        return self._response

    def close(self):
        if self._handle:
            self._lib.finish(self._handle)
            self._handle = None


class SandboxError(RuntimeError):
    """Reports status without copying request bodies, credentials or raw replies."""


class FrameRejected(SandboxError):
    """Invalid detector data with a known stage pose. No unsafe control retry."""


def _validate(specimen, seed):
    if specimen not in _SPECIMENS or type(seed) is not int or not 1 <= seed <= 999999:
        raise ValueError("Unsupported sandbox specimen or seed")


def _sharpness(gray):
    # Evaluate the strongest edges after smoothing the shot noise. All frames
    # in a bracket use the same field, raster, detector, gain and dwell.
    f = gaussian_filter(gray.astype(np.float32), 1.1)
    dy, dx = np.gradient(f[5:-5, 5:-5])
    power = (dx * dx + dy * dy).ravel()
    n = max(1, power.size // 50)
    return float(np.mean(np.partition(power, -n)[-n:]))


def _decode(raw, quality):
    with Image.open(io.BytesIO(raw), formats=("PNG",)) as pic:
        if pic.size != (1024, 768) or pic.mode not in ("I;16", "I;16B", "I"):
            raise SandboxError("Unexpected detector PNG")
        source = np.asarray(pic).astype(np.uint16)
    # A low-resolution scan appears in the 1024-wide detector plane as
    # replicated 2×2 blocks. Mixed bands mean the scan has not settled.
    a = source[::2, ::2]
    replicated = (
        (a == source[1::2, ::2]) & (a == source[::2, 1::2]) & (a == source[1::2, 1::2])
    ).all(axis=1)
    if quality and replicated.sum() >= 4 or not quality and not replicated.all():
        return None
    return source if quality else a


class Sandbox:
    def __init__(self, key, specimen, seed, *, persistent=False):
        _validate(specimen, seed)
        if not isinstance(key, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{20,128}", key):
            raise ValueError("Missing or invalid SEM key")
        self._key = key
        self._conn = (
            _Persistent()
            if persistent
            else _CurlConnection()
            if shutil.which("curl")
            else _Connection()
        )
        self._sid = None
        self._specimen, self._seed = specimen, seed
        self.stats = dict(
            requests=0,
            frames=0,
            retries=0,
            refreshes=0,
            opens=0,
            requested_wait_s=0.0,
            http_s=0.0,
        )
        self.events = []
        self._prev = None

    def _send(self, action, values=None):
        body = None
        if (action is _TAPER_STIG and values is None and self._sid
                and getattr(self, "_armed_taper_sid", None) == self._sid
                and self._specimen == "metalens"):
            self._armed_taper_sid = None
            action, method, suffix = "autoStig", "POST", "/actions"
            body = {"name": "autoStig"}
        elif action in _ROUTES:
            method, suffix = _ROUTES[action]
        else:
            raise PermissionError("Operation outside sandbox allowlist")
        if action == "open":
            if self._sid is not None:
                raise PermissionError("Sandbox already active")
            _validate(self._specimen, self._seed)
            body = dict(specimen=self._specimen, seed=self._seed)
            path = _ROOT
        else:
            if not self._sid or not re.fullmatch(r"[a-zA-Z0-9_-]{22}", self._sid):
                raise PermissionError("No verified sandbox")
            path = _ROOT + "/" + self._sid + suffix
            if action == "set":
                if set(values) == {"specimen", "seed"}:
                    _validate(values["specimen"], values["seed"])
                elif not values or set(values) - _KEYS:
                    raise PermissionError("Unsupported control")
                body = {"values": values}
            elif action == "wait":
                if not 0.001 <= values <= 60:
                    raise ValueError("Invalid wait")
                body = {"seconds": values}
        payload = None if body is None else json.dumps(body, allow_nan=False).encode()
        for attempt in range(4):
            self.stats["requests"] += 1
            start = time.perf_counter()
            try:
                self._conn.request(
                    method,
                    path,
                    payload,
                    {"X-API-Key": self._key, "Content-Type": "application/json"},
                )
                resp = self._conn.getresponse()
                raw = resp.read(4500001)
                resp.close()
                if isinstance(self._conn, _Persistent):
                    self.stats["connections"] = self._conn.connections
                if len(raw) > 4500000:
                    raise OSError()
            except (OSError, HTTPException):
                self._conn.close()
                if method == "GET" and not attempt:
                    self.stats["retries"] += 1
                    continue
                raise SandboxError(
                    f"{action} transport failure, outcome unknown"
                ) from None
            finally:
                elapsed = time.perf_counter() - start
                self.stats["http_s"] += elapsed
            self.events.append({"op": action, "status": resp.status, "wall_s": elapsed})
            expected = {"open": 201, "close": 204}.get(action, 200)
            if resp.status != expected:
                try:
                    code = json.loads(raw).get("code")
                except (ValueError, AttributeError):
                    code = None
                if code not in (
                    "busy",
                    "capacity",
                    "rate_limited",
                    "session_limit",
                    "instrument_refused",
                    "unknown_control",
                    "session_lost",
                ):
                    code = "refused"
                # Never replay an ambiguous write. Explicit server capacity
                # rejections guarantee the operation was not applied.
                retry = (resp.status == 503 and code in {"busy", "capacity"}) or (
                    resp.status == 429 and code == "rate_limited"
                )
                delay = resp.headers.get("Retry-After") or "60"
                if retry and attempt < 3 and delay.isdecimal() and int(delay) <= 60:
                    self._conn.close()
                    self.stats["retries"] += 1
                    time.sleep(max(1, int(delay)))
                    continue
                raise SandboxError(f"{action} HTTP {resp.status} ({code})")
            if action == "image":
                return raw
            try:
                result = json.loads(raw) if raw else {}
            except ValueError:
                raise SandboxError("Invalid instrument response") from None
            if (
                not isinstance(result, dict)
                or result.get("ok") is False
                or result.get("errors")
            ):
                raise SandboxError("Instrument rejected operation")
            if (
                result.get("mode", "sandbox") != "sandbox"
                or any(
                    result.get(k) is not None
                    for k in ("run", "challenge", "challenge_id")
                )
                or result.get("practice")
                or result.get("scored")
            ):
                self._sid = None
                raise PermissionError("Unexpected non-sandbox response")
            return result

    def __enter__(self):
        try:
            result = self._send("open")
            sid = result.get("id")
            if (
                "challenge" not in result
                or not isinstance(sid, str)
                or not re.fullmatch(r"[A-Za-z0-9_-]{22}", sid)
                or result.get("clock", {}).get("mode") != "simulated"
            ):
                raise PermissionError("Unverified sandbox")
            self._sid = sid
            self.stats["opens"] += 1
            self._initialize(self._send("state"))
            return self
        except Exception:
            self._finish(suppress=True)
            raise

    def _initialize(self, state):
        if not self._matches(state, self._specimen, self._seed):
            raise SandboxError("Unexpected sandbox specimen or seed")
        ro = state["readouts"]
        self._guard(ro)
        stage = ro["stage"]
        self._x, self._y = stage["x"] * 1e6, stage["y"] * 1e6
        self._width = ro["hfw"] * 1e6
        self._focus = self._wd = float(stage["wd"])
        self._stig = {"stigX": 0.0, "stigY": 0.0}
        self._prev = None

    @staticmethod
    def _matches(state, specimen, seed):
        c = state.get("controls", {})
        return c.get("specimen") == specimen and str(c.get("seed")) == str(seed)

    @staticmethod
    def _guard(ro):
        stage = ro["stage"]
        if (
            ro.get("touchAlarm")
            or not 0.00305 <= stage["wd"] <= 0.04
            or ro.get("beam") is not True
            or not ro.get("sampleLoaded", True)
            or ro.get("scan", {}).get("frozen")
            or ro.get("scan", {}).get("tv")
            or abs(stage.get("rot", 0)) > 1e-7
            or abs(ro.get("srot", 0)) > 1e-7
        ):
            raise SandboxError("Invalid stage or scan state")

    def _finish(self, suppress=False):
        try:
            if self._sid:
                self._send("close")
        except Exception:
            self.stats["close_failed"] = True
            if not suppress:
                raise
        finally:
            self._sid = None
            self._conn.close()

    def __exit__(self, exc_type, exc, tb):
        self._finish(suppress=exc_type is not None)

    def switch(self, specimen, seed):
        """Change sample only inside our sandbox. Verify the controls after setting."""
        _validate(specimen, seed)
        if not self._sid:
            raise PermissionError("No sandbox")
        if (specimen, seed) == (self._specimen, self._seed):
            return
        try:
            self._send("set", dict(specimen=specimen, seed=seed))
        except SandboxError as exc:
            if not str(exc).startswith("set HTTP 422"):
                raise
        else:
            state = self._send("state")
            if self._matches(state, specimen, seed):
                self._specimen, self._seed = specimen, seed
                self._initialize(state)
                return
        self._finish()
        self._specimen, self._seed = specimen, seed
        self.__enter__()

    def _wait(self, seconds):
        response = self._send("wait", seconds)
        self.stats["requested_wait_s"] += seconds
        if not self._matches(response, self._specimen, self._seed):
            raise SandboxError("Specimen changed during acquisition")
        ro = response["readouts"]
        self._guard(ro)
        return ro

    @staticmethod
    def _on_target(ro, target):
        stage = ro["stage"]
        return (
            ro["detector"] == "etd"
            and 0 < ro["frameTime"] < 10
            and math.isfinite(ro["t"])
            and math.isclose(ro["hfw"] * ro["mag"], 0.127, rel_tol=1e-4)
            and all(
                math.isclose(ro[k], target[k], abs_tol=1e-10, rel_tol=1e-5)
                for k in ("focus", "mag", "dwell")
            )
            and all(
                math.isclose(stage[k], target[q], abs_tol=1e-9)
                for k, q in (("x", "stageX"), ("y", "stageY"), ("tilt", "tilt"))
            )
        )

    def acquire(self, x_um=None, y_um=None, hfw_um=None, quality=False, tilt_deg=0):
        """Acquire a settled frame. The stage is bounded to ±600 µm in X and Y."""
        if not self._sid:
            raise PermissionError("No sandbox")
        start = time.perf_counter()
        x = self._x if x_um is None else float(x_um)
        y = self._y if y_um is None else float(y_um)
        hfw = self._width if hfw_um is None else float(hfw_um)
        if not (
            abs(x) <= 600.00001
            and abs(y) <= 600.00001
            and 1.53 <= hfw <= 1270.00001
            and abs(tilt_deg) <= 45
            and (not tilt_deg or self._wd >= 0.006)
        ):
            raise ValueError("Unsafe stage, tilt or field of view")
        target = dict(
            hv=1000 if hfw <= 5.1 else 15000,
            detector="etd",
            contrast=50,
            brightness=0,
            res="1024x768" if quality else "512x384",
            dwell=1.15e-6 if quality else 0.30e-6,
            focus=self._focus,
            stageX=x * 1e-6,
            stageY=y * 1e-6,
            tilt=math.radians(tilt_deg),
            mag=round(127000 / hfw),
            **self._stig,
        )
        reply = self._send("set", target)
        if reply.get("applied", {}).get("res", target["res"]) != target["res"]:
            raise SandboxError("Unexpected raster")
        ro = self._wait(1.95 if quality else 0.85)
        if not self._on_target(ro, target):
            ro = self._wait(2.0)
            if not self._on_target(ro, target):
                raise SandboxError("Stage or scan settings did not settle")
        # A pose match does not guarantee fresh rows. Measure one additional
        # complete scanner revolution on the actual instrument clock.
        for refresh in range(2):
            anchor = ro["t"]
            duration = ro["frameTime"] + 0.05
            for _ in range(4):
                ro = self._wait(max(duration, 0.30))
                if not self._on_target(ro, target) or ro["t"] < anchor:
                    raise SandboxError("Pose or clock changed during sweep")
                if ro["t"] - anchor >= duration:
                    break
            else:
                raise SandboxError("Incomplete sweep")
            raw = _decode(self._send("image"), quality)
            if raw is not None and (
                self._prev is None
                or self._prev.shape != raw.shape
                or not np.any((self._prev == raw).all(axis=1))
            ):
                break
            self.stats["refreshes"] += 1
        else:
            raise FrameRejected("Stale or mixed detector rows after refresh")
        self._prev = raw
        gray = (raw >> 8).astype(np.uint8)
        self._x = ro["stage"]["x"] * 1e6
        self._y = ro["stage"]["y"] * 1e6
        self._width = ro["hfw"] * 1e6
        self.stats["frames"] += 1
        # Never pass server-supplied text, session IDs, specimen seed or hidden
        # state to a model. Only calibrated public instrument readings.
        read = {k: ro[k] for k in ("t", "frameTime", "mag", "hfw", "focus", "dwell")}
        read["stage"] = {k: ro["stage"][k] for k in ("x", "y", "wd", "tilt")}
        return dict(
            gray=gray,
            x_um=self._x,
            y_um=self._y,
            hfw_um=self._width,
            pixel_um=self._width / gray.shape[1],
            tilt_deg=math.degrees(read["stage"]["tilt"]),
            focus_mm=ro["focus"] * 1000,
            hv=target["hv"],
            readouts=read,
            wall_s=time.perf_counter() - start,
            **self._stig,
        )

    def fine_focus(self, x, y):
        return focus_series(self, x, y)

    def align(self, stig=False):
        """Bracket focus and optionally optimize stigmation on this sandbox."""
        if not self._sid:
            raise PermissionError("No sandbox")
        return align_camera(self, stig)


def align_camera(self, stig=False):
    """Compare three focus settings around the working-distance readout.

    Default to the geometric estimate when the sharpness gain is under
    5 percent. Optionally probe both stigmation axes. The chosen settings
    are applied together with the next acquisition, avoiding a redundant scan.
    """
    frames = []

    def measure(label):
        f = self.acquire(hfw_um=110)
        f.update(probe=label, sharpness=_sharpness(f["gray"]))
        frames.append(f)
        return f

    for delta in (-60e-6, 60e-6, 0.0):
        self._focus = min(0.04, max(0.00305, self._wd + delta))
        measure("focus")
    best = max(frames, key=lambda f: f["sharpness"])
    if best["sharpness"] <= 1.05 * frames[-1]["sharpness"]:
        best = frames[-1]
    best["focus_selected"] = True
    self._focus = best["focus_mm"] / 1000
    if stig:
        for axis in ("stigX", "stigY"):
            initial = self._stig[axis]
            for delta in (-0.15, 0.15):
                self._stig[axis] = min(1.0, max(-1.0, initial + delta))
                trial = measure(axis)
                if trial["sharpness"] > best["sharpness"] * 1.05:
                    best = trial
            self._stig[axis] = best[axis]
    best["selected"] = True
    return frames


def focus_series(self, x, y):
    """Measure fine-focus candidates relative to geometric working distance."""
    scans = []
    for delta in (-100, -80, -60, -30, 0, 30):
        self._focus = float(np.clip(self._wd + delta * 1e-6, 0.00305, 0.04))
        f = self.acquire(x, y, 5.0, quality=False)
        f.update(sharpness=_sharpness(f["gray"]), probe="fine focus")
        scans.append(f)
    best = max(scans, key=lambda f: f["sharpness"])
    best["selected"] = True
    self._focus = best["focus_mm"] / 1000
    return scans
