"""Adapter from a live semtwin session to the alignment controllers' session protocol.

The controllers (`ColumnCalibrator`, `DirectionalSplitCalibrator`, and `optimize_sem`
through `capture_from_session`) expect `set(**controls)` and `acquire() -> (image,
readouts)`. The live server differs from the offline mocks in four ways that this
adapter handles:

* `image()` is always 768 x 1024. At a reduced scan resolution each scanned value
  fills a block (4 x 4 at 256 x 192). The adapter returns the native-resolution
  frame (block mean), so image statistics match the scan resolution.
* A frame acquired right after a write may still contain rows scanned with the old
  settings. After any write the adapter waits `settle_frames` extra frame times
  before the counted frame (Adam's live finding: 2 x frameTime + 0.35 s).
* Read-outs do not contain stigX, stigY, brightness or contrast. The adapter merges
  the control values returned by `wait` into the read-out dict, so readbacks are
  confirmed values, not echoes of the request.
* `fastMove` degrades scans to block mode; the adapter switches it off.

It also counts frames, writes and requests, and tracks the instrument clock, so a
run can be costed the way the challenge budgets count it (writes = set/act/submit).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

try:  # semtwin talks HTTP through httpx; transport errors (timeouts, resets) are retried
    from httpx import TransportError as _TransportError
except ImportError:  # pragma: no cover - offline use without httpx
    class _TransportError(Exception):
        pass

from .image_control import Frame, Settings

_TO_SERVER = {"focus_m": "focus", "brightness": "brightness", "contrast": "contrast",
              "stig_x": "stigX", "stig_y": "stigY"}
_SCAN_KEYS = {"res", "dwell", "mag", "hv", "spot", "detector", "fastMove", "reduced", "rsize",
              # Stage moves too: practice run, the frame right after a 280 um move back to the start
              # field mixed rows from both fields (settle_frames = 0).
              "stageX", "stageY", "stageZ", "rot", "tilt"}


def native_frame(image: np.ndarray, res: str) -> np.ndarray:
    """Block-mean a 768 x 1024 server frame down to the scan resolution `res` ('WxH')."""
    w, h = (int(v) for v in str(res).lower().split("x"))
    a = np.asarray(image)
    k = a.shape[1] // w
    if k <= 1:
        return a
    if a.shape[0] // h != k:
        raise ValueError(f"Frame {a.shape} does not match scan resolution {res}")
    return a[:h * k, :w * k].reshape(h, k, w, k).mean((1, 3)).round().astype(a.dtype)


@dataclass
class Cost:
    frames: int = 0
    writes: int = 0
    requests: int = 0
    sim_s: float = 0.0
    wall_s: float = 0.0


@dataclass
class LiveAlignmentSession:
    """Wrap a semtwin `Session` (or `SandboxSession`) for the alignment controllers.

    Args:
        session: A semtwin session with set/get/wait/image/readouts.
        settle_frames: Extra frame times to wait after a write before the counted frame.
        scan_settle_frames: Minimum extra frame times after a scan change (mag, res, dwell, ...) or a
            stage move.
            Sandbox: with no extra wait, the first frame after a magnification change mixed
            old and new scans (median off by ~10 %, sharpness inflated by up to ~75 % when the
            exposure changed at the same time); one extra frame time removed it.
        margin_s: Extra instrument time added to every acquire.
        retries: Retries on HTTP 429/503 (honouring Retry-After) and on transport errors
            such as read timeouts (practice run: one `wait` got no reply within the client's
            120 s timeout while the server was busy). Retrying is safe because every request
            the controllers send is idempotent: absolute control values, read-outs and waits.
    """

    session: Any
    settle_frames: float = 1.0
    scan_settle_frames: float = 1.0
    margin_s: float = 0.35
    retries: int = 4
    cost: Cost = field(default_factory=Cost)
    _dirty: bool = True
    _scan_dirty: bool = True
    _frame_time: float | None = None
    _controls: dict = field(default_factory=dict)
    _t: float | None = None

    # -- plumbing ---------------------------------------------------------
    def _call(self, fn: Callable, *args, **kwargs):
        for attempt in range(self.retries + 1):
            try:
                self.cost.requests += 1
                return fn(*args, **kwargs)
            except _TransportError:
                if attempt == self.retries:
                    raise
                time.sleep(2.0 * (attempt + 1))
            except Exception as exc:  # semtwin.TwinError carries status / retry_after
                status = getattr(exc, "status", None)
                if status not in (429, 503) or attempt == self.retries:
                    raise
                time.sleep(float(getattr(exc, "retry_after", None) or 1.0))
        raise RuntimeError("unreachable")

    def _refresh(self) -> None:
        st = self._call(self.session.state)
        self._controls = dict(st["controls"])
        self._frame_time = float(st["readouts"]["frameTime"])
        self._t = float(st["readouts"]["t"])

    # -- protocol used by the controllers ---------------------------------
    def set(self, **controls: Any) -> dict:
        if not controls:
            return {"ok": True, "applied": {}}
        w0 = time.time()
        out = self._call(self.session.set, **controls)
        self.cost.writes += 1
        self.cost.wall_s += time.time() - w0
        self._dirty = True
        if _SCAN_KEYS & set(controls):
            self._frame_time = None
            self._scan_dirty = True
        errors = out.get("errors") if isinstance(out, dict) else None
        if errors:
            raise ValueError(f"Instrument refused {errors}")
        return out

    def wait(self, seconds: float) -> dict:
        w = self._call(self.session.wait, min(float(seconds), 60.0))
        self._track(w)
        return w

    def acquire(self) -> tuple[np.ndarray, dict]:
        w0 = time.time()
        if self._frame_time is None:
            self._refresh()
        extra = self.settle_frames if self._dirty else 0.0
        if self._scan_dirty:
            extra = max(extra, self.scan_settle_frames)
        w = self._call(self.session.wait, min(self._frame_time * (1.0 + extra) + self.margin_s, 60.0))
        self._track(w)
        img = self._call(self.session.image)
        self._dirty = self._scan_dirty = False
        self.cost.frames += 1
        self.cost.wall_s += time.time() - w0
        readouts = {**w["readouts"], **w["controls"]}
        return native_frame(img, w["controls"]["res"]), readouts

    def get(self) -> dict:
        return dict(self._call(self.session.get))

    # -- helpers ------------------------------------------------------------
    def _track(self, w: dict) -> None:
        t = float(w["readouts"]["t"])
        if self._t is not None and t >= self._t:
            self.cost.sim_s += t - self._t
        self._t = t
        self._controls = dict(w["controls"])
        self._frame_time = float(w["readouts"]["frameTime"])

    def reset_cost(self) -> None:
        self.cost = Cost()
        self._dirty = True


def capture_from_session(live: LiveAlignmentSession) -> Callable[[Settings], Frame]:
    """Capture function for `optimize_sem` / `align_directional` on a live session.

    Sends only the changed controls, then acquires one settled frame and returns the
    confirmed readbacks.
    """
    state: dict[str, Any] = {"count": 0, "current": None}

    def capture(s: Settings) -> Frame:
        current = state["current"]
        changes = {_TO_SERVER[k]: v for k, v in vars(s).items()
                   if current is None or getattr(current, k) != v}
        if changes:
            live.set(**changes)
        image, ro = live.acquire()
        state["count"] += 1
        state["current"] = s
        actual = Settings(**{k: float(ro[name]) for k, name in _TO_SERVER.items()})
        return Frame(state["count"], actual, np.asarray(image))

    return capture
