"""A single optional instrument action on a newly opened, unscored metalens."""

import math
import time

from ..v5.instrument import SandboxError, _TAPER_STIG
from ..v6.optics import Sandbox


class TaperSandbox(Sandbox):
    """Keep V6 transport, stage, readback, and sandbox checks in force."""

    _owned_taper_sid = None
    _armed_taper_sid = None

    def __enter__(self):
        super().__enter__()
        self._owned_taper_sid = self._sid
        return self

    def _finish(self, suppress=False):
        self._owned_taper_sid = self._armed_taper_sid = None
        return super()._finish(suppress=suppress)

    def _taper_state(self):
        if (
            not self._sid
            or self._sid != self._owned_taper_sid
            or self._specimen != "metalens"
        ):
            raise PermissionError("Need an owned, verified metalens sandbox")
        state = self._send("state")
        if (
            state.get("id", self._sid) != self._sid
            or state.get("clock", {}).get("mode", "simulated") != "simulated"
        ):
            self._sid = None
            raise PermissionError("Sandbox identity or clock changed")
        if not self._matches(state, self._specimen, self._seed):
            raise SandboxError("Unexpected specimen or seed")
        ro = state["readouts"]
        self._guard(ro)
        if not math.isclose(ro["stage"]["wd"], self._wd, abs_tol=1e-8):
            raise SandboxError("Working distance changed")
        return state["controls"]

    def prepare_taper(self):
        """Preserve automatic stigmation through the subsequent detail exposure."""
        start = time.perf_counter()
        self._taper_state()
        self._armed_taper_sid = self._sid
        try:
            response = self._send(_TAPER_STIG)
        finally:
            self._armed_taper_sid = None
        if response.get("ok") is not True:
            raise SandboxError("Automatic stigmation not confirmed")
        controls = self._taper_state()
        values = {k: controls.get(k) for k in ("stigX", "stigY")}
        if any(
            type(v) not in (int, float) or not -1 <= v <= 1 for v in values.values()
        ):
            raise SandboxError("Invalid stigmator readback")
        self._stig = values
        elapsed = time.perf_counter() - start
        self.stats["taper_prepare_s"] = self.stats.get("taper_prepare_s", 0.0) + elapsed
        return dict(wall_s=elapsed, **values)


def full_tick(seconds):
    """Round requested simulated time up, preserving all exposure checks."""
    if not math.isfinite(seconds) or not 0.001 <= seconds <= 60:
        raise ValueError("Invalid simulated interval")
    return max(seconds, min(60.0, math.ceil(seconds * 20.0 - 1e-10) / 20.0))


class TickSandbox(TaperSandbox):
    """Only change the request duration. Still require a full elapsed sweep."""

    def _wait(self, seconds):
        requested = seconds if self._first_wait else full_tick(seconds)
        reading = super()._wait(requested)
        # Do not log raw readouts, session ID or other remote content.
        if self.events and self.events[-1].get("op") == "wait":
            self.events[-1].update(
                requested_s=requested,
                clock_s=float(reading["t"]),
                sweep_s=float(reading["frameTime"]),
            )
        return reading
