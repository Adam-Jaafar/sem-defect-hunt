"""Live/offline session adapters, schema inspection, and charging recovery guards."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from .kinematics import safe_wd_guard

_T = TypeVar("_T")


def call_with_503_retry(fn: Callable[[], _T], max_attempts: int = 8, base_delay_s: float = 2.0) -> _T:
    """Retry transient HTTP 503 ('server busy') or read-timeout errors from the simulator pool."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            status = getattr(exc, "status", None)
            is_timeout = "timeout" in type(exc).__name__.lower()
            if (status == 503 or is_timeout) and attempt + 1 < max_attempts:
                time.sleep(min(12.0, base_delay_s * (1.4 ** attempt)))
                continue
            raise
    raise RuntimeError("Unreachable retry state")


class RetryingSession:
    """Proxy around `semtwin.Session` handling 503/timeout retries and fresh post-`set` frame flush."""

    _FLUSH_KEYS = frozenset(
        {
            "stageX",
            "stageY",
            "mag",
            "tilt",
            "rot",
            "srot",
            "bsX",
            "bsY",
            "focus",
            "stigX",
            "stigY",
            "hv",
            "detector",
            "res",
            "dwell",
            "lowVac",
            "pres",
            "reduced",
        }
    )

    def __init__(
        self,
        inner: Any,
        max_attempts: int = 8,
        base_delay_s: float = 2.0,
        settle_frames: float = 2.0,
        settle_margin_s: float = 0.35,
    ) -> None:
        self._inner = inner
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._settle_frames = float(settle_frames)
        self._settle_margin_s = float(settle_margin_s)
        self._dirty = True
        self._frame_time: float | None = None
        self.last_controls: dict[str, Any] = {}
        self.last_readouts: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _call(self, fn: Callable[[], _T]) -> _T:
        return call_with_503_retry(fn, max_attempts=self._max_attempts, base_delay_s=self._base_delay_s)

    def schema(self) -> Any:
        return self._call(self._inner.schema)

    def get(self) -> Any:
        ctl = self._call(self._inner.get)
        if isinstance(ctl, dict):
            self.last_controls.update(ctl)
        return ctl

    def set(self, **values: Any) -> Any:
        res = self._call(lambda: self._inner.set(**values))
        self.last_controls.update(values)
        if any(k in self._FLUSH_KEYS for k in values):
            self._dirty = True
        if any(k in values for k in ("res", "dwell", "tvScan", "reduced", "rsize")):
            self._frame_time = None
        return res

    def act(self, name: str) -> Any:
        self._dirty = True
        return self._call(lambda: self._inner.act(name))

    def readouts(self) -> Any:
        ro = self._call(self._inner.readouts)
        if isinstance(ro, dict):
            self.last_readouts = dict(ro)
            if "frameTime" in ro:
                self._frame_time = float(ro["frameTime"])
        return ro

    def state(self) -> Any:
        st = self._call(self._inner.state)
        if isinstance(st, dict):
            if isinstance(st.get("controls"), dict):
                self.last_controls.update(st["controls"])
            if isinstance(st.get("readouts"), dict):
                self.last_readouts = dict(st["readouts"])
        return st

    def wait(self, seconds: float) -> Any:
        return self._call(lambda: self._inner.wait(seconds))

    def acquire(self, *args: Any, **kwargs: Any) -> Any:
        # On live semtwin sessions, flush >= settle_frames full frame times after stage/mag/scan
        # changes because the continuous raster scan buffer can lag one frame after `set()`.
        if (
            self._dirty
            and hasattr(self._inner, "wait")
            and hasattr(self._inner, "image")
            and hasattr(self._inner, "readouts")
        ):
            ft = self._frame_time
            if ft is None:
                ro0 = self.readouts()
                ft = float(ro0.get("frameTime", 0.35))
            clock = getattr(self._inner, "clock", None)
            if isinstance(clock, dict) and clock.get("mode") == "simulated":
                dt = min(60.0, self._settle_frames * ft + self._settle_margin_s)
                wait_resp = self._call(lambda: self._inner.wait(dt))
                ro = wait_resp.get("readouts") if isinstance(wait_resp, dict) else None
                ctl = wait_resp.get("controls") if isinstance(wait_resp, dict) else None
                if isinstance(ctl, dict):
                    self.last_controls.update(ctl)
                if isinstance(ro, dict):
                    self.last_readouts = dict(ro)
                    if "frameTime" in ro:
                        self._frame_time = float(ro["frameTime"])
                img = self._call(self._inner.image)
                self._dirty = False
                return img, ro
        res = self._call(lambda: self._inner.acquire(*args, **kwargs))
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
            self.last_readouts = dict(res[1])
        self._dirty = False
        return res

    def image(self) -> Any:
        return self._call(self._inner.image)

    def submit(self, **kwargs: Any) -> Any:
        return self._call(lambda: self._inner.submit(**kwargs))

    def give_up(self) -> Any:
        return self._call(self._inner.give_up)

    def close(self) -> Any:
        return self._call(self._inner.close)


@dataclass(frozen=True)
class SessionCapabilities:
    """Unlocked controls and actions reported by `session.schema()`."""

    allowed_controls: frozenset[str] | None
    allowed_actions: frozenset[str]

    @classmethod
    def from_session(cls, session: Any) -> SessionCapabilities:
        """Query `session.schema()` if available (returns permissive caps for offline mocks)."""
        if not hasattr(session, "schema"):
            return cls(allowed_controls=None, allowed_actions=frozenset())
        schema = session.schema()
        ctrl_entries = schema.get("controls", []) if isinstance(schema, dict) else []
        act_entries = schema.get("actions", []) if isinstance(schema, dict) else []
        controls = frozenset(str(c["key"]) for c in ctrl_entries if isinstance(c, dict) and "key" in c)
        actions = frozenset(str(a) for a in act_entries)
        return cls(allowed_controls=controls, allowed_actions=actions)

    def can_set(self, key: str) -> bool:
        return self.allowed_controls is None or key in self.allowed_controls

    def can_act(self, action: str) -> bool:
        return action in self.allowed_actions


def read_controls_and_readouts(session: Any, cached_ro: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return `(controls, readouts)` uniformly across `semtwin.Session` and offline mocks."""
    if cached_ro is not None and isinstance(getattr(session, "last_controls", None), dict) and session.last_controls:
        return dict(session.last_controls), dict(cached_ro)
    if hasattr(session, "state"):
        st = session.state()
        return dict(st.get("controls", {})), dict(st.get("readouts", {}))

    controls = dict(session.get()) if hasattr(session, "get") else dict(getattr(session, "controls", {}))
    if cached_ro is not None:
        ro = dict(cached_ro)
    elif hasattr(session, "readouts"):
        ro = dict(session.readouts())
    else:
        ro = {}
    return controls, ro


def extract_focus_wd(controls: dict[str, Any], readouts: dict[str, Any]) -> float:
    """Safely obtain stage working distance (eucentric focus anchor) or focus [m] >= 3.05 mm."""
    stage = readouts.get("stage", {})
    if isinstance(stage, dict) and "wd" in stage and stage["wd"] is not None:
        return safe_wd_guard(float(stage["wd"]))
    if "focus" in controls and controls["focus"] is not None:
        return safe_wd_guard(float(controls["focus"]))
    if "focus" in readouts and readouts["focus"] is not None:
        return safe_wd_guard(float(readouts["focus"]))
    return 0.010


def safe_set(session: Any, caps: SessionCapabilities | None = None, **values: Any) -> dict[str, Any]:
    """Set only unlocked controls and swallow HTTP 422 instrument refusals safely."""
    filtered = {k: v for k, v in values.items() if caps is None or caps.can_set(k)}
    if not filtered:
        return {"ok": True, "applied": {}, "errors": {}}
    try:
        res = session.set(**filtered)
        return res if isinstance(res, dict) else {"ok": True, "applied": filtered}
    except Exception as exc:
        # Handle semtwin.TwinError(422) without introducing a hard dependency on semtwin at import time.
        if getattr(exc, "status", None) == 422:
            return {"ok": False, "applied": {}, "errors": {"422": str(exc)}}
        raise


def compatible_detector(preferred: str, low_vac: bool) -> str:
    """Enforce hardware vacuum compatibility (ETD/In-lens=HiVac only, LVD=LoVac only, BSD=both)."""
    pref = preferred.lower()
    if low_vac:
        return "bse" if pref in ("bse", "bsd") else "lvd"
    if pref == "lvd":
        return "etd"
    return "bse" if pref == "bsd" else pref


def ensure_uncharged(
    session: Any,
    caps: SessionCapabilities,
    readouts: dict[str, Any],
    preferred_detector: str = "etd",
) -> tuple[dict[str, Any], bool]:
    """Mitigate charging via low landing energy (1.5 kV) or LoVac + LVD/BSD if ro['charging'] is True.

    Returns `(updated_readouts, mitigated_flag)`.
    """
    if not bool(readouts.get("charging", False)):
        low_vac = bool(readouts.get("lowVac", False))
        det = compatible_detector(preferred_detector, low_vac=low_vac)
        safe_set(session, caps, detector=det)
        return readouts, False

    # Step 1: Drop landing energy to 1.50 kV (proven on Dielectric SiO2: 34.4% -> 3.4% saturation)
    if caps.can_set("hv"):
        safe_set(session, caps, hv=1500.0)
        if caps.can_act("clearHistory"):
            try:
                session.act("clearHistory")
            except Exception:
                pass
        _, ro = session.acquire()
        if not bool(ro.get("charging", False)):
            det = compatible_detector(preferred_detector, low_vac=bool(ro.get("lowVac", False)))
            safe_set(session, caps, detector=det)
            return ro, True
        readouts = ro

    # Step 2: Switch to LoVac (53-67 Pa ~ 0.4-0.5 Torr) + LVD/BSD (proven on Diffractive Optics)
    if caps.can_set("lowVac"):
        det = compatible_detector(preferred_detector, low_vac=True)
        safe_set(session, caps, lowVac=True, pres=60.0, detector=det)
        if caps.can_act("clearHistory"):
            try:
                session.act("clearHistory")
            except Exception:
                pass
        _, ro = session.acquire()
        return ro, True

    return readouts, False
