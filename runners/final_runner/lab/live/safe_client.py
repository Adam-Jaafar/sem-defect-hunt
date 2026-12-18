"""Sandbox-only access to the competition server.

``SandboxClient`` wraps ``semtwin.Client`` and exposes only what sandbox work
needs. It has no route to start, restart, submit, give up or rate a
challenge, so code built on it cannot spend a scored attempt.

Rules it enforces:

* the key is read from ``~/nano_jacket/.env`` (or ``NJ_ENV_FILE``) and is
  never printed or logged;
* at most ``max_rps`` requests per second (default 10, half the server's
  limit, because the same operator key may be in use in the web viewer);
  429 rate_limited and 503 are retried after Retry-After;
* a sandbox is opened only when the operator has no open session; an
  existing session (possibly the owner's, in the viewer) is never closed;
  the sandbox we open is always closed in ``finally``;
* every request is timed and appended to a JSON-lines log.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
from PIL import Image

DEFAULT_ENV = Path(os.environ.get("NJ_ENV_FILE", Path.home() / "nano_jacket" / ".env"))


class SandboxBusy(RuntimeError):
    """The operator already has an open session; we do not touch it."""


class SessionLost(RuntimeError):
    """Our sandbox disappeared (closed by someone else, idle timeout, server)."""


class ServerDown(RuntimeError):
    """The server reports no rendering worker online; stop and wait instead of hammering it."""


def server_capacity(url: str) -> dict:
    """Public GET /v1/status (no key): {pages_total, pages_free, workers_online}."""
    import httpx

    try:
        return httpx.get(url.rstrip("/") + "/v1/status", timeout=15).json().get("capacity") or {}
    except (httpx.HTTPError, ValueError):
        return {}


def load_env(path: Path = DEFAULT_ENV) -> tuple[str, str]:
    values: dict[str, str] = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\s*([A-Z_]+)\s*=\s*(.*?)\s*$", line)
        if m:
            values[m.group(1)] = m.group(2).strip("'\"")
    url, key = values.get("SEMTWIN_URL"), values.get("SEMTWIN_KEY")
    if not url or not key or key.startswith("<"):
        raise RuntimeError(f"{path} lacks SEMTWIN_URL / SEMTWIN_KEY")
    return url, key


class SandboxClient:
    def __init__(self, env_path: Path = DEFAULT_ENV, max_rps: float = 10.0, log_path: Path | None = None,
                 timeout: float = 180.0) -> None:
        from semtwin import Client

        url, key = load_env(env_path)
        self._client = Client(url, key, timeout=timeout)
        del key
        self.url = url
        self.min_interval = 1.0 / max_rps
        self._last_send = 0.0
        self.log_path = Path(log_path) if log_path else None
        self.context: dict[str, Any] = {}
        self.records: list[dict[str, Any]] = []

    # ----------------------------------------------------------- transport
    def call(self, op: str, fn: Callable[[], Any], retries: int = 6, idempotent: bool = False) -> Any:
        """Send one logical request. 503 and 429 rate_limited are retried (the server did nothing).
        Transport errors (timeouts, dropped connections) are retried only for idempotent reads,
        because a write may have been applied before the connection failed."""
        import httpx
        from semtwin import TwinError

        for attempt in range(retries + 1):
            gap = self._last_send + self.min_interval - time.perf_counter()
            if gap > 0:
                time.sleep(gap)
            self._last_send = time.perf_counter()
            t0 = time.perf_counter()
            status, code = 200, None
            try:
                return fn()
            except TwinError as exc:
                status, code = exc.status, exc.code
                retryable = exc.status == 503 or (exc.status == 429 and code == "rate_limited")
                if exc.status == 404 and code == "session_not_found":
                    raise SessionLost(op) from exc
                if exc.status == 503 and attempt >= 1 and not server_capacity(self.url).get("workers_online"):
                    raise ServerDown(op) from exc
                if not retryable or attempt == retries:
                    raise
                time.sleep(max(exc.retry_after or 0.0, min(30.0, 2.0 * 2 ** attempt)))
            except httpx.TransportError as exc:
                status, code = -1, type(exc).__name__
                if not idempotent or attempt == retries:
                    raise
                time.sleep(min(30.0, 2.0 * 2 ** attempt))
            finally:
                self._record(op, time.perf_counter() - t0, status, code, attempt)
        raise AssertionError("unreachable")

    def _record(self, op: str, dt: float, status: int, code: str | None, attempt: int, **extra: Any) -> None:
        rec = {"op": op, "dt": dt, "status": status, "code": code, "attempt": attempt,
               "t": time.time(), **self.context, **extra}
        self.records.append(rec)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    @staticmethod
    def records_all(log_path: Path) -> list[dict]:
        """All records of the JSON-lines log, across resumed runs."""
        if not Path(log_path).exists():
            return []
        return [json.loads(line) for line in Path(log_path).read_text().splitlines() if line.strip()]

    # ------------------------------------------------------- account level
    def me(self) -> dict:
        return self.call("me", self._client.me, idempotent=True)

    def sessions(self) -> list:
        return self.call("sessions", self._client.sessions, idempotent=True)

    def wait_until_free(self, max_wait_s: float = 900.0, poll_s: float = 30.0, quiet_s: float | None = None) -> None:
        """Wait until we may open a sandbox without displacing anyone.

        Agreed rule (2026-12-15): the operator's owner may have a challenge or practice run
        open; we never touch it. We open our sandbox only when no other sandbox is open and
        the operator is below its session limit.

        Added after two clashes with Mengkun (2026-12-15): he runs tests back to back, closing one
        sandbox and opening the next within seconds. A single free poll let us take that gap and
        lock him out (one sandbox per operator). Now the operator must have shown NO session at
        all on every poll for quiet_s seconds in a row.

        The quiet time is kept across calls of one client: closing our own sandbox does not restart it, so a
        run of several sandboxes waits once, not before each. Any session seen while we poll (ours are closed
        then) restarts it; the pause between our sandboxes is the window in which the owner can start one.
        """
        quiet_s = float(getattr(self, "quiet_s", 120.0) if quiet_s is None else quiet_s)
        limits = self._limits()
        max_sessions = int(limits.get("sessions_per_operator", 1))
        max_sandboxes = int(limits.get("sandboxes_per_operator", 1))
        deadline = time.time() + max_wait_s + quiet_s
        while True:
            open_ = self.sessions()
            sandboxes = [s for s in open_ if s.challenge is None]
            if open_:
                self._free_since = None
            elif getattr(self, "_free_since", None) is None:
                self._free_since = time.time()
            free_since = getattr(self, "_free_since", None)
            if (free_since is not None and time.time() - free_since >= quiet_s
                    and len(sandboxes) < max_sandboxes and len(open_) < max_sessions):
                return
            if time.time() > deadline:
                raise SandboxBusy(f"{len(sandboxes)} sandbox(es), {len(open_)} session(s) still open "
                                  f"after {max_wait_s:.0f} s")
            time.sleep(poll_s)

    def _limits(self) -> dict:
        from semtwin import Client

        if not hasattr(self, "_limits_cache"):
            try:
                self._limits_cache = self.call("info", lambda: Client.info(self.url), idempotent=True)["limits"]
            except Exception:  # noqa: BLE001 - fall back to the strictest reading
                self._limits_cache = {"sessions_per_operator": 1, "sandboxes_per_operator": 1}
        return self._limits_cache

    @contextmanager
    def sandbox(self, specimen: str, seed: int, max_wait_s: float = 900.0) -> Iterator["Sandbox"]:
        from semtwin import TwinError

        import httpx

        raw = None
        deadline = time.time() + max_wait_s
        while raw is None:
            self.wait_until_free(max(0.0, deadline - time.time()))
            try:
                raw = self.call("open", lambda: self._client.session(specimen, seed), retries=8)
            except TwinError as exc:
                if exc.status == 429:
                    raise SandboxBusy(str(exc.code)) from exc
                if exc.status != 503 or time.time() > deadline:
                    raise
            except httpx.TransportError:
                # The server may have opened a sandbox whose reply we never got. We cannot tell it
                # from one the owner opened in the viewer, so we never close it: if one appears we
                # wait for it to go away (it expires after the idle limit) like any other session.
                if self.sessions():
                    print("open timed out and a session now exists; treating it as busy", flush=True)
                if time.time() > deadline:
                    raise
        if raw.challenge is not None:  # cannot happen for POST /v1/sessions; refuse anyway
            raise RuntimeError("refusing a non-sandbox session")
        sid = str(getattr(raw, "id", ""))[:8]          # session id prefix in the log: ours can be told from others
        self._record("opened", 0.0, 200, None, 0, sid=sid, specimen=specimen, seed=seed)
        box = Sandbox(self, raw)
        try:
            yield box
        finally:
            try:
                self.call("close", raw.close, retries=3)
                self._record("closed", 0.0, 200, None, 0, sid=sid)
            except SessionLost:
                self._record("closed", 0.0, 404, "session_lost", 0, sid=sid)


class Sandbox:
    """The sandbox session calls we use. ``acquire`` uses two requests (wait + image)."""

    def __init__(self, client: SandboxClient, raw: Any) -> None:
        self._c = client
        self._s = raw
        self.id = raw.id

    def ping(self) -> Any:
        return self._c.call("ping", lambda: self._s.client.request("GET", self._s.base + "/ping").json(), idempotent=True)

    def schema(self) -> dict:
        return self._c.call("schema", self._s.schema, idempotent=True)

    def get(self) -> dict:
        return self._c.call("get", self._s.get, idempotent=True)

    def state(self) -> dict:
        return self._c.call("state", self._s.state, idempotent=True)

    def readouts(self) -> dict:
        return self._c.call("readouts", self._s.readouts, idempotent=True)

    def set(self, op: str = "set", **values: Any) -> dict:
        return self._c.call(op, lambda: self._s.set(**values))

    def act(self, name: str) -> dict:
        return self._c.call(f"act:{name}", lambda: self._s.act(name))

    def wait(self, seconds: float, op: str = "wait") -> dict:
        return self._c.call(op, lambda: self._s.wait(min(60.0, float(seconds))))

    def image_bytes(self) -> bytes:
        return self._c.call("image", lambda: self._s.client.request("GET", self._s.base + "/image").content, idempotent=True)

    @staticmethod
    def decode(png: bytes) -> np.ndarray:
        return np.asarray(Image.open(io.BytesIO(png)), dtype=np.uint16)

    def acquire(self, frame_time: float, margin: float = 0.05) -> tuple[np.ndarray, bytes, dict]:
        """One fresh frame: wait(frame_time + margin) then GET image. Returns image, PNG bytes, wait reply."""
        reply = self.wait(frame_time + margin, op="wait_frame")
        png = self.image_bytes()
        return self.decode(png), png, reply
