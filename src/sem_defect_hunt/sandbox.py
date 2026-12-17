"""Sandbox-only access to the virtual SEM server.

Credentials come from the environment variables ``SEMTWIN_URL`` and ``SEMTWIN_KEY``,
or from a git-ignored ``.env`` file in the repository root.

``SandboxClient`` opens unscored sandbox sessions only. It refuses, at the HTTP layer:

* every request under ``/v1/challenges`` (descriptions, start, restart, feedback), so no
  scored challenge is read, started or restarted;
* ``submit`` and ``give-up`` on any session;
* ``/v1/register`` (the team and operator are already registered);
* writes (controls, actions, wait, delete) to any session this client did not open as a
  sandbox session, so an open scored run cannot be driven by mistake.

Example:
    >>> from sem_defect_hunt.sandbox import SandboxClient
    >>> with SandboxClient() as client:
    ...     s = client.session()
    ...     img, ro = s.acquire()
    ...     s.close()
"""
from __future__ import annotations

import os
from pathlib import Path

from semtwin import Client, Session

ROOT = Path(__file__).resolve().parents[2]


class ScoredRunBlocked(RuntimeError):
    """Raised when code tries to touch a scored challenge, submit or give up."""


def load_credentials(env_file: Path = ROOT / ".env") -> tuple[str, str]:
    """Return (url, key) from the environment, falling back to ``env_file``."""
    values = {"SEMTWIN_URL": os.environ.get("SEMTWIN_URL", ""), "SEMTWIN_KEY": os.environ.get("SEMTWIN_KEY", "")}
    if not all(values.values()) and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = (part.strip() for part in line.split("=", 1))
            if name in values and not values[name]:
                values[name] = value.strip("'\"")
    url, key = values["SEMTWIN_URL"], values["SEMTWIN_KEY"]
    if not url.startswith(("http://", "https://")) or not key:
        raise RuntimeError("Set SEMTWIN_URL (http/https) and SEMTWIN_KEY in the environment or in .env")
    return url.rstrip("/"), key


class SandboxSession(Session):
    """A semtwin Session that cannot submit or give up."""

    def submit(self, **answer):  # noqa: ARG002 - signature mirrors Session.submit
        raise ScoredRunBlocked("submit is blocked: sandbox only")

    def give_up(self):
        raise ScoredRunBlocked("give_up is blocked: sandbox only")


class SandboxClient(Client):
    """A semtwin Client restricted to unscored sandbox sessions."""

    def __init__(self, url: str | None = None, key: str | None = None, timeout: float = 120.0) -> None:
        if url is None or key is None:
            url, key = load_credentials()
        super().__init__(url, key, timeout)
        self._sandbox_ids: set[str] = set()

    def __enter__(self) -> "SandboxClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _check(self, method: str, path: str) -> None:
        method = method.upper()
        path = "/" + path.split("?", 1)[0].strip("/")
        if path.startswith("/v1/challenges"):
            raise ScoredRunBlocked(f"{method} {path} is blocked: challenges are off limits")
        if path == "/v1/register":
            raise ScoredRunBlocked("register is blocked: the operator is already registered")
        parts = path.split("/")
        if len(parts) >= 4 and parts[1:3] == ["v1", "sessions"]:
            sid = parts[3]
            if parts[-1] in ("submit", "give-up"):
                raise ScoredRunBlocked(f"{method} {path} is blocked: sandbox only, never submit")
            if method != "GET" and sid not in self._sandbox_ids:
                raise ScoredRunBlocked(f"{method} {path} is blocked: session {sid} was not opened as a sandbox here")

    def request(self, method, path, **kw):
        self._check(method, path)
        return super().request(method, path, **kw)

    def start(self, challenge):  # noqa: ARG002
        raise ScoredRunBlocked("start is blocked: sandbox only")

    def challenges(self):
        raise ScoredRunBlocked("challenges are off limits")

    def challenge(self, challenge):  # noqa: ARG002
        raise ScoredRunBlocked("challenges are off limits")

    def feedback(self, *args, **kwargs):  # noqa: ARG002
        raise ScoredRunBlocked("challenges are off limits")

    def session(self, specimen=None, seed=None) -> SandboxSession:
        """Open an unscored sandbox session (``POST /v1/sessions``)."""
        s = super().session(specimen, seed)
        if s.challenge is not None:
            raise ScoredRunBlocked(f"server returned a scored session {s.id}; refusing to use it")
        self._sandbox_ids.add(s.id)
        return SandboxSession(self, s.id, s.clock)

    def sandbox_sessions(self) -> list[SandboxSession]:
        """This operator's open sandbox sessions. Scored runs are never returned."""
        out = []
        for s in super().sessions():
            if s.challenge is None:
                self._sandbox_ids.add(s.id)
                out.append(SandboxSession(self, s.id, s.clock))
        return out

    def scored_run_open(self) -> bool:
        """True if this operator has an open scored run (read-only check; the run is not touched)."""
        return any(s.challenge is not None for s in super().sessions())

    def sessions(self):
        raise ScoredRunBlocked("use sandbox_sessions(): sessions() would also return scored runs")
