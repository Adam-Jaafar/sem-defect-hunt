"""Practice-only access to the challenge track: test algorithms in practice runs, never submit.

``PracticeClient`` may start runs of **practice** challenges only and drive the runs it started. A
challenge counts as practice when its id matches ``try-hunt-*`` *and* the server lists its title as
``Practice (0 points) · ...`` (``verify_practice`` reads the track first; nothing else can be started).
It refuses, at the HTTP layer:

* ``submit`` and ``feedback`` on anything, so no answer is ever sent;
* ``restart``, except through the explicit ``restart_practice(cid)``: the user allowed restarting
  try-hunt-cone-angle for a re-test (16 Dec 2026). It restarts only a verified practice challenge;
* ``give-up``, except through the explicit ``give_up_practice(cid)``: the user allowed ending open
  practice runs to free session slots (16 Dec 2026). It ends only a run of a verified practice
  challenge that this client resumed, whose track entry is ``open`` with that same session id;
* any request (even a read) about a challenge that is not a verified practice challenge, so the
  scored ``hunt-*`` challenges (one attempt each) are never read, started or touched;
* writes to any session this client did not start (the sandbox sessions of other scripts, or a
  scored run), opening sandbox sessions, closing sessions, and ``/v1/register``.

Credentials as in :mod:`sem_defect_hunt.sandbox`.
"""
from __future__ import annotations

import re

from semtwin import Client, Session

from .sandbox import load_credentials

PRACTICE_ID = re.compile(r"^try-hunt-[a-z0-9-]+$")
PRACTICE_TITLE = "Practice (0 points)"
BLOCKED_ENDPOINTS = ("submit", "give-up", "restart", "feedback")


class PracticeBlocked(RuntimeError):
    """Raised when code tries to submit, end a run, or touch a non-practice challenge."""


class PracticeSession(Session):
    """A practice run that cannot submit, give up or be closed from here."""

    def submit(self, **answer):  # noqa: ARG002 - signature mirrors Session.submit
        raise PracticeBlocked("submit is blocked: test only, never submit")

    def give_up(self):
        raise PracticeBlocked("give_up is blocked: test only")

    def close(self):
        raise PracticeBlocked("closing a run is blocked: test only")


class PracticeClient(Client):
    """Client for practice runs; see the module docstring for what it refuses."""

    def __init__(self, url: str | None = None, key: str | None = None, timeout: float = 120.0) -> None:
        if url is None or key is None:
            url, key = load_credentials()
        super().__init__(url, key, timeout)
        self._practice: dict[str, dict] = {}
        self._run_ids: set[str] = set()
        self._run_of: dict[str, str] = {}  # challenge id -> session id started / resumed here
        self._give_up_sid: str | None = None  # one-shot permission set by give_up_practice
        self._restart_cid: str | None = None  # one-shot permission set by restart_practice

    def __enter__(self) -> "PracticeClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- what is allowed ------------------------------------------------------------------------
    def verify_practice(self) -> list[dict]:
        """Read the track; remember the practice challenges (id ``try-hunt-*`` and title ``Practice``)."""
        entries = super().challenges()
        ok = [e for e in entries
              if PRACTICE_ID.match(str(e.get("id", ""))) and str(e.get("title", "")).startswith(PRACTICE_TITLE)]
        self._practice = {e["id"]: e for e in ok}
        return ok

    def _check(self, method: str, path: str) -> None:
        method = method.upper()
        path = "/" + path.split("?", 1)[0].strip("/")
        parts = path.split("/")
        if path == "/v1/register":
            raise PracticeBlocked("register is blocked")
        if (self._give_up_sid is not None and method == "POST" and len(parts) == 5
                and parts[1:3] == ["v1", "sessions"] and parts[3] == self._give_up_sid and parts[4] == "give-up"):
            return  # the one request give_up_practice prepared
        if (self._restart_cid is not None and method == "POST" and len(parts) == 5
                and parts[1:3] == ["v1", "challenges"] and parts[3] == self._restart_cid and parts[4] == "restart"):
            return  # the one request restart_practice prepared
        if any(p in BLOCKED_ENDPOINTS for p in parts):
            raise PracticeBlocked(f"{method} {path} is blocked: never submit, give up, restart or rate")
        if path.startswith("/v1/challenges"):
            if len(parts) == 3:  # the track listing
                if method != "GET":
                    raise PracticeBlocked(f"{method} {path} is blocked")
                return
            cid = parts[3]
            if cid not in self._practice:
                raise PracticeBlocked(f"{method} {path} is blocked: {cid!r} is not a verified practice challenge")
            action = parts[4] if len(parts) > 4 else None
            if (action is None and method == "GET") or (action == "start" and method == "POST" and len(parts) == 5):
                return
            raise PracticeBlocked(f"{method} {path} is blocked")
        if parts[1:3] == ["v1", "sessions"]:
            if len(parts) == 3:
                if method != "GET":
                    raise PracticeBlocked("opening sessions is blocked here (use SandboxClient for the sandbox)")
                return
            sid = parts[3]
            if method == "DELETE":
                raise PracticeBlocked(f"DELETE {path} is blocked: runs are never closed from here")
            if method != "GET" and sid not in self._run_ids:
                raise PracticeBlocked(f"{method} {path} is blocked: session {sid} was not started here")

    def request(self, method, path, **kw):
        self._check(method, path)
        return super().request(method, path, **kw)

    def start(self, challenge) -> PracticeSession:
        """Start (or resume) a run of a verified practice challenge."""
        cid = challenge if isinstance(challenge, str) else challenge["id"]
        if cid not in self._practice:
            raise PracticeBlocked(f"start of {cid!r} is blocked: not a verified practice challenge "
                                  "(call verify_practice() first)")
        s = super().start(cid)
        entry = s.challenge if isinstance(s.challenge, dict) else {"id": s.challenge}
        if entry.get("id") != cid:
            raise PracticeBlocked(f"server returned a run of {entry.get('id')!r} for {cid!r}; refusing to use it")
        self._run_ids.add(s.id)
        self._run_of[cid] = s.id
        return PracticeSession(self, s.id, s.clock, entry)

    def give_up_practice(self, challenge: str) -> dict:
        """End the open run of a verified practice challenge (0 points), to free its session slot.

        Only a run this client started or resumed, and only when the track lists that challenge as
        ``open`` with the same session id. Never submits; never touches a scored challenge.
        """
        cid = challenge
        if cid not in self._practice or not str(self._practice[cid].get("title", "")).startswith(PRACTICE_TITLE):
            raise PracticeBlocked(f"give-up of {cid!r} is blocked: not a verified practice challenge")
        sid = self._run_of.get(cid)
        if sid is None or sid not in self._run_ids:
            raise PracticeBlocked(f"give-up of {cid!r} is blocked: resume its run with start() first")
        entry = next((e for e in self.verify_practice() if e.get("id") == cid), None)
        if entry is None or entry.get("status") != "open" or entry.get("session") != sid:
            raise PracticeBlocked(f"give-up of {cid!r} is blocked: the track does not list run {sid} as open")
        self._give_up_sid = sid
        try:
            return self.request("POST", f"/v1/sessions/{sid}/give-up").json()
        finally:
            self._give_up_sid = None

    def restart_practice(self, challenge: str) -> PracticeSession:
        """Restart a verified practice challenge from its initial state (a new run; the server keeps
        the best earlier score). Returns the new run's session. Never submits."""
        cid = challenge
        entry = next((e for e in self.verify_practice() if e.get("id") == cid), None)
        if entry is None or not PRACTICE_ID.match(cid) or not str(entry.get("title", "")).startswith(PRACTICE_TITLE):
            raise PracticeBlocked(f"restart of {cid!r} is blocked: not a verified practice challenge")
        self._restart_cid = cid
        try:
            r = self.request("POST", f"/v1/challenges/{cid}/restart").json()
        finally:
            self._restart_cid = None
        got = r.get("challenge") if isinstance(r.get("challenge"), dict) else {"id": r.get("challenge")}
        if r.get("id") is None or got.get("id") != cid:
            raise PracticeBlocked(f"restart of {cid!r} returned {str(r)[:200]}; refusing to use it")
        self._run_ids.add(r["id"])
        self._run_of[cid] = r["id"]
        return PracticeSession(self, r["id"], got.get("clock"), got)

    # -- what is not ----------------------------------------------------------------------------
    def session(self, specimen=None, seed=None):  # noqa: ARG002
        raise PracticeBlocked("sandbox sessions: use SandboxClient")

    def feedback(self, *args, **kwargs):  # noqa: ARG002
        raise PracticeBlocked("feedback is blocked")
