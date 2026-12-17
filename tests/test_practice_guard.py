"""Offline tests of the practice-only guard (no network: the HTTP layer is replaced)."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import semtwin  # noqa: E402

from sem_defect_hunt.practice import PracticeBlocked, PracticeClient  # noqa: E402

TRACK = [
    {"id": "try-hunt-particle-find", "title": "Practice (0 points) · Loose particle"},
    {"id": "try-hunt-cone-angle", "title": "Practice (0 points) · Pillar taper"},
    {"id": "try-hunt-fake", "title": "SEM Defect Hunt · not practice"},  # id pattern alone is not enough
    {"id": "hunt-particle-find", "title": "SEM Defect Hunt · Loose particle"},
]


class FakeResponse:
    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


def fake_request(self, method, path, **kw):  # stands in for semtwin.Client.request (the network)
    fake_request.calls.append((method, path))
    if path == "/v1/challenges":
        return FakeResponse({"challenges": getattr(fake_request, "track", TRACK)})
    if path.endswith(("/start", "/restart")):
        cid = path.split("/")[3]
        return FakeResponse({"id": "run1", "challenge": {"id": cid, "clock": {"mode": "simulated"}}})
    return FakeResponse({"ok": True})


class PracticeGuardTest(unittest.TestCase):
    def setUp(self):
        fake_request.calls = []
        patcher = mock.patch.object(semtwin.Client, "request", fake_request)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.c = PracticeClient("http://example.invalid", "k")

    def test_only_practice_titles_and_ids_are_verified(self):
        ids = [e["id"] for e in self.c.verify_practice()]
        self.assertEqual(ids, ["try-hunt-particle-find", "try-hunt-cone-angle"])

    def test_nothing_starts_before_verification(self):
        with self.assertRaises(PracticeBlocked):
            self.c.start("try-hunt-particle-find")

    def test_scored_challenges_are_never_touched(self):
        self.c.verify_practice()
        for cid in ("hunt-particle-find", "try-hunt-fake"):
            with self.assertRaises(PracticeBlocked):
                self.c.start(cid)
            with self.assertRaises(PracticeBlocked):
                self.c.challenge(cid)  # not even read
        self.assertFalse(any("hunt-particle-find" in p and not p.startswith("/v1/challenges/try") for _, p in
                             fake_request.calls))

    def test_a_practice_run_cannot_submit_give_up_restart_or_close(self):
        self.c.verify_practice()
        s = self.c.start("try-hunt-particle-find")
        s.set(focus=0.01)  # instrument control is allowed
        for call in (lambda: s.submit(x=0.0, y=0.0), s.give_up, s.close,
                     lambda: self.c.request("POST", f"/v1/sessions/{s.id}/submit", json={}),
                     lambda: self.c.request("POST", "/v1/challenges/try-hunt-particle-find/restart"),
                     lambda: self.c.feedback("try-hunt-particle-find", 5, 3)):
            with self.assertRaises(PracticeBlocked):
                call()
        self.assertFalse(any(p.endswith(("/submit", "/give-up", "/restart")) for _, p in fake_request.calls))

    def test_give_up_only_for_an_open_practice_run_resumed_here(self):
        fake_request.track = [dict(e) for e in TRACK]
        self.addCleanup(delattr, fake_request, "track")
        self.c.verify_practice()
        with self.assertRaises(PracticeBlocked):  # not resumed here
            self.c.give_up_practice("try-hunt-particle-find")
        for cid in ("hunt-particle-find", "try-hunt-fake"):
            with self.assertRaises(PracticeBlocked):
                self.c.give_up_practice(cid)
        s = self.c.start("try-hunt-particle-find")
        with self.assertRaises(PracticeBlocked):  # the track does not list the run as open
            self.c.give_up_practice("try-hunt-particle-find")
        fake_request.track[0].update(status="open", session=s.id)
        self.c.give_up_practice("try-hunt-particle-find")
        give_ups = [p for m, p in fake_request.calls if p.endswith("/give-up")]
        self.assertEqual(give_ups, [f"/v1/sessions/{s.id}/give-up"])
        for call in (s.give_up, lambda: s.submit(x=0.0, y=0.0),
                     lambda: self.c.request("POST", f"/v1/sessions/{s.id}/give-up")):
            with self.assertRaises(PracticeBlocked):  # the permission was one-shot
                call()
        self.assertFalse(any(p.endswith("/submit") for _, p in fake_request.calls))

    def test_restart_only_for_verified_practice(self):
        self.c.verify_practice()
        for cid in ("hunt-particle-find", "try-hunt-fake"):
            with self.assertRaises(PracticeBlocked):
                self.c.restart_practice(cid)
        s = self.c.restart_practice("try-hunt-cone-angle")
        self.assertEqual([p for _, p in fake_request.calls if p.endswith("/restart")],
                         ["/v1/challenges/try-hunt-cone-angle/restart"])
        s.set(focus=0.01)  # the new run is drivable
        for call in (lambda: self.c.request("POST", "/v1/challenges/try-hunt-cone-angle/restart"),
                     lambda: s.submit(value=0.1), s.give_up):
            with self.assertRaises(PracticeBlocked):  # one-shot; submit and give-up stay blocked
                call()
        self.assertFalse(any(p.endswith("/submit") for _, p in fake_request.calls))

    def test_other_sessions_are_read_only(self):
        self.c.verify_practice()
        with self.assertRaises(PracticeBlocked):
            self.c.request("POST", "/v1/sessions/sandbox123/controls", json={})
        with self.assertRaises(PracticeBlocked):
            self.c.request("POST", "/v1/sessions", json={})
        self.c.request("GET", "/v1/sessions")


if __name__ == "__main__":
    unittest.main()
