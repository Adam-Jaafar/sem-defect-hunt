"""Offline tests for the sandbox-only guard. No network: HTTP is mocked."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

from sem_defect_hunt.sandbox import SandboxClient, ScoredRunBlocked, load_credentials

URL = "https://example.invalid"


def client_with(handler):
    sent = []

    def record(request):
        sent.append((request.method, request.url.path))
        return handler(request)

    c = SandboxClient(URL, "k" * 32)
    c.http = httpx.Client(base_url=URL, transport=httpx.MockTransport(record))
    return c, sent


def server(request):
    path = request.url.path
    if request.method == "POST" and path == "/v1/sessions":
        return httpx.Response(200, json={"id": "sbx1", "clock": {"mode": "simulated", "scale": 1.0}})
    if request.method == "GET" and path == "/v1/sessions":
        return httpx.Response(200, json={"sessions": [
            {"id": "sbx1", "clock": {"mode": "simulated"}, "challenge": None},
            {"id": "run9", "clock": {"mode": "simulated"}, "challenge": "find-particle"}]})
    return httpx.Response(200, json={"ok": True})


class SandboxGuardTest(unittest.TestCase):
    def test_challenge_endpoints_never_reach_the_server(self):
        c, sent = client_with(server)
        for call in (lambda: c.start("find-particle"), lambda: c.challenges(), lambda: c.challenge("x"),
                     lambda: c.feedback("x", 5, 3), lambda: c.request("GET", "/v1/challenges"),
                     lambda: c.request("POST", "/v1/challenges/find-particle/start"),
                     lambda: c.request("POST", "/v1/challenges/find-particle/restart"),
                     lambda: c.request("POST", "/v1/register")):
            with self.assertRaises(ScoredRunBlocked):
                call()
        self.assertEqual(sent, [])

    def test_submit_and_give_up_blocked_even_on_sandbox(self):
        c, sent = client_with(server)
        s = c.session()
        for call in (lambda: s.submit(x=0.0, y=0.0), s.give_up,
                     lambda: c.request("POST", f"/v1/sessions/{s.id}/submit", json={}),
                     lambda: c.request("POST", f"/v1/sessions/{s.id}/give-up")):
            with self.assertRaises(ScoredRunBlocked):
                call()
        self.assertEqual(sent, [("POST", "/v1/sessions")])

    def test_writes_only_to_own_sandbox_sessions(self):
        c, sent = client_with(server)
        s = c.session()
        s.set(focus=0.01)
        s.act("photo")
        s.wait(0.5)
        s.close()
        with self.assertRaises(ScoredRunBlocked):
            c.request("POST", "/v1/sessions/run9/controls", json={"values": {"focus": 0.01}})
        with self.assertRaises(ScoredRunBlocked):
            c.request("POST", "/v1/sessions/run9/wait", json={"seconds": 1.0})
        self.assertNotIn(("POST", "/v1/sessions/run9/controls"), sent)
        self.assertIn(("DELETE", "/v1/sessions/sbx1"), sent)

    def test_scored_session_from_server_is_refused(self):
        def scored(request):
            return httpx.Response(200, json={"id": "run9", "clock": {}, "challenge": "find-particle"})
        c, _ = client_with(scored)
        with mock.patch("semtwin.Client.session", lambda self, *a, **k: type(
                "S", (), {"id": "run9", "clock": {}, "challenge": "find-particle"})()):
            with self.assertRaises(ScoredRunBlocked):
                c.session()

    def test_listing_hides_scored_runs(self):
        c, _ = client_with(server)
        with self.assertRaises(ScoredRunBlocked):
            c.sessions()
        self.assertEqual([s.id for s in c.sandbox_sessions()], ["sbx1"])
        self.assertTrue(c.scored_run_open())

    def test_credentials_from_env_file(self):
        with tempfile.TemporaryDirectory() as d:
            env = Path(d) / ".env"
            env.write_text("# comment\nSEMTWIN_URL=https://a.example/\nSEMTWIN_KEY='abc'\n", encoding="utf-8")
            with mock.patch.dict(os.environ, {"SEMTWIN_URL": "", "SEMTWIN_KEY": ""}):
                self.assertEqual(load_credentials(env), ("https://a.example", "abc"))
                with self.assertRaises(RuntimeError):
                    load_credentials(Path(d) / "missing.env")


if __name__ == "__main__":
    unittest.main()
