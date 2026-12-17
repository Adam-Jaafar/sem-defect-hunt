"""practice_run can never start, restart or answer a scored hunt."""
import types
import unittest

from lab.live.practice_run import Blocked, PracticeGuard, PracticeLabSession, main


class Http:
    def __init__(self):
        self.sent = []

    def request(self, method, path, **kw):
        self.sent.append((method, path))
        return "ok"


class TestPracticeGuard(unittest.TestCase):
    def setUp(self):
        self.h = Http()
        self.g = PracticeGuard(self.h, "try-hunt-track-crack")

    def test_scored_ids_are_refused(self):
        for cid in ("hunt-track-crack", "hunt-cone-angle", "try-hunt-cone-angle", "x"):
            for verb in ("start", "restart", "feedback"):
                with self.assertRaises(Blocked):
                    self.h.request("POST", f"/v1/challenges/{cid}/{verb}")
        self.assertEqual(self.h.sent, [])

    def test_only_its_own_session(self):
        with self.assertRaises(Blocked):
            self.h.request("POST", "/v1/sessions/abc/submit")
        self.g.sid = "mine"
        with self.assertRaises(Blocked):
            self.h.request("POST", "/v1/sessions/abc/submit")
        for bad in (("POST", "/v1/sessions"), ("DELETE", "/v1/sessions/abc"), ("POST", "/v1/register")):
            with self.assertRaises(Blocked):
                self.h.request(*bad)
        self.h.request("POST", "/v1/sessions/mine/submit")
        self.h.request("POST", "/v1/challenges/try-hunt-track-crack/restart")
        self.h.request("GET", "/v1/challenges")
        self.assertEqual(len(self.h.sent), 3)

    def test_names(self):
        for cid in ("hunt-track-crack", "try-hunt-", "TRY-hunt-track-crack", "hunt-try-hunt-track-crack"):
            with self.assertRaises(Blocked):
                PracticeGuard(Http(), cid)
        self.assertEqual(main(["--challenge", "hunt-track-crack"]), 3)
        with self.assertRaises(Blocked):
            PracticeLabSession(None, types.SimpleNamespace(id="hunt-cone-angle"), "try-hunt-track-crack")


if __name__ == "__main__":
    unittest.main()
