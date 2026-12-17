"""score_run end to end against fakes: the approved start only, a policy crash still answers a locate task with the
stage position, and nothing else is ever sent (no restart, no give-up)."""
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class FakeHttp:
    def __init__(self, status="available"):
        self.sent, self.status = [], status

    def request(self, method, path, **kw):
        self.sent.append((method, path))
        if method == "GET" and path == "/v1/challenges":
            return types.SimpleNamespace(json=lambda: {"challenges": [
                {"id": "hunt-pad-crack", "title": "Cracked pad", "status": self.status}]})
        if method == "POST" and path == "/v1/challenges/hunt-pad-crack/start":
            return types.SimpleNamespace(json=lambda: {"id": "s1", "challenge": {"id": "hunt-pad-crack", "clock": 0.0}})
        if method == "POST" and path == "/v1/sessions/s1/submit":
            return types.SimpleNamespace(json=lambda: {})
        raise AssertionError(f"unexpected {method} {path}")


class FakeClient:
    def __init__(self, *a, **kw):
        self._client = FakeClient.http
        self.waited = False

    def call(self, op, fn, **kw):
        return fn()

    def wait_until_free(self):
        FakeClient.waited = True


class FakeRaw:
    def __init__(self, http, sid, clock, challenge):
        self.http, self.sid, self.challenge, self.submitted = http, sid, challenge, []
        FakeRaw.last = self

    def submit(self, **a):
        self.http.request("POST", f"/v1/sessions/{self.sid}/submit")
        self.submitted.append(a)
        return {"correct": False, "reason": "not at the target"}


class FakeBox:
    def __init__(self, client, raw):
        self._c, self._s = client, raw

    def get(self):
        return {"stageX": 1e-6, "stageY": -2e-6, "mag": 100.0}

    def readouts(self):
        return {"gunTransmission": 1.0}


def crash(*a, **kw):
    raise ValueError("policy bug")


class TestScoreRunFlow(unittest.TestCase):
    def run_main(self, status="available", extra=(), play=crash):
        from lab.live import score_run

        FakeClient.http, FakeClient.waited = FakeHttp(status), False
        tmp = tempfile.mkdtemp()
        with mock.patch.dict(os.environ, {"NJ_APPROVED": "hunt-pad-crack"}), \
                mock.patch("lab.live.safe_client.SandboxClient", FakeClient), \
                mock.patch("lab.live.safe_client.Sandbox", FakeBox), \
                mock.patch("semtwin.Session", FakeRaw), \
                mock.patch("lab.live.practice_run.play", play), \
                mock.patch.object(score_run, "ROOT", Path(tmp)):
            rc = score_run.main(["--challenge", "hunt-pad-crack", "--approved", "hunt-pad-crack", *extra])
        return rc, FakeClient.http.sent, Path(tmp)

    def test_policy_crash_still_answers_with_the_stage_position(self):
        rc, sent, tmp = self.run_main()
        self.assertEqual(rc, 0)
        self.assertTrue(FakeClient.waited)
        self.assertEqual(sent, [("GET", "/v1/challenges"), ("POST", "/v1/challenges/hunt-pad-crack/start"),
                                ("POST", "/v1/sessions/s1/submit")])
        self.assertEqual(FakeRaw.last.submitted, [{"x": 1e-6, "y": -2e-6}])
        run = next((tmp / "results" / "scored").iterdir())
        self.assertTrue((run / "policy_error.txt").exists())
        self.assertIn("flags", json.loads((run / "config.json").read_text()))

    def test_open_run_needs_resume_and_resume_skips_the_wait(self):
        rc, sent, _ = self.run_main(status="open")
        self.assertEqual(rc, 1)
        self.assertEqual(sent, [("GET", "/v1/challenges")])
        rc, sent, _ = self.run_main(status="open", extra=("--resume",))
        self.assertEqual(rc, 0)
        self.assertFalse(FakeClient.waited)
        rc, sent, _ = self.run_main(status="solved")
        self.assertEqual((rc, sent), (1, [("GET", "/v1/challenges")]))


    def test_no_answer_after_a_normal_return_is_answered(self):   # review 16:20 I1: jie_gap "no answer" etc.
        rc, sent, tmp = self.run_main(play=lambda *a, **kw: None)
        self.assertEqual(rc, 0)
        self.assertEqual(sent[-1], ("POST", "/v1/sessions/s1/submit"))
        self.assertEqual(FakeRaw.last.submitted, [{"x": 1e-6, "y": -2e-6}])

    def test_a_policy_give_up_is_answered_and_never_sent(self):
        def gives_up(flags, task, policy, params, sess, *a, **kw):
            sess.give_up()
        rc, sent, _ = self.run_main(play=gives_up)
        self.assertEqual(rc, 0)
        self.assertEqual(FakeRaw.last.submitted, [{"x": 1e-6, "y": -2e-6}])
        self.assertFalse(any("give" in path for _, path in sent))
        self.assertEqual(sum(path.endswith("/submit") for _, path in sent), 1)


if __name__ == "__main__":
    unittest.main()
