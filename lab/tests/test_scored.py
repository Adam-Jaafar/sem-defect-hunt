"""Scored-run wrapper: submit only for the approved challenge; the command line refuses without both ids."""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab.live.live_session import LiveLabSession  # noqa: E402
from lab.live.scored import ScoredLabSession  # noqa: E402
from lab.session import RunOver  # noqa: E402
from lab.tasks import load_tasks  # noqa: E402


class _Raw:
    def __init__(self, challenge):
        self.challenge, self.submitted = challenge, []

    def submit(self, **a):
        self.submitted.append(a)
        return {"correct": True, "score": 900.0}


class _Client:
    def call(self, op, fn, **kw):
        return fn()


class _Box:
    def __init__(self, challenge):
        self._s, self._c = _Raw(challenge), _Client()

    def get(self):
        return {"stageX": 0.0, "stageY": 0.0}


class TestScored(unittest.TestCase):
    def test_rehearsal_wrapper_refuses_scored_session(self):
        with self.assertRaises(RuntimeError):
            LiveLabSession(_Box({"id": "hunt-pad-crack"}), load_tasks()["hunt-pad-crack"])

    def test_submit_only_when_ids_agree(self):
        t = load_tasks()["hunt-pad-crack"]
        for chal, appr in (({"id": "hunt-track-crack"}, "hunt-pad-crack"), ({"id": "hunt-pad-crack"}, None),
                           ({"id": "hunt-pad-crack"}, "hunt-track-crack"), (None, "hunt-pad-crack")):
            with self.assertRaises(RuntimeError):
                ScoredLabSession(_Box(chal), t, appr)
        box = _Box({"id": "hunt-pad-crack"})
        s = ScoredLabSession(box, t, "hunt-pad-crack")
        with self.assertRaises(RunOver):
            s.submit(x=1e-6, y=2e-6)
        self.assertEqual(box._s.submitted, [{"x": 1e-6, "y": 2e-6}])
        self.assertEqual(s.status, "submitted")
        with self.assertRaises(RunOver):
            s.give_up()                                   # never sent

    def test_command_line_refuses(self):
        from lab.live import score_run

        with mock.patch.dict(os.environ, {"NJ_APPROVED": ""}):
            self.assertEqual(score_run.main(["--challenge", "hunt-pad-crack", "--approved", "hunt-pad-crack"]), 3)
        with mock.patch.dict(os.environ, {"NJ_APPROVED": "hunt-pad-crack"}):
            self.assertEqual(score_run.main(["--challenge", "hunt-pad-crack", "--approved", "hunt-track-crack"]), 3)
            self.assertEqual(score_run.main(["--challenge", "try-hunt-pad-crack", "--approved", "try-hunt-pad-crack"]), 3)

    def test_scored_request_guard(self):
        from lab.live.practice_run import Blocked, PracticeGuard
        from lab.live.score_run import SCORED

        class Http:
            def __init__(self):
                self.sent = []

            def request(self, method, path, **kw):
                self.sent.append((method, path))
                return "ok"

        h = Http()
        g = PracticeGuard(h, "hunt-pad-crack", pattern=SCORED, verbs=("start",))
        for path in ("/v1/challenges/hunt-pad-crack/restart", "/v1/challenges/hunt-pad-crack/give_up",
                     "/v1/challenges/hunt-track-crack/start", "/v1/challenges/try-hunt-pad-crack/start", "/v1/sessions/x/submit"):
            with self.assertRaises(Blocked):
                h.request("POST", path)
        self.assertEqual(h.sent, [])
        h.request("POST", "/v1/challenges/hunt-pad-crack/start")
        g.sid = "mine"
        h.request("POST", "/v1/sessions/mine/submit")
        with self.assertRaises(Blocked):
            h.request("POST", "/v1/sessions/other/submit")
        for cid in ("try-hunt-pad-crack", "x", "HUNT-pad-crack"):
            with self.assertRaises(Blocked):
                PracticeGuard(Http(), cid, pattern=SCORED, verbs=("start",))

    def test_flags_from_live_params_and_command_line(self):
        import argparse

        from lab.live.practice_run import add_flag_args, resolve_flags

        ap = argparse.ArgumentParser()
        add_flag_args(ap)
        live = {"flags": {"col_align": True, "prep_mag": 10000.0}}
        self.assertEqual(resolve_flags(live, ap.parse_args([])),
                         {"coat": None, "jie_column": False, "prepared": False, "prep_target": False, "prep_mag": 10000.0, "col_align": True,
                          "col_align_version": 1, "col_align_xy": None, "col_align_mag": None, "col_align_dwell": None,
                          "col_align_res": None})
        f = resolve_flags(live, ap.parse_args(["--prep-target", "--prep-mag", "12000"]))
        self.assertTrue(f["prep_target"] and f["col_align"])
        self.assertEqual(f["prep_mag"], 12000.0)
        f = resolve_flags({"flags": {"col_align": True, "col_align_version": 3}}, ap.parse_args(["--col-align-xy=-414.5,-120"]))
        self.assertEqual((f["col_align_version"], f["col_align_xy"]), (3, "-414.5,-120"))
        f = resolve_flags({"flags": {"col_align_mag": 1000.0}}, ap.parse_args(["--col-align-dwell", "3e-7", "--col-align-res", "512x384"]))
        self.assertEqual((f["col_align_mag"], f["col_align_dwell"], f["col_align_res"]), (1000.0, 3e-7, "512x384"))
        self.assertEqual(resolve_flags(live, ap.parse_args(["--col-align-version", "3"]))["col_align_version"], 3)
        self.assertEqual(resolve_flags({}, ap.parse_args([]))["col_align"], False)
        self.assertEqual(resolve_flags({"flags": {"coat": "c"}}, ap.parse_args([]))["coat"], "c")
        self.assertEqual(resolve_flags({"flags": {"coat": "c"}}, ap.parse_args(["--coat", "none"]))["coat"], "none")


if __name__ == "__main__":
    unittest.main()
