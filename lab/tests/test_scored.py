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


if __name__ == "__main__":
    unittest.main()
