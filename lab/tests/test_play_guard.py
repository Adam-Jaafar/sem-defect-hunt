"""play(): a failing prelude is logged and the policy still runs; server errors still stop the run.
score_run: a failing policy on a measure hunt still sends the task's prior."""
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from lab.live import practice_run
from lab.live.safe_client import SessionLost


class Gun:
    def __init__(self, exc):
        self.exc, self.gun_log = exc, []

    def align_gun(self):
        raise self.exc


def run_play(exc, flags):
    called = []
    out = Path(tempfile.mkdtemp())
    task = types.SimpleNamespace(id="hunt-pad-crack")
    with mock.patch.object(practice_run, "get_policy", lambda name: (lambda *a, **k: called.append(name))):
        practice_run.play(flags, task, "nj_fsm", {"stig_points": 3}, types.SimpleNamespace(phase=""), Gun(exc), None, out)
    return called, out


class TestPlayGuard(unittest.TestCase):
    def test_failing_col_align_still_runs_the_policy(self):
        called, out = run_play(ValueError("degenerate series"), {"col_align": True, "col_align_version": 3})
        self.assertEqual(called, ["nj_fsm"])
        self.assertIn("degenerate", json.loads((out / "col_align_error.json").read_text())["error"])

    def test_server_errors_still_stop(self):
        with self.assertRaises(SessionLost):
            run_play(SessionLost("gone"), {"col_align": True})

    def test_failing_hook_returns_a_non_ready_status(self):
        out = Path(tempfile.mkdtemp())
        task = types.SimpleNamespace(id="hunt-gap-particle")
        seen = {}

        def policy(gun, *a, **k):
            seen["info"] = gun.prep_target()

        class Sess:
            controls = {"mag": 9000.0}

            def set(self, **k):
                raise RuntimeError("calibrator blew up")

        gun = types.SimpleNamespace(gun_log=[])
        with mock.patch.object(practice_run, "get_policy", lambda name: policy), \
                mock.patch.dict("sys.modules", {"sem_defect_hunt.live_adapter": types.SimpleNamespace(
                    LiveAlignmentSession=lambda raw: (_ for _ in ()).throw(RuntimeError("no adapter"))),
                    "sem_defect_hunt.prepared_alignment": types.SimpleNamespace(PreparedCalibrator=object)}):
            practice_run.play({"prep_target": True, "prep_mag": 10000.0}, task, "nj_fsm", {}, Sess(), gun, None, out)
        self.assertEqual(seen["info"]["status"], "error")
        self.assertTrue((out / "prep_target_hook_error.json").exists())


class TestMeasureFallback(unittest.TestCase):
    def test_prior_values(self):
        from lab.live.score_run import fallback_value

        self.assertAlmostEqual(fallback_value("hunt-cone-angle", {}), 0.122)
        self.assertAlmostEqual(fallback_value("hunt-particle-size", {"d_expect_um": 7.5}), 7.5e-6)
        self.assertIsNone(fallback_value("hunt-patch-unetched", {}))

    def test_cone_crash_sends_the_prior(self):
        from lab.tests import test_score_run_flow as flow

        class Http(flow.FakeHttp):
            def request(self, method, path, **kw):
                if path == "/v1/challenges":
                    self.sent.append((method, path))
                    return types.SimpleNamespace(json=lambda: {"challenges": [
                        {"id": "hunt-cone-angle", "title": "Pillar taper", "status": "available"}]})
                if path == "/v1/challenges/hunt-cone-angle/start":
                    self.sent.append((method, path))
                    return types.SimpleNamespace(json=lambda: {"id": "s1", "challenge": {"id": "hunt-cone-angle", "clock": 0.0}})
                return super().request(method, path, **kw)

        from lab.live import score_run

        flow.FakeClient.http, flow.FakeClient.waited = Http(), False
        tmp = tempfile.mkdtemp()
        with mock.patch.dict(os.environ, {"NJ_APPROVED": "hunt-cone-angle"}), \
                mock.patch("lab.live.safe_client.SandboxClient", flow.FakeClient), \
                mock.patch("lab.live.safe_client.Sandbox", flow.FakeBox), \
                mock.patch("semtwin.Session", flow.FakeRaw), \
                mock.patch("lab.live.practice_run.play", flow.crash), \
                mock.patch.object(score_run, "ROOT", Path(tmp)):
            rc = score_run.main(["--challenge", "hunt-cone-angle", "--approved", "hunt-cone-angle"])
        self.assertEqual(rc, 0)
        self.assertEqual(len(flow.FakeRaw.last.submitted), 1)
        self.assertIn("value", flow.FakeRaw.last.submitted[0])


if __name__ == "__main__":
    unittest.main()
