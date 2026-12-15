"""Network-free checks of the live sandbox command boundary."""

import http.client
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

import live_routes as live

SID = "s" * 22
KEY = "offline-test-placeholder"


def response(status=200, retry=None, **body):
    reply = Mock(status=status)
    reply.read.return_value = json.dumps(body).encode()
    reply.getheader.return_value = retry
    return reply


class SandboxTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.log = Path(directory.name) / "trace.jsonl"
        self.assertTrue(issubclass(live.Connection, http.client.HTTPSConnection))
        with (
            patch.object(live.os, "environ", {"SEMTWIN_KEY": KEY}),
            patch.object(live, "Connection") as factory,
        ):
            self.client = live.Sandbox(self.log)
            factory.assert_called_once_with(
                "virtual-sem-hackathon.bracara-photonics.com", timeout=65
            )
            self.conn = factory.return_value
        self.addCleanup(self.client.finish)
        self.conn.getresponse.return_value = response(session_id=SID)

    def test_fixed_routes_and_private_logs(self):
        with self.client.session("mems"):
            self.client._send("scan", 600, -600, 100, False)
            self.client._send("tilt", 30)
            self.client._send("wait")
            self.client._send("readouts")
        route = "/v1/sessions/" + SID
        requests = self.conn.request.call_args_list
        self.assertEqual(
            [r.args[:2] for r in requests],
            [
                ("POST", "/v1/sessions"),
                ("POST", route + "/controls"),
                ("POST", route + "/controls"),
                ("POST", route + "/wait"),
                ("GET", route + "/readouts"),
                ("DELETE", route),
            ],
        )
        self.assertEqual(json.loads(requests[0].args[2]), {"specimen": "mems", "seed": 731})
        self.assertTrue(all(r.args[3]["X-API-Key"] == KEY for r in requests))
        saved = live.readout(
            {
                "stage": {"x": 0, "y": 0, "tilt": 0.5, "rot": 0.1, "session": SID},
                "mag": 100,
                "pixel": 1e-6,
                "hfw": 1e-3,
                "session_id": SID,
                "key": KEY,
            }
        )
        self.assertEqual(saved["stage"], {"x": 0, "y": 0, "tilt": 0.5, "rot": 0.1})
        for secret in (KEY, SID):
            self.assertNotIn(secret, self.log.read_text() + json.dumps(saved))
        with self.assertRaises(PermissionError):
            self.client._send("readouts")

    def test_disallowed_actions_do_not_reach_transport(self):
        with self.assertRaises(PermissionError):
            self.client._send("sessions", "practice")
        with self.client.session("metalens"):
            for args in [
                ("submit",),
                ("restart",),
                ("give-up",),
                ("practice",),
                ("/challenges/x/start",),
                ("sessions", "mems"),
                ("image", "other"),
                ("tilt", -30),
                ("tilt", 60),
                ("controls", {"stageX": 0}),
            ]:
                with self.subTest(args=args), self.assertRaises(PermissionError):
                    self.client._send(*args)
            for xy in [(601, 0), (0, -601), (float("nan"), 0), (0, float("inf"))]:
                with self.assertRaises(ValueError):
                    self.client._send("scan", *xy, 100, False)
        self.assertEqual(self.conn.request.call_count, 2)

    def test_rejects_non_sandbox_or_malformed_session(self):
        for data in [
            {"session_id": SID, "challenge": True},
            {"session_id": SID, "practice": True},
            {"session_id": SID, "scored": True},
            {"session_id": "../" + SID},
        ]:
            self.conn.getresponse.return_value = response(**data)
            with self.assertRaises(RuntimeError), self.client.session("mems"):
                self.fail("unexpected session accepted")
        self.assertEqual(self.conn.request.call_count, 4)

    @patch.object(live.time, "sleep")
    def test_only_explicit_503_retries(self, sleep):
        self.conn.getresponse.side_effect = [
            response(503, "7"),
            response(503, "11"),
            response(session_id=SID),
            response(204),
        ]
        with self.client.session("asic"):
            pass
        self.assertEqual(sleep.call_args_list, [call(7), call(11)])
        self.assertEqual(self.conn.request.call_count, 4)

    @patch.object(live.time, "sleep")
    def test_ambiguous_timeout_redirect_and_rate_limit_stop(self, sleep):
        self.conn.getresponse.side_effect = [TimeoutError(), response(307), response(429)]
        for attempt in range(3):
            with self.assertRaises(RuntimeError), self.client.session("mems"):
                self.fail("failed request entered session")
            self.assertEqual(self.conn.request.call_count, attempt + 1)
        sleep.assert_not_called()


class RouteTests(unittest.TestCase):
    def test_setup_and_both_traces(self):
        # Stub the model and the instrument independently. No key, loading of
        # measurements or network transport is needed for the route contract.
        client = Mock(requests=0)
        client._conn.count = 1
        client.session.side_effect = lambda sample: nullcontext()
        client.snap.return_value = (
            np.arange(256, dtype=np.uint8).reshape(16, 16),
            {"pixel": 1e-7, "stage": {"x": 0, "y": 0}},
        )
        cases = SimpleNamespace(
            KIND=[0, 0, 1, 2, 3, 4, 5, 6, 7],
            SCALE=[0.65, 0.36, 0.105, 0.105, 0.55, 0.55, 0.045, 0.012],
            patch=lambda *args: np.ones((96, 96)),
            make=Mock(),
        )
        sources = ["mems", "mems", "pads0", "fine4", "fine3", "lens", "lens", "fingers"]
        fields = [
            {
                "source": name,
                "u": 512,
                "v": 384,
                "scale": cases.SCALE[cases.KIND[i]],
                "transpose": False,
            }
            for i, name in enumerate(sources)
            for _ in range(4)
        ]
        fields[10]["source"] = fields[11]["source"] = "pads1"
        policy = Mock()
        policy.rank.return_value = np.array([2, 1])
        policy.segment.return_value = np.ones((96, 96)), 1.0
        modules = {
            "final_cases": cases,
            "intent": SimpleNamespace(get=Mock()),
            "particle_policy": SimpleNamespace(
                rank_survey=lambda *args: [{"x": 1, "y": 2}],
                verify_rim=lambda *args: None,
                agreement=lambda *args: {},
            ),
            "final_replay": SimpleNamespace(
                BASE="U",
                SADL="J",
                Policy=lambda method: policy,
                readout=SimpleNamespace(measure=lambda *args: (47, 47, 0.1, None)),
                thresholds=lambda path: {
                    (m, t): (0.5, 0.5) for m in ("U", "J") for t in range(1, 10)
                },
            ),
            "torch": SimpleNamespace(inference_mode=lambda: lambda fn: fn),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(live, "RESULTS", Path(tmp)),
            patch.object(live, "WORK", Path(tmp)),
            patch.dict(sys.modules, modules),
            patch("builtins.print"),
        ):
            live.setup(client)
            cases.make.assert_called_once_with()
            setup = [c.kwargs for c in client.log.call_args_list]
            self.assertEqual(len(setup), 19)
            self.assertEqual({r["id"] for r in setup}, set(live.LABELS))
            self.assertTrue(
                all(
                    set(r) == {"op", "id", "sample", "label", "s"} and r["op"] == "frame"
                    for r in setup
                )
            )
            (Path(tmp) / "source_fields.json").write_text(json.dumps(fields))
            for arm in ("U", "J"):
                client.reset_mock()
                live.route(client, arm, live.clock())
                frames = [c.kwargs for c in client.log.call_args_list if c.kwargs["op"] == "frame"]
                self.assertEqual(len(frames), 27)
                self.assertTrue(
                    all(
                        set(r) == {"op", "id", "sample", "task", "arm", "s"} and r["arm"] == arm
                        for r in frames
                    )
                )
                self.assertEqual(
                    [c.args[4] for c in client.snap.call_args_list[-3:]], [30, None, 45]
                )
                self.assertEqual(client.session.call_count, 4)
                report = json.loads((Path(tmp) / f"live_{arm}.json").read_text())
                self.assertEqual(len(report["cases"]), 9)


if __name__ == "__main__":
    unittest.main()
