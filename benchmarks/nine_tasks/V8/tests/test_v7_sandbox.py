"""Regression tests for the unscored, single-action T9 preflight. No external I/O."""

import io
import json
import unittest

from sem_defect_hunt.v5 import instrument
from sem_defect_hunt.v6 import optics
from sem_defect_hunt.v7.sandbox import TaperSandbox

try:
    from test_v6_optics import MockOptics
except ImportError:
    from tests.test_v6_optics import MockOptics


class Instrument(MockOptics):
    returned = {"stigX": 0.021, "stigY": -0.032}
    reply = {"ok": True}
    fault = False

    def request(self, method, path, body, headers):
        if path.endswith("/actions"):
            assert path == "/v1/sessions/" + self.meta["id"] + "/actions"
            assert method == "POST"
            assert json.loads(body) == {"name": "autoStig"}
            self.log.append((method, path))
            if self.fault:
                raise OSError("test transport fault")
            self.c.update(self.returned)
            self.response = io.BytesIO(json.dumps(self.reply).encode())
            self.response.status, self.response.headers = 200, {}
        else:
            super().request(method, path, body, headers)


def camera(specimen="metalens", cls=TaperSandbox):
    cam = cls("x" * 43, specimen, 68, persistent=False)
    cam._conn = Instrument()
    return cam


class TestSandbox(unittest.TestCase):
    def test_explicit_preflight_and_next_detail(self):
        with camera() as c:
            r = c.prepare_taper()
            self.assertEqual(c._stig, c._conn.returned)
            self.assertEqual(
                [e["op"] for e in c.events[-3:]], ["state", "autoStig", "state"]
            )
            self.assertEqual(c.stats["requests"], 5)
            self.assertGreaterEqual(r["wall_s"], 0.0)
            self.assertIsNone(c._armed_taper_sid)
            c.acquire(3.0, 8.0, 5.6, quality=True)
            for k, v in c._conn.returned.items():
                self.assertEqual(c._conn.c[k], v)
                self.assertEqual(r[k], v)
        self.assertIsNone(c._owned_taper_sid)
        with self.assertRaises(PermissionError):
            c.prepare_taper()

    def test_unavailable_routes(self):
        for cls in (instrument.Sandbox, optics.Sandbox, TaperSandbox):
            with camera(cls=cls) as c:
                for op in (
                    "actions",
                    "autoStig",
                    "autoFocus",
                    "submit",
                    instrument._TAPER_STIG,
                ):
                    with self.assertRaises(PermissionError):
                        c._send(op)
                    with self.assertRaises(PermissionError):
                        c._send(op, {"name": "autoStig"})
                self.assertEqual(len(c._conn.log), 2)
        self.assertFalse(
            any("/actions" in route for _, route in instrument._ROUTES.values())
        )

    def test_requires_verified_metalens(self):
        c = camera()
        c._sid = "x" * 22
        with self.assertRaises(PermissionError):
            c.prepare_taper()
        self.assertFalse(c._conn.log)
        with camera("mems") as c:
            with self.assertRaises(PermissionError):
                c.prepare_taper()
            self.assertEqual(len(c._conn.log), 2)
            c.switch("metalens", 12)
            c.prepare_taper()
            self.assertEqual(c._stig, c._conn.returned)

    def test_unexpected_preflight_state(self):
        with camera() as c:
            c._conn.run = {"practice": True}
            with self.assertRaises(PermissionError):
                c.prepare_taper()
            self.assertIsNone(c._sid)
        self.assertFalse(any(path.endswith("/actions") for _, path in c._conn.log))
        with camera() as c:
            c._conn.c["seed"] = 999
            with self.assertRaises(instrument.SandboxError):
                c.prepare_taper()
            self.assertIsNone(c._armed_taper_sid)

    def test_bad_action_or_readback(self):
        for value in (None, True, 2.0, -2.0, float("nan"), "0.5"):
            with camera() as c:
                c._conn.returned = {"stigX": value, "stigY": 0.1}
                before = dict(c._stig)
                with self.assertRaises(instrument.SandboxError):
                    c.prepare_taper()
                self.assertEqual(c._stig, before)
                self.assertIsNone(c._armed_taper_sid)
        with camera() as c:
            c._conn.reply = {}
            with self.assertRaises(instrument.SandboxError):
                c.prepare_taper()

    def test_ambiguous_write_not_repeated(self):
        with camera() as c:
            c._conn.fault = True
            with self.assertRaises(instrument.SandboxError):
                c.prepare_taper()
            self.assertEqual(sum(p.endswith("/actions") for _, p in c._conn.log), 1)
            self.assertIsNone(c._armed_taper_sid)


if __name__ == "__main__":
    unittest.main()
