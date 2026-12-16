"""Optics unit tests. These fixtures never start a server or train a model."""

import io
import json
import unittest
from types import SimpleNamespace

import numpy as np

from sem_defect_hunt.v5.instrument import SandboxError
from sem_defect_hunt.v6.optics import Sandbox, align, optical_score, settings_for

try:
    from test_v5_instrument import MockSEM
except ImportError:
    from tests.test_v5_instrument import MockSEM


class MockOptics(MockSEM):
    corrupt = None

    def request(self, method, path, body, headers):
        super().request(method, path, body, headers)
        if path.endswith("/wait"):
            state = json.loads(self.response.getvalue())
            state["readouts"].update(hv=self.c["hv"], spot=self.c["spot"])
            if self.corrupt:
                container, name, value = self.corrupt
                state[container][name] = value
            self.response = io.BytesIO(json.dumps(state).encode())
            self.response.status, self.response.headers = 200, {}


class TestOptics(unittest.TestCase):
    def camera(self, **kw):
        cam = Sandbox("a" * 43, "mems", 42, persistent=False, **kw)
        cam._conn = MockOptics()
        return cam

    def test_profile_at_both_scales(self):
        with self.camera() as c:
            for quality, shape, dwell in (
                (False, (384, 512), 1.5e-6),
                (True, (768, 1024), 5e-6),
            ):
                out = c.acquire(-27, 13, 98, quality=quality)
                self.assertEqual(out["gray"].shape, shape)
                self.assertEqual(out["dwell"], dwell)
                for k, v in dict(hv=5500, contrast=28, brightness=-6, spot=3).items():
                    self.assertEqual(c._conn.c[k], v)
                    self.assertEqual(out[k], v)
                self.assertAlmostEqual(out["x_um"], -27)
                self.assertAlmostEqual(out["y_um"], 13)
                self.assertEqual(len(c._conn.log), 2 + 4 * c.stats["frames"])

    def test_custom_settings_are_local_and_bounded(self):
        with self.camera(settings=dict(hv=6500, spot=4)) as c:
            f = c.acquire()
            self.assertEqual((f["hv"], f["spot"]), (6500, 4))
        self.assertEqual(settings_for()["spot"], 3)
        for bad in (
            dict(spot=0),
            dict(hv=float("nan")),
            dict(detector="etd"),
            dict(spot=True),
        ):
            with self.assertRaises(ValueError):
                settings_for(bad)

    def test_instrument_mismatches_fail_closed(self):
        for mismatch in (
            ("controls", "brightness", 0),
            ("controls", "stigX", 0.2),
            ("readouts", "hv", 2000),
            ("readouts", "touchAlarm", True),
        ):
            with self.camera() as c:
                c._conn.corrupt = mismatch
                with self.assertRaises(SandboxError):
                    c.acquire()
                self.assertEqual(c._conn.frames, 0)

    def test_stage_guard_and_session_allowlist_still_enforced(self):
        with self.camera() as c:
            for invalid in (dict(x_um=650), dict(y_um=float("nan")), dict(tilt_deg=50)):
                with self.assertRaises(ValueError):
                    c.acquire(**invalid)
            with self.assertRaises(PermissionError):
                c._send("submit", {})
            c._focus = 0.002
            with self.assertRaises(ValueError):
                c.acquire()
            self.assertEqual(len(c._conn.log), 2)

    def test_optimal_joint_readback_used_on_next_scan(self):
        with self.camera() as c:
            frames = align(c, 21, -9, 72)
            self.assertEqual(len(frames), 7)
            self.assertEqual(sum(f["selected"] for f in frames), 1)
            best = next(f for f in frames if f["selected"])
            self.assertTrue(best["readouts"]["alignment"]["selected"])
            self.assertIn("minimum_gain", frames[-1]["readouts"]["alignment"])
            self.assertEqual(
                set(f["probe"] for f in frames), {"focus", "stigX", "stigY"}
            )
            f = c.acquire(21, -9, 72)
            for k in ("focus_mm", "stigX", "stigY"):
                self.assertAlmostEqual(f[k], best[k])

    def test_noisy_blank_does_not_drive_focus(self):
        c = SimpleNamespace(
            _wd=0.01, _focus=0.0105, _stig={"stigX": 0.01, "stigY": -0.02}
        )
        rng = np.random.default_rng(12)
        c.acquire = lambda **kw: dict(gray=rng.normal(127, 8, (384, 512)))
        series = align(c, 0, 0, 82)
        self.assertTrue(series[0]["selected"])
        self.assertEqual(c._stig, {"stigX": 0.01, "stigY": -0.02})
        self.assertEqual(c._focus, c._wd)
        self.assertEqual(optical_score(np.full((128, 128), 35))["score"], 0)

    def test_failure_restores_focus_and_stigmation(self):
        with self.camera() as c:
            c._focus = 0.00987
            c._conn.corrupt = ("readouts", "spot", 2)
            with self.assertRaises(SandboxError):
                align(c, 1, 1, 120)
            self.assertEqual(c._focus, 0.00987)
            self.assertEqual(c._stig, {"stigX": 0, "stigY": 0})
