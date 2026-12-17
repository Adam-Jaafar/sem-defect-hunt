"""Offline tests for the live semtwin adapter, using a fake session with server-like behaviour."""
import sys
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from benchmark_alignment import SimulatedField, synthetic  # noqa: E402
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator  # noqa: E402
from sem_defect_hunt.image_control import Settings, optimize_sem  # noqa: E402
from sem_defect_hunt.live_adapter import LiveAlignmentSession, capture_from_session, native_frame  # noqa: E402
from sem_defect_hunt.provider_baseline import ColumnCalibrator  # noqa: E402


class FakeSession:
    """Mimics semtwin.Session: 768 x 1024 block-expanded images, stale frames, read-outs without stig."""

    def __init__(self, stale_frames=1, seed=3, scan_stale_frames=None):
        self.sim = SimulatedField(synthetic(), seed=seed)
        self.controls = {"focus": SimulatedField.true_focus + 200e-6, "stigX": 0.12, "stigY": -0.1,
                         "brightness": 0.0, "contrast": 50.0, "res": "256x192", "dwell": 1e-6, "fastMove": False}
        self.t = 0.0
        self.stale_frames = stale_frames
        self.scan_stale_frames = stale_frames if scan_stale_frames is None else scan_stale_frames
        self.need = 0.0
        self.since_set = 1e9
        self.shown = dict(self.controls)
        self.calls = []

    def frame_time(self):
        w, h = (int(v) for v in self.controls["res"].split("x"))
        return w * h * self.controls["dwell"] + 0.03

    def readouts(self):
        return {"t": self.t, "frameTime": self.frame_time(), "focus": self.controls["focus"]}

    def state(self):
        self.calls.append("state")
        return {"readouts": self.readouts(), "controls": dict(self.controls)}

    def get(self):
        return dict(self.controls)

    def set(self, **values):
        self.calls.append("set")
        self.controls.update(values)
        self.since_set = 0.0
        scan = {"mag", "res", "dwell"} & set(values)
        self.need = self.frame_time() * (1 + (self.scan_stale_frames if scan else self.stale_frames))
        return {"ok": True, "applied": values, "errors": {}}

    def wait(self, seconds):
        self.calls.append("wait")
        self.t += seconds
        self.since_set += seconds
        if self.since_set >= self.need:
            self.shown = dict(self.controls)
        return {"ok": True, "t": self.t, "readouts": self.readouts(), "controls": dict(self.controls)}

    def image(self):
        self.calls.append("image")
        c = self.shown
        s = Settings(c["focus"], c["brightness"], c["contrast"], c["stigX"], c["stigY"])
        img = self.sim(s).image
        k = 1024 // img.shape[1]
        return np.repeat(np.repeat(img, k, 0), k, 1)


class LiveAdapterTest(unittest.TestCase):
    def test_native_frame_block_mean(self):
        a = np.arange(12, dtype=np.uint16).reshape(3, 4)
        big = np.repeat(np.repeat(a, 4, 0), 4, 1)
        np.testing.assert_array_equal(native_frame(big, "4x3"), a)
        self.assertIs(native_frame(a, "4x3"), a)

    def test_settle_gives_fresh_frames_and_confirmed_readbacks(self):
        fake = FakeSession(stale_frames=1)
        live = LiveAlignmentSession(fake, settle_frames=1.0)
        live.set(stigX=0.3)
        img, ro = live.acquire()
        self.assertEqual(img.shape, (192, 256))
        self.assertEqual(ro["stigX"], 0.3)
        self.assertEqual(fake.shown["stigX"], 0.3)
        self.assertEqual((live.cost.frames, live.cost.writes), (1, 1))
        self.assertGreater(live.cost.sim_s, 2 * fake.frame_time())

    def test_without_settle_the_frame_is_stale(self):
        fake = FakeSession(stale_frames=1)
        live = LiveAlignmentSession(fake, settle_frames=0.0, margin_s=0.0)
        live.acquire()
        live.set(stigX=0.3)
        live.acquire()
        self.assertNotEqual(fake.shown["stigX"], 0.3)

    def test_scan_change_waits_an_extra_frame_even_without_settle(self):
        for scan_settle, fresh in ((1.0, True), (0.0, False)):
            with self.subTest(scan_settle=scan_settle):
                fake = FakeSession(stale_frames=0, scan_stale_frames=1)
                live = LiveAlignmentSession(fake, settle_frames=0.0, scan_settle_frames=scan_settle, margin_s=0.0)
                live.acquire()
                live.set(mag=2000, focus=fake.controls["focus"] + 1e-4)
                live.acquire()
                self.assertEqual(fake.shown.get("mag") == 2000, fresh)
                live.set(focus=fake.controls["focus"] + 1e-4)  # focus only: no extra wait needed
                live.acquire()
                self.assertEqual(fake.shown["focus"], fake.controls["focus"])

    def test_all_three_controllers_run_through_the_adapter(self):
        truth = SimulatedField.true_focus
        for name in ("provider", "v1", "v2"):
            with self.subTest(name=name):
                fake = FakeSession(stale_frames=1)
                live = LiveAlignmentSession(fake, settle_frames=1.0)
                start = fake.get()
                if name == "provider":
                    ColumnCalibrator().align_column(live, init_readouts=start)
                elif name == "v1":
                    s0 = Settings(start["focus"], start["brightness"], start["contrast"],
                                  start["stigX"], start["stigY"])
                    optimize_sem(capture_from_session(live), s0)
                else:
                    cal = DirectionalSplitCalibrator()
                    cal.align_column(live, init_readouts=start)
                    self.assertIn(cal.last_result.status, ("ready", "focus_only"))
                end = fake.get()
                self.assertLess(abs(end["focus"] - truth), abs(start["focus"] - truth))
                self.assertEqual(live.cost.frames, fake.calls.count("image"))

    def test_transport_errors_are_retried(self):
        import httpx
        from unittest import mock

        fake = FakeSession()
        live = LiveAlignmentSession(fake)
        wait = fake.wait
        errors = [httpx.ReadTimeout("timed out")]

        def flaky_wait(seconds):
            if errors:
                raise errors.pop()
            return wait(seconds)

        with mock.patch.object(fake, "wait", flaky_wait), mock.patch("time.sleep"):
            img, _ = live.acquire()
        self.assertEqual(img.shape, (192, 256))
        with mock.patch.object(fake, "wait", side_effect=httpx.ConnectError("down")),                 mock.patch("time.sleep"), self.assertRaises(httpx.ConnectError):
            live.acquire()


if __name__ == "__main__":
    unittest.main()
