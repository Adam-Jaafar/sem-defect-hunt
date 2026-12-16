"""Offline checks of the live tools: no server, no key."""

import unittest

import numpy as np
from scipy import ndimage

from lab.live.calibrate import phase_shift, sharpness
from lab.live.safe_client import Sandbox, SandboxClient


class TestSafety(unittest.TestCase):
    def test_no_scored_run_routes(self):
        for cls in (SandboxClient, Sandbox):
            for name in ("start", "submit", "give_up", "restart", "feedback", "challenge"):
                self.assertFalse(hasattr(cls, name), f"{cls.__name__}.{name} must not exist")


class TestAnalysis(unittest.TestCase):
    def test_phase_shift_sign(self):
        rng = np.random.default_rng(0)
        a = ndimage.gaussian_filter(rng.normal(size=(384, 512)), 2.0)
        b = np.roll(a, shift=(3, 5), axis=(0, 1))  # content moved right 5, down 3
        du, dv, _ = phase_shift(a, b)
        self.assertAlmostEqual(du, 5.0, delta=0.2)
        self.assertAlmostEqual(dv, 3.0, delta=0.2)

    def test_sharpness_drops_with_blur(self):
        rng = np.random.default_rng(1)
        a = 1000 + 200 * ndimage.gaussian_filter(rng.normal(size=(192, 256)), 1.0)
        self.assertGreater(sharpness(a), sharpness(ndimage.gaussian_filter(a, 3.0)))


if __name__ == "__main__":
    unittest.main()


class _ProxyBox:
    """Stands in for lab.live.safe_client.Sandbox: the proxy environment behind the sandbox calls."""

    def __init__(self, env):
        self.env, self.calls = env, []

    def get(self):
        return dict(self.env.controls)

    def set(self, op="set", **values):
        self.calls.append(op)
        self.env.set(**values)
        return {"ok": True, "applied": dict(values), "errors": {}}

    def act(self, name):
        self.calls.append(f"act:{name}")
        self.env.act(name)
        return {"ok": True}

    def readouts(self):
        ro = dict(self.env.readouts())
        ro.setdefault("frameTime", 1.0)
        return ro

    def wait(self, seconds, op="wait"):
        self.env.wait(seconds)
        return {"readouts": self.readouts(), "controls": self.get()}

    def acquire(self, frame_time, margin=0.05):
        img, ro = self.env.render()
        return np.asarray(img), b"", {"readouts": ro, "controls": self.get()}


class TestRehearsal(unittest.TestCase):
    def test_policy_runs_and_never_submits(self):
        from lab.envs.proxy import ProxyEnv
        from lab.live.live_session import LiveLabSession
        from lab.policies import get_policy
        from lab.session import RunOver
        from lab.tasks import resolve

        task = resolve("track-short")[0]
        env = ProxyEnv(task, np.random.default_rng(5), optics={"target_box_um": [-20, 20, -15, 15]})
        box = _ProxyBox(env)
        sess = LiveLabSession(box, task, out=None)
        # grating mode needs no atlas (the proxy atlas would need the environment, which live has not)
        params = {"detect_mode": "grating", "survey_points_um": "0,0;30,0;-30,0", "survey_mag": 2350,
                  "hunt_hv": 5500, "hunt_spot": 5}
        with self.assertRaises(RunOver):
            get_policy("nj_fsm")(sess, task, np.random.default_rng(0), params)
        self.assertEqual(sess.status, "rehearsal")
        self.assertIsNotNone(sess.submission)
        self.assertFalse(any("submit" in c for c in box.calls))
        self.assertGreater(sess.n_frames, 3)
        self.assertLessEqual(sess.actions, task.action_budget)


class TestQuietWindow(unittest.TestCase):
    def _client(self, polls):
        from types import SimpleNamespace

        c = SandboxClient.__new__(SandboxClient)
        c._limits_cache = {"sessions_per_operator": 2, "sandboxes_per_operator": 1}
        seq = iter(polls)
        c.sessions = lambda: [SimpleNamespace(challenge=None)] * next(seq)
        return c

    def test_waits_for_quiet_and_keeps_it_across_calls(self):
        import lab.live.safe_client as sc

        now = [0.0]
        real_time, real_sleep = sc.time.time, sc.time.sleep
        sc.time.time = lambda: now[0]
        sc.time.sleep = lambda s: now.__setitem__(0, now[0] + s)
        try:
            c = self._client([1, 0] + [0] * 30 + [0])
            c.wait_until_free(max_wait_s=900, poll_s=30, quiet_s=600)
            self.assertGreaterEqual(now[0], 600 + 30)          # one busy poll, then 600 s quiet
            t1 = now[0]
            c.wait_until_free(max_wait_s=900, poll_s=30, quiet_s=600)
            self.assertEqual(now[0], t1)                       # still quiet: no new wait
        finally:
            sc.time.time, sc.time.sleep = real_time, real_sleep
