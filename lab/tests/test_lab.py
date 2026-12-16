"""Offline tests for the lab framework. No server, no key."""

from __future__ import annotations

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from lab.device import device_name  # noqa: E402
from lab.envs.proxy import EnvUnsupported, ProxyEnv  # noqa: E402
from lab.run import run_trial, trial_seed  # noqa: E402
from lab.session import LabSession, LockedAction, RunOver  # noqa: E402
from lab.tasks import TASK_IDS, load_tasks, official_score, quality, resolve  # noqa: E402
from lab.timing import TimeModel  # noqa: E402

TASKS = load_tasks()
TM = TimeModel()


def _job(task: str, policy: str, seed_index: int = 0, **kw) -> dict:
    job = {"task": task, "policy": policy, "env": "proxy", "start": "challenge", "readouts": "live",
           "image_bits": 16, "time_model": TM.to_dict(), "seed_index": seed_index,
           "seed": trial_seed(0, TASK_IDS.index(task), seed_index)}
    job.update(kw)
    return job


class TestTasks(unittest.TestCase):
    def test_nine_scored_tasks_with_official_budgets(self):
        self.assertEqual(len(TASKS), 9)
        for t in TASKS.values():
            self.assertEqual((t.time_budget_s, t.action_budget, t.attempts, t.t_ref), (600.0, 150, 1, 900.0))
        self.assertAlmostEqual(TASKS["hunt-gap-particle"].tolerance, 0.45e-6)
        self.assertEqual(TASKS["hunt-cone-angle"].answer, "measure")

    def test_practice_tasks_refused(self):
        with self.assertRaises(ValueError):
            resolve("try-hunt-particle-find")
        self.assertEqual([t.id for t in resolve("particle-find,hunt-track-short")],
                         ["hunt-particle-find", "hunt-track-short"])

    def test_score_formula(self):
        t = TASKS["hunt-particle-find"]
        self.assertAlmostEqual(official_score(t, 1.0, 0.0), 1000.0)
        self.assertAlmostEqual(official_score(t, 1.0, 900.0), 1000.0 / math.e, places=6)
        self.assertAlmostEqual(official_score(t, 0.5, 0.0, alarms=2), 400.0)
        self.assertEqual(official_score(t, 0.0, 10.0), 0.0)
        self.assertEqual(quality(0.0, 2e-6), 1.0)
        self.assertEqual(quality(2e-6, 2e-6), 0.5)
        self.assertEqual(quality(2.1e-6, 2e-6), 0.0)


class TestSession(unittest.TestCase):
    def _session(self, tm: TimeModel = TM, task="hunt-particle-find") -> LabSession:
        t = TASKS[task]
        return LabSession(t, ProxyEnv(t, np.random.default_rng(1)), tm)

    def test_one_action_per_set_call_and_budget_end(self):
        s = self._session(TimeModel(rtt_s=0.0, acquire_overhead_s=0.0, download_full_s=0.0))
        for _ in range(149):
            s.set(mag=1000, focus=0.01, stigX=0.0)  # three controls, one action
        self.assertEqual(s.actions, 149)
        self.assertEqual(s.status, "running")
        s.set(mag=1100)
        self.assertEqual(s.status, "budget-actions")
        with self.assertRaises(RunOver):
            s.acquire()

    def test_time_budget(self):
        s = self._session(TimeModel(rtt_s=50.0))
        with self.assertRaises(RunOver) as cm:
            for _ in range(20):
                s.readouts()
        self.assertEqual(cm.exception.status, "budget-time")
        self.assertEqual(s.actions, 0)  # reads are not actions

    def test_live_readouts_hide_controls(self):
        s = self._session()
        _, ro = s.acquire()
        for key in ("srot", "stigX", "contrast", "brightness"):
            self.assertNotIn(key, ro)
        for key in ("stage", "detector", "dwell"):
            self.assertIn(key, ro)

    def test_locked_action_refused(self):
        s = self._session()
        with self.assertRaises(LockedAction):
            s.act("autoFocus")
        self.assertEqual(s.actions, 0)

    def test_sixteen_bit_frames(self):
        img, _ = self._session().acquire()
        self.assertEqual(img.dtype, np.uint16)
        self.assertEqual(img.shape, (768, 1024))


class TestProxyEnv(unittest.TestCase):
    def test_unsupported_tasks_are_explicit(self):
        for tid in ("hunt-patch-etched", "hunt-patch-unetched", "hunt-cone-angle"):
            with self.assertRaises(EnvUnsupported):
                ProxyEnv(TASKS[tid], np.random.default_rng(0))

    def test_srot_centring_matches_kinematics(self):
        from sem_defect_hunt.kinematics import pixel_to_stage_delta

        env = ProxyEnv(TASKS["hunt-particle-find"], np.random.default_rng(3))
        env.controls.update(stageX=env.target[0] + 20e-6, stageY=env.target[1] - 15e-6, mag=1000.0, srot=0.9, tilt=0.0, rot=0.0)
        u, v = env.target_pixel()
        dx, dy = pixel_to_stage_delta(u, v, mag=1000.0, srot_rad=0.9)
        env.controls["stageX"] += dx
        env.controls["stageY"] += dy
        u2, v2 = env.target_pixel()
        self.assertAlmostEqual(u2, 512.0, places=6)
        self.assertAlmostEqual(v2, 384.0, places=6)

    def test_srot_sign_matches_sandbox_measurement(self):
        """Sandbox, mems 2000x, srot 0.8: a +60 px stage step in Y moved content by (-43, +42) px."""
        env = ProxyEnv(TASKS["hunt-particle-find"], np.random.default_rng(4))
        env.controls.update(stageX=env.target[0], stageY=env.target[1], mag=2000.0, srot=0.8, tilt=0.0, rot=0.0)
        u0, v0 = env.target_pixel()
        env.controls["stageY"] += 60 * 0.127 / 2000.0 / 1024
        u1, v1 = env.target_pixel()
        self.assertAlmostEqual(u1 - u0, -43.0, delta=0.5)
        self.assertAlmostEqual(v1 - v0, 41.8, delta=0.5)

    def test_stage_rotation_matches_sandbox_measurement(self):
        """Sandbox, mems 1000x, srot 0, rot 0.612: +60 px steps in X / Y moved content by (49, 34) / (-34, 49) px."""
        env = ProxyEnv(TASKS["hunt-particle-find"], np.random.default_rng(5))
        env.controls.update(stageX=env.target[0], stageY=env.target[1], mag=1000.0, srot=0.0, tilt=0.0, rot=0.6115)
        step = 60 * 0.127 / 1000.0 / 1024
        for (dx, dy), (eu, ev) in (((step, 0.0), (49.1, 34.5)), ((0.0, step), (-34.5, 49.1))):
            env.controls.update(stageX=env.target[0], stageY=env.target[1])
            u0, v0 = env.target_pixel()
            env.controls.update(stageX=env.target[0] + dx, stageY=env.target[1] + dy)
            u1, v1 = env.target_pixel()
            # content moves by +shift, so the target pixel moves by +shift too
            self.assertAlmostEqual(u1 - u0, eu, delta=0.5)
            self.assertAlmostEqual(v1 - v0, ev, delta=0.5)

    def test_levelling_srot_cancels_stage_rotation(self):
        from sem_defect_hunt.kinematics import pixel_to_stage_delta

        env = ProxyEnv(TASKS["hunt-particle-find"], np.random.default_rng(6))
        rot = 4.97
        srot = math.atan2(math.sin(-rot), math.cos(-rot))
        env.controls.update(stageX=env.target[0] - 12e-6, stageY=env.target[1] + 9e-6, mag=1500.0, srot=srot, tilt=0.0, rot=rot)
        u, v = env.target_pixel()
        dx, dy = pixel_to_stage_delta(u, v, mag=1500.0, srot_rad=srot + rot)
        env.controls["stageX"] += dx
        env.controls["stageY"] += dy
        self.assertAlmostEqual(env.target_pixel()[0], 512.0, places=6)
        self.assertAlmostEqual(env.target_pixel()[1], 384.0, places=6)

    def test_tilt_foreshortens_stage_y(self):
        """Sandbox, mems 2000x, tilt 0.45: a 60 px stage step in Y moved content by 53.8 px, X unchanged."""
        env = ProxyEnv(TASKS["hunt-particle-find"], np.random.default_rng(4))
        env.controls.update(stageX=env.target[0], stageY=env.target[1], mag=2000.0, srot=0.0, tilt=0.45, rot=0.0)
        u0, v0 = env.target_pixel()
        step = 60 * 0.127 / 2000.0 / 1024
        env.controls["stageY"] += step
        u1, v1 = env.target_pixel()
        self.assertAlmostEqual(v1 - v0, 60 * math.cos(0.45), delta=0.3)
        env.controls["stageX"] += step
        u2, _ = env.target_pixel()
        self.assertAlmostEqual(u2 - u1, 60.0, delta=0.3)

    def test_rendered_target_at_predicted_pixel(self):
        env = ProxyEnv(TASKS["hunt-particle-find"], np.random.default_rng(5))
        env.controls.update(stageX=env.target[0] + 8e-6, stageY=env.target[1] + 5e-6, mag=1200.0, srot=0.7, tilt=0.3,
                            focus=env.true_focus, stigX=env.true_stig[0], stigY=env.true_stig[1],
                            detector="bse", contrast=50.0, brightness=0.0)
        img, _ = env.render()
        u, v = env.target_pixel()
        ys, xs = np.nonzero(img > 150)
        self.assertLess(math.hypot(xs.mean() - u, ys.mean() - v), 3.0)


class TestRunner(unittest.TestCase):
    def test_oracle_solves_every_proxy_task(self):
        for tid in TASK_IDS:
            row = run_trial(_job(tid, "oracle"))
            if tid in ("hunt-patch-etched", "hunt-patch-unetched", "hunt-cone-angle"):
                self.assertEqual(row["outcome"], "env-unsupported")
                continue
            self.assertEqual(row["outcome"], "solved", (tid, row["reasons"]))
            self.assertGreater(row["score"], 990.0)
            self.assertEqual(row["actions"], 2)  # one set + the submission

    def test_null_is_no_submit(self):
        row = run_trial(_job("hunt-track-short", "null"))
        self.assertEqual(row["outcome"], "no-submit")
        self.assertEqual(row["score"], 0.0)

    def test_reproducible(self):
        a = run_trial(_job("hunt-particle-size", "oracle", seed_index=4))
        b = run_trial(_job("hunt-particle-size", "oracle", seed_index=4))
        for key in ("seed", "outcome", "error", "q", "actions", "t_model_s"):
            self.assertEqual(a[key], b[key])

    def test_measure_task_unsupported_by_adam_fsm(self):
        row = run_trial(_job("hunt-particle-size", "adam_fsm"))
        self.assertEqual(row["outcome"], "policy-unsupported")


class TestDevice(unittest.TestCase):
    def test_device_from_env(self):
        old = os.environ.get("NJ_DEVICE")
        try:
            os.environ.pop("NJ_DEVICE", None)
            self.assertEqual(device_name(), "cpu")
            os.environ["NJ_DEVICE"] = "tpu"
            with self.assertRaises(ValueError):
                device_name()
        finally:
            if old is None:
                os.environ.pop("NJ_DEVICE", None)
            else:
                os.environ["NJ_DEVICE"] = old


if __name__ == "__main__":
    unittest.main()
