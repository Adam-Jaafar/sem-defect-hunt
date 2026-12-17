"""End-to-end tests for CenterOutAgent locate and measure pipelines."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt.center_out_agent import CenterOutAgent, CenterOutConfig  # noqa: E402
from sem_defect_hunt.kinematics import stage_to_pixel  # noqa: E402


class _SyntheticPatchSession:
    def __init__(self, target_x_m: float = 35e-6, target_y_m: float = -40e-6) -> None:
        self.target_x_m = target_x_m
        self.target_y_m = target_y_m
        self.controls: dict = {
            "stageX": 300e-6,
            "stageY": 200e-6,
            "mag": 1000.0,
            "focus": 0.010,
            "stigX": 0.02,
            "stigY": -0.02,
            "rot": 0.4,
            "srot": -0.2,
            "tilt": 0.3,
            "bsX": 5e-6,
            "bsY": -5e-6,
            "detector": "etd",
            "res": "1024x768",
            "dwell": 1e-6,
            "contrast": 50.0,
            "brightness": 0.0,
        }
        self.submitted: dict | None = None

    def schema(self) -> dict:
        return {
            "controls": [{"key": k} for k in self.controls] + [{"key": "fastMove"}],
            "actions": ["clearHistory"],
        }

    def get(self) -> dict:
        return dict(self.controls)

    def set(self, **kw) -> dict:
        self.controls.update(kw)
        return {"ok": True}

    def wait(self, sec: float) -> dict:
        return {"readouts": self.readouts()}

    def readouts(self) -> dict:
        return {
            "stage": {
                "x": float(self.controls["stageX"]),
                "y": float(self.controls["stageY"]),
                "wd": 0.010,
                "rot": float(self.controls.get("rot", 0.0)),
                "tilt": float(self.controls.get("tilt", 0.0)),
            },
            "lowVac": False,
            "charging": False,
            "t": 2.0,
        }

    def state(self) -> dict:
        return {"controls": dict(self.controls), "readouts": self.readouts()}

    def acquire(self):
        h, w = (768, 1024)
        mag = float(self.controls["mag"])
        sx = float(self.controls["stageX"])
        sy = float(self.controls["stageY"])
        yy, xx = np.mgrid[0:h, 0:w]
        # Metalens disk centered at (0, 0) stage coordinates
        cx0, cy0 = stage_to_pixel(0.0, 0.0, sx, sy, mag)
        px_m = 0.127 / mag / w
        rad_px = 230e-6 / px_m
        disk = (xx - cx0) ** 2 + (yy - cy0) ** 2 <= rad_px ** 2

        rng = np.random.default_rng(11)
        pillars = 185.0 + 30.0 * np.sin(2.0 * np.pi * xx / 6.0) * np.cos(2.0 * np.pi * yy / 6.0)
        pillars += rng.normal(0.0, 5.0, size=(h, w))
        img = np.where(disk, pillars, 100.0)

        tu, tv = stage_to_pixel(self.target_x_m, self.target_y_m, sx, sy, mag)
        half_box_px = 24e-6 / px_m
        patch = (np.abs(xx - tu) <= half_box_px) & (np.abs(yy - tv) <= half_box_px)
        img = np.where(patch, 110.0 + rng.normal(0.0, 4.0, size=(h, w)), img)
        return np.clip(img, 0, 255).astype(np.uint8), self.readouts()

    def submit(self, **kw) -> dict:
        self.submitted = dict(kw)
        err = float(np.hypot(kw["x"] - self.target_x_m, kw["y"] - self.target_y_m))
        return {"correct": err <= 3e-6, "reason": "correct" if err <= 3e-6 else "off", "status": "solved"}


class TestCenterOutAgent(unittest.TestCase):
    def test_center_out_agent_solves_synthetic_etched_patch(self) -> None:
        sess = _SyntheticPatchSession(target_x_m=42e-6, target_y_m=-55e-6)
        agent = CenterOutAgent(config=CenterOutConfig(pre_align=False, high_mag_focus=False))
        res = agent.run_task(
            sess,
            {
                "specimen": "metalens",
                "answer": "locate",
                "brief": "Find the centre of a square on the metalens where both the film and the pillars are missing.",
            },
        )
        self.assertTrue(res.submitted)
        self.assertIsNotNone(res.submission_response)
        self.assertTrue(res.submission_response["correct"])
        self.assertAlmostEqual(res.stage_x_m, 42e-6, delta=2.0e-6)
        self.assertAlmostEqual(res.stage_y_m, -55e-6, delta=2.0e-6)

    def test_safe_submit_guard_blocks_scored_and_requires_allow_submit(self) -> None:
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from scripts.run_center_out_pipeline import SafeSubmitSession

        class _DummyInner:
            def __init__(self) -> None:
                self.called = 0

            def submit(self, **kw):
                self.called += 1
                return {"correct": True, **kw}

        inner = _DummyInner()
        dry = SafeSubmitSession(inner, challenge_id="try-hunt-patch-etched", allow_submit=False)
        resp_dry = dry.submit(x=0.0, y=0.0)
        self.assertTrue(resp_dry["dry_run"])
        self.assertEqual(inner.called, 0)

        scored = SafeSubmitSession(inner, challenge_id="hunt-patch-etched", allow_submit=True)
        with self.assertRaises(RuntimeError):
            scored.submit(x=0.0, y=0.0)
        self.assertEqual(inner.called, 0)

        ok = SafeSubmitSession(inner, challenge_id="try-hunt-patch-etched", allow_submit=True)
        self.assertTrue(ok.submit(x=0.0, y=0.0)["correct"])
        self.assertEqual(inner.called, 1)

    def test_early_stop_cuts_stage2_tiles_once_strong_defect_found(self) -> None:
        class _MultiTileSession(_SyntheticPatchSession):
            def __init__(self) -> None:
                super().__init__(target_x_m=0.0, target_y_m=0.0)
                self.acquires = 0

            def acquire(self):
                self.acquires += 1
                h, w = (384, 512)
                yy, xx = np.mgrid[0:h, 0:w]
                mag = float(self.controls["mag"])
                sx = float(self.controls["stageX"])
                sy = float(self.controls["stageY"])
                px_m = 0.127 / mag / w
                img = np.full((h, w), 80.0, dtype=np.float64)
                if mag <= 150.0:
                    # Wide structured chip so overview yields multiple candidate ROI tiles
                    chip = (np.abs(xx - 256) <= 130) & (np.abs(yy - 192) <= 105)
                    img = np.where(chip, 110.0 + 18.0 * np.sin(xx / 2.0) * np.cos(yy / 2.0), img)
                tu = (w / 2.0) - (self.target_x_m - sx) / px_m
                tv = (h / 2.0) - (self.target_y_m - sy) / px_m
                spot = (xx - tu) ** 2 + (yy - tv) ** 2 <= (4.5e-6 / px_m) ** 2
                img = np.where(spot, 250.0, img)
                return np.clip(img, 0, 255).astype(np.uint8), self.readouts()

            def submit(self, **kw) -> dict:
                err = float(np.hypot(kw["x"], kw["y"]))
                return {"correct": err <= 2e-6, "reason": "ok", "status": "solved"}

        fast_sess = _MultiTileSession()
        fast_agent = CenterOutAgent(config=CenterOutConfig(pre_align=False, high_mag_focus=False, early_stop=True, coarse_mag=500.0))
        fast_res = fast_agent.run_locate_task(fast_sess, brief="Find the defect")

        full_sess = _MultiTileSession()
        full_agent = CenterOutAgent(config=CenterOutConfig(pre_align=False, high_mag_focus=False, early_stop=False, coarse_mag=500.0))
        full_res = full_agent.run_locate_task(full_sess, brief="Find the defect")

        self.assertTrue(fast_res.submitted)
        self.assertLess(fast_res.tiles_scanned, full_res.tiles_scanned)
        self.assertAlmostEqual(fast_res.stage_x_m, 0.0, delta=2.0e-6)
        self.assertAlmostEqual(fast_res.stage_y_m, 0.0, delta=2.0e-6)


if __name__ == "__main__":
    unittest.main()
