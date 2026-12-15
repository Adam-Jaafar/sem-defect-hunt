"""No-network camera tests. No access key, saved images or trained weights needed."""

import io
import json
import math
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import v3_camera as camera
from live_routes import controls, quick_controls
from v3_policy import CENTER

SOURCES = ("mems", "mems", "pads0", "fine4", "fine3", "lens", "lens", "fingers")


def fields():
    return [
        {
            "task": t,
            "field": i,
            "source": "pads1" if t == 3 and i >= 3 else source,
            "u": 256 if i < 3 else 768,
            "v": 384,
            "scale": float(camera.SCALE[camera.KIND[t - 1]]),
            "transpose": t == 4,
        }
        for t, source in enumerate(SOURCES, 1)
        for i in range(1, 5)
    ]


class MockClient:
    def __init__(self, path=None):
        self.path = path
        self.calls = []
        self.log_entries = []
        self.requests = 0
        self._conn = SimpleNamespace(count=1)
        self.image = np.broadcast_to(np.arange(1024, dtype="uint16"), (768, 1024))
        self.stop = False
        self.active = None

    @contextmanager
    def session(self, sample):
        self.active = sample
        self.tilt = 0.0
        try:
            yield
        finally:
            self.active = None

    def _send(self, op, *args):
        if not self.active:
            raise AssertionError("No open session")
        self.calls.append(op)
        self.requests += 1
        if op == "scan":
            self.current = controls(*args)
        elif op == "quick_scan":
            self.current = quick_controls()
        elif op == "tilt":
            self.tilt = math.radians(args[0])
        elif op in ("wait", "quick_wait"):
            if self.stop and op == "wait":
                raise RuntimeError("Simulated failure")
            q = self.current
            w = 127e-3 / q["mag"]
            return {
                "readouts": {
                    "mag": q["mag"],
                    "hfw": w,
                    "pixel": w / (512 if op == "quick_wait" else 1024),
                    "dwell": q["dwell"],
                    "frameTime": 0.3 if op == "quick_wait" else 1.36,
                    "stage": {"x": q["stageX"], "y": q["stageY"], "tilt": self.tilt},
                }
            }
        elif op == "image":
            return self.image
        else:
            raise AssertionError("Unexpected operation")
        return {}

    def log(self, **row):
        self.log_entries.append(row)

    def finish(self):
        pass


class FakeModel:
    def __init__(self, method):
        self.method = method

    def inspect(self, task, preview, detail):
        assert preview().shape == (4, 48, 48)
        pose = (63.5, 31.5, 1.5) if self.method == camera.A and task == 4 else CENTER
        assert detail(0, pose, False).shape == (96, 96)
        if self.method not in (camera.A, camera.STOP):
            detail(1, CENTER, False)
        if task == 9:
            detail(0, CENTER, True)
        return {
            "tile": 1,
            "order": "1",
            "x": pose[0],
            "y": pose[1],
            "value": np.nan,
            "scans": 3 + int(task == 9),
        }, {"total": 1.0}


class CameraTests(unittest.TestCase):
    def test_full_and_early_stop(self):
        for arm, count in [("fixed", 18), ("U", 27), ("V2", 27), ("V3", 18)]:
            with (
                self.subTest(arm=arm),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(camera, "field_map", return_value=fields()),
                patch.object(camera, "Inspector", FakeModel),
                patch.object(camera.live, "Sandbox", MockClient),
                patch("builtins.print"),
            ):
                out = Path(tmp) / arm
                args = ["--sandbox", arm, "--out", str(out)]
                camera.main(args)
                result = json.loads((out / "report.json").read_text())
                self.assertTrue(result["complete"])
                self.assertEqual(len(result["cases"]), 9)
                self.assertEqual(result["acquired"], count)
                self.assertEqual(len(list((out / "captures").glob("*.png"))), count)
                self.assertTrue(all(s["closed"] for s in result["sessions"]))
                cases = {row["task"]: row for row in result["cases"]}
                self.assertTrue(
                    all(x["decision"]["value"] is None for x in cases.values())
                )
                self.assertEqual(
                    len(cases[3]["frames"]), 3 if arm in ("fixed", "V3") else 4
                )
                self.assertEqual(cases[2]["frames"][0]["role"], "detail")
                self.assertEqual(cases[7]["frames"][0]["role"], "detail")
                self.assertEqual(cases[9]["frames"][1]["tilt_deg"], 30)
                self.assertEqual(cases[9]["frames"][-1]["tilt_deg"], 45)
                self.assertIsNone(cases[9]["candidate_um"])
                if arm == "fixed":
                    self.assertEqual(result["method"], "Adaptive fixed")
                    self.assertEqual(cases[4]["frames"][-1]["local_pose"], list(CENTER))
                if arm == "V3":
                    survey, move = cases[4]["frames"]
                    ref = cases[4]["fields"][0]["center_um"]
                    np.testing.assert_allclose(
                        np.array(move["center_um"]) - ref, [1.68, -1.68]
                    )
                    np.testing.assert_allclose(
                        cases[4]["candidate_um"], move["center_um"]
                    )
                    self.assertEqual(
                        move["target"]["mag"], round(127000 * 0.75 * 1.5 / (96 * 0.105))
                    )
                    self.assertEqual(survey["target"]["res"], "1024x768")
                with self.assertRaises(FileExistsError):
                    camera.main(args)

    def test_mems_quick_and_failure_keeps_survey(self):
        client = MockClient()
        client.stop = True
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(camera, "field_map", return_value=fields()),
            patch.object(camera, "Inspector", FakeModel),
            patch.object(camera.live, "Sandbox", return_value=client),
        ):
            out = Path(tmp) / "run"
            with self.assertRaises(RuntimeError):
                camera.main(
                    [
                        "--sandbox",
                        "V3",
                        "--tasks",
                        "1",
                        "--out",
                        str(out),
                        "--quick-mems",
                    ]
                )
            result = json.loads((out / "report.json").read_text())
            self.assertFalse(result["complete"])
            self.assertEqual(result["acquired"], 1)
            self.assertTrue((out / "captures" / "mems.png").is_file())
            self.assertEqual(
                client.calls, ["quick_scan", "quick_wait", "image", "scan", "wait"]
            )
            self.assertEqual(client.current["dwell"], 1.15e-6)
            self.assertIsNone(client.active)
            self.assertTrue(result["sessions"][0]["closed"])
            self.assertAlmostEqual(
                result["cases"][0]["fields"][0]["center_um"][0], 317.5
            )

    def test_requires_explicit_switch(self):
        with (
            patch.object(camera.live, "Sandbox") as start,
            redirect_stderr(io.StringIO()),
        ):
            for args in [
                ["V3", "--out", "denied"],
                ["--sandbox", "practice", "--out", "denied"],
            ]:
                with self.assertRaises(SystemExit):
                    camera.main(args)
            start.assert_not_called()

    def test_map_and_wrong_dwell(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "location.json"
            rows = fields()
            path.write_text(json.dumps(rows))
            self.assertEqual(camera.field_map(path), rows)
            rows[0]["source"] = "fine3"
            path.write_text(json.dumps(rows))
            with self.assertRaises(ValueError):
                camera.field_map(path)
        ro = {
            "stage": {"x": 0, "y": 0},
            "mag": 100,
            "dwell": 1.15e-6,
            "frameTime": 0.3,
            "hfw": 1e-3,
        }
        with self.assertRaises(ValueError):
            camera.check_position(ro, quick_controls(), 0, 0.65)


if __name__ == "__main__":
    unittest.main()
