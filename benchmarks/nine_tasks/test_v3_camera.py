"""No-network camera tests. No access key, saved images or trained weights needed."""

import io
import json
import math
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr
from pathlib import Path
from time import perf_counter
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
                ["--sandbox", "V3", "--efficient", "--out", "denied"],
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


class EfficientCameraTests(unittest.TestCase):
    def setUp(self):
        self.client = MockClient()
        self.fields = fields()
        for f in self.fields[:8]:
            f["u"] = [144, 392, 637, 877][f["field"] - 1]
            f["v"] = 220 if f["task"] == 1 else 508
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def inspect(self, *args, model=FakeModel):
        out = self.folder / str(len(list(self.folder.iterdir())))
        with (
            patch.object(camera, "field_map", return_value=self.fields),
            patch.object(camera, "Inspector", model),
            patch.object(camera.live, "Sandbox", return_value=self.client),
            patch("builtins.print"),
        ):
            camera.main(["--sandbox", "fixed", "--efficient", "--out", str(out), *args])
        result = json.loads((out / "report.json").read_text())
        self.assertTrue(result["complete"] and result["efficient"])
        self.assertEqual(
            result["acquired"], len(list((out / "captures").glob("*.png")))
        )
        for case in result["cases"]:
            self.assertEqual(case["acquired"], len(case["frames"]))
            self.assertEqual(
                case["acquisition_s"], sum(f["wall_s"] for f in case["frames"])
            )
            for tag in case["detail_ids"]:
                self.assertTrue((out / "inputs" / f"{tag}.npy").is_file())
        return out, {c["task"]: c for c in result["cases"]}

    def test_current_rim_and_same_session_reuse(self):
        image = self.client.image.copy()
        y, x = np.ogrid[:768, :1024]
        d = np.hypot(x - 412, y - 281)
        image[d < 9] = 22000
        image[np.abs(d - 9) < 1.5] = 63000
        self.client.image = image
        out, cases = self.inspect("--tasks", "1", "2", "--quick-mems")
        first, second = cases[1], cases[2]
        self.assertEqual(
            self.client.calls,
            ["quick_scan", "quick_wait", "image", "scan", "wait", "image"],
        )
        picked = first["fields"][0]
        self.assertEqual(picked["origin"], "rim")
        np.testing.assert_allclose([picked["u"], picked["v"]], [412, 281], atol=1)
        self.assertEqual(first["frames"][0]["target"]["mag"], 100)
        self.assertEqual(first["frames"][1]["target"]["mag"], 1526)
        self.assertEqual(second["fields"][0]["task"], 2)
        self.assertEqual(first["candidate_um"], second["candidate_um"])
        self.assertEqual(second["frames"], [])
        self.assertEqual(second["detail_ids"], ["T1_D1"])
        self.assertEqual(second["reused_detail_ids"], ["T1_D1"])
        self.assertFalse((out / "inputs" / "T2_D1.npy").exists())
        self.assertEqual(
            [e["id"] for e in self.client.log_entries if e["op"] == "reuse"], ["T1_D1"]
        )
        # A separate session with the same seed, pixels and client needs a fresh detail.
        _, independent = self.inspect("--tasks", "2")
        self.assertEqual(independent[2]["detail_ids"], ["T2_D1"])
        self.assertEqual(independent[2]["reused_detail_ids"], [])
        self.assertEqual(independent[2]["acquired"], 2)

    def test_particle_overlap_and_changed_requests(self):
        class OtherRequest(FakeModel):
            def inspect(self, task, preview, detail):
                if task == 2:
                    preview()
                    detail(0, (47.51, 47.5, 1.0), False)
                    detail(1, CENTER, False)
                    return {
                        "tile": 1,
                        "order": "1-2",
                        "x": 47.51,
                        "y": 47.5,
                        "scans": 3,
                    }, {}
                return super().inspect(task, preview, detail)

        pp = [
            {"u": u, "v": v, "geom": 15, "r": 9, "arc": 0.9}
            for u, v in [(25, 400), (512, 384), (550, 398), (300, 760)]
        ]
        with patch.object(camera, "proposals", return_value=pp) as propose:
            _, cases = self.inspect("--tasks", "1", "2", model=OtherRequest)
        propose.assert_called_once()
        self.assertEqual([f["u"] for f in cases[1]["fields"]], [512, 144, 392, 637])
        self.assertEqual(cases[2]["reused_detail_ids"], [])
        self.assertEqual(cases[2]["detail_ids"], ["T2_D1", "T2_D2"])
        self.assertEqual(cases[2]["acquired"], 2)

    def test_survey_inputs_and_taper(self):
        out, cases = self.inspect("--tasks", *map(str, range(3, 10)))
        for t, source in enumerate(SOURCES[2:], 3):
            case = cases[t]
            tag = f"T{t}_D1_from_{source}"
            self.assertEqual(case["survey_detail_ids"], [tag])
            self.assertEqual(case["detail_ids"], [tag])
            self.assertTrue(all(row["role"] == "survey" for row in case["frames"]))
            self.assertFalse((out / "captures" / f"{tag}.png").exists())
        self.assertEqual(cases[3]["acquired"], 2)
        self.assertEqual(cases[7]["acquired"], 0)
        events = [e for e in self.client.log_entries if e["op"] == "survey_detail"]
        self.assertEqual(len(events), 6)
        self.assertTrue(all(e["id"].endswith("_from_" + e["source"]) for e in events))
        detail = np.load(out / "inputs" / "T4_D1_from_fine4.npy")
        self.assertEqual(detail.shape, (96, 96))
        self.assertGreater(
            detail[-1, 0], detail[0, 0]
        )  # transposed horizontal gradient
        self.assertEqual(cases[9]["survey_detail_ids"], [])
        self.assertEqual([f["tilt_deg"] for f in cases[9]["frames"]], [None, 30, 45])

    def test_filter_once_and_match_uncached_pixels(self):
        raw = np.random.default_rng(731).integers(0, 65536, (768, 1024), dtype="uint16")
        self.client.image = raw
        self.fields[20].update(u=421.375, v=302.625, transpose=True)
        self.fields[21].update(u=3, v=766)  # nearest-edge preview
        with (
            patch.object(
                camera.ndi, "gaussian_filter", wraps=camera.ndi.gaussian_filter
            ) as blur,
            patch.object(
                camera.ndi, "map_coordinates", wraps=camera.ndi.map_coordinates
            ) as sample,
        ):
            out, cases = self.inspect("--tasks", "6", "7")
        self.assertEqual(blur.call_count, 1)
        self.assertEqual(sample.call_count, 8)  # no additional calls for detail
        lo, hi = np.percentile(raw, [1, 99.7])
        image = np.clip(34 + (raw.astype("f") - lo) * 133 / (hi - lo), 0, 239)
        ro = cases[6]["frames"][0]["read"]
        for t in (6, 7):
            full = [
                camera.tile(image, ro, f["scale"], f["u"], f["v"], f["transpose"])
                for f in cases[t]["fields"]
            ]
            preview = [a.reshape(48, 2, 48, 2).mean((1, 3)) for a in full]
            np.testing.assert_array_equal(
                np.load(out / "inputs" / f"T{t}_preview.npy"), np.uint8(preview)
            )
            np.testing.assert_array_equal(
                np.load(out / "inputs" / f"T{t}_D1_from_lens.npy"), np.uint8(full[0])
            )

    def test_survey_guards(self):
        image = self.client.image
        f = {"scale": 0.35, "u": 512, "v": 384, "transpose": False}
        ro = {"hfw": 256e-6, "pixel": 0.25e-6, "stage": {"tilt": 0.0}}
        self.assertIsNotNone(camera.survey_detail(image, ro, f, CENTER))
        for meta, field, pose in [
            (dict(ro, pixel=0.26e-6), f, CENTER),
            (dict(ro, hfw=270e-6), f, CENTER),
            (dict(ro, stage={"tilt": 1e-6}), f, CENTER),
            (ro, dict(f, u=66), CENTER),
            (ro, dict(f, v=735), CENTER),
            (ro, f, (47.5, 47.5, 1.5)),
            (ro, f, (47.51, 47.5, 1.0)),
        ]:
            self.assertIsNone(camera.survey_detail(image, meta, field, pose))
        self.fields[8]["v"] = 32  # T3 boundary crop must trigger a real frame.
        _, cases = self.inspect("--tasks", "3")
        self.assertEqual(cases[3]["survey_detail_ids"], [])
        self.assertEqual(cases[3]["frames"][-1]["role"], "detail")


def benchmark_survey(repeats=9):
    """Median ms for four lens preview crops and two details, excluding I/O and inference."""
    image = np.random.default_rng(731).uniform(0, 239, (768, 1024))
    ro = {"hfw": 0.127 / 800, "pixel": 0.127 / 800 / 1024, "stage": {}}
    positions = camera.fields_for(6, fields())
    for f, v in zip(positions, (202, 566, 202, 566)):
        f["v"] = v
    times = {"uncached": [], "shared": []}
    for i in range(repeats + 1):
        for mode in list(times) if i % 2 else reversed(times):
            start = perf_counter()
            filtered = {}
            crops = [
                camera.survey_tile(image, ro, f, filtered)
                if mode == "shared"
                else camera.tile(image, ro, f["scale"], f["u"], f["v"], f["transpose"])
                for f in positions
            ]
            for j in (0, 2):
                crop = crops[j] if mode == "shared" else None
                camera.survey_detail(image, ro, positions[j], CENTER, crop)
            if i:
                times[mode].append((perf_counter() - start) * 1000)
    return {mode: float(np.median(samples)) for mode, samples in times.items()}


if __name__ == "__main__":
    unittest.main()
