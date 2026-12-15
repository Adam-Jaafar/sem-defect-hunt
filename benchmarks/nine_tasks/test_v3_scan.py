"""Offline checks for paired scan timing and denied acquisition actions."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import live_routes as live
import v3_scan as scan
from test_live_routes import KEY, SID, response


class ScanTests(unittest.TestCase):
    def test_dwell_fit_uses_unique_settings(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            table = directory / "archived_times.csv"
            table.write_text(
                "res,dwell_us,frame_s\n"
                + "".join(
                    f"1024x768,{d},{1.3 + 0.4 * np.log(d)}\n"
                    for d in (0.6, 1, 1, 1.15, 3)
                )
            )
            results = scan.fit_cycle(directory)
            self.assertEqual(results["n"], 5)
            self.assertEqual(results["settings"], 4)
            self.assertAlmostEqual(
                results["FAST_EXTRAPOLATED_frameTime_s"], (1.3 + 0.4 * np.log(0.30)) / 4
            )

    def test_stage_direction(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            for name, x, y, mag in (
                ("survey", 0.0, 0.0, 100),
                ("detail", -4e-6, 2e-6, 1700),
            ):
                record = {
                    "read": {
                        "stage": {"x": x, "y": y},
                        "hfw": 1024e-6,
                        "dwell": 1e-6,
                        "frameTime": 1.3,
                        "focus": 0.01,
                        "detector": "etd",
                        "mag": mag,
                    }
                }
                (directory / f"s123_{name}.json").write_text(json.dumps(record))
            rows = scan.transitions(directory)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["to_center_on_from_u_px"], 516)
            self.assertEqual(rows[0]["to_center_on_from_v_px"], 382)

    def test_balance(self):
        p = list(scan.plan(4))
        self.assertEqual([a for _, a, _ in p], ["fast", "full", "full", "fast"] * 2)
        self.assertEqual(sum(len(steps) for _, _, steps in p), 20)
        with self.assertRaises(ValueError):
            list(scan.plan(0))

    def test_quick(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(live.os, "environ", {"SEMTWIN_KEY": KEY}),
            patch.object(live, "Connection") as factory,
        ):
            directory = Path(tmp)
            session = live.Sandbox(directory / "trace.jsonl")
            conn = factory.return_value
            image = response()
            buf = io.BytesIO()
            Image.fromarray(np.zeros((768, 1024), dtype=np.uint16)).save(
                buf, format="PNG"
            )
            image.read.return_value = buf.getvalue()
            ro = {
                "mag": 100,
                "frameTime": 0.2,
                "dwell": 0.3e-6,
                "pixel": 1.24e-6,
                "hfw": 1.27e-3,
                "stage": {"x": 0, "y": 0},
                "scan": {"frame": 34, "progress": 0.2},
                "session": SID,
            }
            conn.getresponse.side_effect = [
                response(session_id=SID),
                response(ok=True),
                response(readouts=ro),
                image,
                response(204),
            ]
            with self.assertRaises(PermissionError):
                session._send("quick_scan")
            with session.session("mems"):
                with self.assertRaises(PermissionError):
                    session._send("quick_scan", "anything")
                name = scan.capture(session, directory, 1, "fast", "survey")
            requests = conn.request.call_args_list
            self.assertEqual(len(requests), 5)
            controls = json.loads(requests[1].args[2])["values"]
            self.assertEqual(controls["res"], "512x384")
            self.assertAlmostEqual(controls["dwell"], 0.30e-6, places=10)
            self.assertEqual(json.loads(requests[2].args[2]), {"seconds": 0.65})
            self.assertEqual(requests[-1].args[0], "DELETE")
            meta = (directory / f"{name}.json").read_text()
            for sensitive in (SID, KEY):
                self.assertNotIn(sensitive, meta + session.trace.read_text())
            self.assertEqual(json.loads(meta)["scan_frame"], 34)
