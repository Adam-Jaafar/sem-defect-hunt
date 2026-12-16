"""No live calls. Detector fixtures test raster handling only, never training."""

import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from sem_defect_hunt.v5 import instrument as m


class MockSEM:
    def __init__(self):
        self.log = []
        self.meta = dict(challenge=None, id="x" * 22, clock=dict(mode="simulated"))
        self.c = dict(
            stageX=0.0, stageY=0.0, tilt=0.0, mag=300, focus=0.011, dwell=1e-6
        )
        self.t = 0.0
        self.status = 201
        self.run = None
        self.frames = 0

    def request(self, method, path, body, headers):
        assert path.startswith("/v1/sessions")
        self.log.append((method, path))
        data = json.loads(body) if body else {}
        code = 200
        if path.endswith("/sessions"):
            assert set(data) == {"specimen", "seed"}
            self.c.update(data)
            result = self.meta
            code = self.status
        elif method == "DELETE":
            result, code = b"", 204
        elif path.endswith("/controls"):
            self.c.update(data["values"])
            result = dict(applied=data["values"])
        elif path.endswith("/wait") or path.endswith("/state"):
            self.t += data.get("seconds", 0)
            stage = dict(
                x=self.c["stageX"],
                y=self.c["stageY"],
                wd=0.01,
                rot=0,
                tilt=self.c["tilt"],
            )
            ro = dict(
                stage=stage,
                t=self.t,
                mag=self.c["mag"],
                detector="etd",
                hfw=0.127 / self.c["mag"],
                beam=True,
                frameTime=0.2,
                dwell=self.c["dwell"],
                focus=self.c["focus"],
            )
            result = dict(controls=self.c, readouts=ro, run=self.run)
        elif path.endswith("/image"):
            self.frames += 1
            half = self.c["res"] == "512x384"
            h, w = (384, 512) if half else (768, 1024)
            # A generic line pattern with a known best focus. This tests
            # the transport, not model quality or microscope performance.
            sig = 160 if abs(self.c["focus"] - 0.01) < 1e-7 else 36
            row = (
                ((np.arange(w) // 12 % 2) * sig + 22) * 256
                + self.frames
                + np.arange(w) % 2
            )
            pix = np.broadcast_to(row, (h, w)).astype(np.uint16)
            if half:
                pix = np.repeat(np.repeat(pix, 2, 0), 2, 1)
            f = io.BytesIO()
            Image.fromarray(pix).save(f, format="PNG")
            result = f.getvalue()
        else:
            raise AssertionError(path)
        self.response = io.BytesIO(
            result if isinstance(result, bytes) else json.dumps(result).encode()
        )
        self.response.status, self.response.headers = code, {}

    def getresponse(self):
        return self.response

    def close(self):
        pass


class Transport(unittest.TestCase):
    def setUp(self):
        self.cam = m.Sandbox("a" * 43, "mems", 42)
        self.mock = self.cam._conn = MockSEM()

    def test_rasters_and_focus(self):
        with self.cam as c:
            frames = c.align(stig=True)
            self.assertEqual(len(frames), 7)
            self.assertEqual(
                next(f for f in frames if f.get("selected"))["focus_mm"], 10
            )
            self.assertEqual(frames[0]["gray"].shape, (384, 512))
            self.assertEqual(frames[0]["gray"].dtype, np.uint8)
            self.assertAlmostEqual(frames[0]["pixel_um"], frames[0]["hfw_um"] / 512)
            c.switch("metalens", 31)
            frame = c.acquire(10.0, -50.0, 200.0, quality=True, tilt_deg=30)
            self.assertAlmostEqual(frame["tilt_deg"], 30)
            self.assertAlmostEqual(frame["x_um"], 10.0)
            self.assertAlmostEqual(frame["y_um"], -50.0)
            self.assertEqual(frame["gray"].shape, (768, 1024))
            self.assertEqual(c.stats["opens"], 1)
            self.assertEqual(c.stats["frames"], 8)
        self.assertEqual(self.mock.log[-1][0], "DELETE")

    def test_refuse_unverified(self):
        for field, value in (("challenge", "practice"), ("id", "../x"), ("run", {})):
            self.setUp()
            self.mock.meta[field] = value
            with self.assertRaises(PermissionError):
                with self.cam:
                    self.fail()
            self.assertEqual(len(self.mock.log), 1)

    def test_refuse_non_sandbox_state(self):
        self.mock.run = {}
        with self.assertRaises(PermissionError):
            with self.cam:
                self.fail()
        self.assertEqual(len(self.mock.log), 2)

    def test_no_redirect(self):
        self.mock.status = 302
        with self.assertRaises(m.SandboxError):
            with self.cam:
                self.fail()
        self.assertEqual(len(self.mock.log), 1)
        self.assertIsNone(m._NoRedirect().redirect_request())

    def test_controls_allowlist(self):
        with self.cam as c:
            for op in ("give-up", "submit", "actions", "../state", "start"):
                with self.assertRaises(PermissionError):
                    c._send(op)
            with self.assertRaises(PermissionError):
                c._send("set", {"wd": 0})
            with self.assertRaises(ValueError):
                c.switch("other", 5)
            for kw in (dict(x_um=601), dict(hfw_um=float("nan")), dict(tilt_deg=70)):
                with self.assertRaises(ValueError):
                    c.acquire(**kw)
            self.assertEqual(len(self.mock.log), 2)

    def test_secret_on_stdin_only(self):
        key = "fixture_value_only"
        with patch.object(
            m.subprocess,
            "run",
            return_value=SimpleNamespace(returncode=0, stdout=b"{}\n200:"),
        ) as run:
            c = m._CurlConnection()
            c.request("POST", "/v1/sessions", b"{}", {"X-API-Key": key})
            cmd = run.call_args.args[0]
            self.assertNotIn(key, str(cmd))
            self.assertNotIn("-L", cmd)
            self.assertEqual(c.getresponse().status, 200)
            self.assertIn(key.encode(), run.call_args.kwargs["input"])
            self.assertNotIn(key, repr(run.call_args.kwargs["env"]))
            c.close()
