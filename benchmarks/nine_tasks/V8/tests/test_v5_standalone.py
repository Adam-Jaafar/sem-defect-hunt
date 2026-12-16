"""Local detector decoding checks plus an opt-in, offline microscope test."""

import base64
import math
import os
import unittest

import numpy as np

from sem_defect_hunt.v5.standalone import Standalone, _match, _pixels


class TestOfflineCamera(unittest.TestCase):
    def test_decoder(self):
        # Byte-order and stride checks use a ramp of integers, not training data.
        values = np.arange(512 * 384, dtype="<u2")
        chunk = dict(
            bits=16,
            row0=0,
            col0=0,
            width=1024,
            rows=768,
            step=2,
            settings=dict(res=2),
            pixels=base64.b64encode(values.tobytes()).decode(),
        )
        result = _pixels(chunk, False)
        self.assertEqual(result.shape, (384, 512))
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result[0, 256], 1)
        self.assertEqual(result[127, 511], 255)
        with self.assertRaises(RuntimeError):
            _pixels(chunk, True)
        with self.assertRaises(RuntimeError):
            _pixels(dict(chunk, pixels=""), False)

    def test_mismatches_stop(self):
        with self.assertRaises(RuntimeError):
            _match({"stageX": 0}, {"stageX": 1e-6})
        with self.assertRaises(ValueError):
            Standalone(".", "unrecognized", 500)
        with self.assertRaises(RuntimeError):
            Standalone(".", "mems", 500).acquire()

    @unittest.skipUnless(
        os.getenv("SEM_STANDALONE_DIR"), "Requires cached public instrument"
    )
    def test_native_views(self):
        with Standalone(
            os.environ["SEM_STANDALONE_DIR"],
            "mems",
            955123,
            executable_path=os.getenv("SEM_CHROMIUM"),
        ) as cam:
            focus = cam.align()
            self.assertEqual(len(focus), 3)
            self.assertEqual(sum(bool(f.get("selected")) for f in focus), 1)
            for i, sample in enumerate(("mems", "soimems", "asic", "metalens")):
                if i:
                    cam.switch(sample, 955123 + i)
                tilt = 30 if i == 3 else 0
                frame = cam.acquire(
                    x_um=36.5, y_um=-23.2, hfw_um=980, quality=i == 3, tilt_deg=tilt
                )
                self.assertEqual(
                    frame["gray"].shape, (768, 1024) if i == 3 else (384, 512)
                )
                self.assertGreater(frame["gray"].std(), 1)
                self.assertAlmostEqual(frame["x_um"], 36.5)
                self.assertAlmostEqual(frame["y_um"], -23.2)
                self.assertAlmostEqual(frame["tilt_deg"], tilt)
                self.assertTrue(
                    math.isclose(
                        frame["pixel_um"] * frame["gray"].shape[1], frame["hfw_um"]
                    )
                )
            self.assertEqual(cam.stats["requests"], 0)
            self.assertEqual(cam.stats["frames"], 7)


if __name__ == "__main__":
    unittest.main()
