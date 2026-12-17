import unittest

import numpy as np

from lab.policies.jie_gap import Throttled


class FakeClient:
    def __init__(self):
        self.calls = []

    def call(self, op, fn, retries=6, idempotent=False):
        self.calls.append((op, idempotent))
        return fn()


class FakeRaw:
    clock = {"mode": "simulated", "scale": 1.0}

    def readouts(self):
        return {"frameTime": 0.5}

    def wait(self, s):
        return {"readouts": {"waited": s}}

    def image(self):
        return np.zeros((768, 1024), np.uint16)

    def set(self, **v):
        return {"applied": v}


class Box:
    def __init__(self):
        self._c, self._s = FakeClient(), FakeRaw()


class TestThrottled(unittest.TestCase):
    def test_every_request_goes_through_the_client(self):
        b = Box()
        t = Throttled(b)
        img, ro = t.acquire()
        self.assertEqual(img.shape, (768, 1024))
        self.assertAlmostEqual(ro["waited"], 0.55)
        t.set(mag=1000.0)
        self.assertEqual([c[0] for c in b._c.calls], ["jie_readouts", "jie_wait", "jie_image", "jie_set"])
        self.assertEqual(dict(b._c.calls)["jie_set"], False)          # writes are not retried on transport errors
        self.assertEqual(dict(b._c.calls)["jie_readouts"], True)


class TestOwnColumn(unittest.TestCase):
    def test_jie_gap_skips_the_column_preludes(self):
        from lab.live import practice_run
        self.assertIn("jie_gap", practice_run.OWN_COLUMN)


if __name__ == "__main__":
    unittest.main()
