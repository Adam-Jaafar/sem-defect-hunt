"""GunGuard on a fake gun: T = exp(-sum k (x - x*)^2), as measured by Mengkun on the practice starts."""
import math
import types
import unittest

from lab.gun_guard import K, GunGuard

BEST = {"gtX": 0.333, "gtY": -0.062, "gsX": -0.292, "gsY": 0.102}


class Fake:
    def __init__(self, scale=1.0):
        self.c = dict.fromkeys(K, 0.0)
        self.actions, self.phase, self.scale, self.frames, self.rewrite_at = 0, "", scale, 0, None
        self.task = types.SimpleNamespace(action_budget=150)

    def t(self):
        return math.exp(-sum(self.scale * k * (self.c[a] - BEST[a]) ** 2 for a, k in K.items()))

    def get(self):
        return dict(self.c)

    def readouts(self):
        return {"gunTransmission": self.t()}

    def set(self, **kw):
        self.actions += 1
        self.c.update({k: v for k, v in kw.items() if k in K})

    def acquire(self):
        self.frames += 1
        if self.frames == self.rewrite_at:
            self.c.update(gtX=0.0, gsX=0.0)
        return "img", self.readouts()


class TestGunGuard(unittest.TestCase):
    def test_aligns_before_the_first_write(self):
        f = Fake(); g = GunGuard(f)
        g.set(mag=1000)
        self.assertGreater(f.t(), 0.99)
        self.assertLessEqual(f.actions, 6)

    def test_other_constants_fall_back_to_the_parabola(self):
        f = Fake(scale=0.6); g = GunGuard(f)
        g.acquire()
        self.assertGreater(f.t(), 0.97)

    def test_rewritten_gun_is_found_on_the_next_frame(self):
        f = Fake(); g = GunGuard(f); f.rewrite_at = 5
        out = [g.acquire()[1]["gunTransmission"] for _ in range(8)]
        self.assertGreater(min(out), 0.97)
        self.assertEqual(len(g.gun_log), 2)

    def test_aligned_gun_costs_nothing(self):
        f = Fake(); f.c.update(BEST); g = GunGuard(f)
        g.acquire()
        self.assertEqual(f.actions, 0)


if __name__ == "__main__":
    unittest.main()
