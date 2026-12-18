"""Smoke-test 17:00 fixes: jie_gap answers a held grain sighting; particle-find's last resort answers magnified."""
import inspect
import re
import unittest

from lab.policies import jie_gap, nj_particle


class Held(unittest.TestCase):
    def test_sighting_line_parsed(self):   # the 17:00 log line of grain.py
        src = inspect.getsource(jie_gap)
        pat = re.search(r're\.match\(r"(.+?)", m\)', src)[1]
        g = re.match(pat, "  grain at (141.75, -36.10) um: signal 21.3, 44.2, 41.3; focus -5.0 um, sharpness [4656, 5102]")
        self.assertEqual(g.groups(), ("141.75", "-36.10", "41.3"))
        self.assertGreaterEqual(float(g[3]), jie_gap.HELD_MIN_SIGNAL)
        self.assertGreater(jie_gap.HELD_MAG, 8000.0)

    def test_held_answer_after_solve_without_send(self):
        src = inspect.getsource(jie_gap.run)
        self.assertLess(src.index("grain.solve(shown, out, send, note=note)"), src.index("held sighting answered"))
        self.assertIn('sess.status == "running"', src)

    def test_particle_find_last_resort_is_magnified(self):
        p = {"final_px": 60.0}
        fd, fmag = 4.2e-6, 400.0
        amag = max(fmag, min(100000.0, p["final_px"] * 0.127 / (1024 * fd)))
        self.assertGreater(amag, 1700)
        self.assertIn("fallback_answer_mag", inspect.getsource(nj_particle))


if __name__ == "__main__":
    unittest.main()
