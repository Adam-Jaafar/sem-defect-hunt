"""Practice-only size probe (NJ_SIZE_PROBE): answers value*ratio in turn until correct or out of attempts."""
import os
import unittest
from types import SimpleNamespace

from lab.live.practice_run import PracticeLabSession
from lab.session import RunOver


def fake(truth, attempts=3):
    sent = []

    def submit(**a):
        sent.append(a)
        left = attempts - len(sent)
        ok = abs(a["value"] - truth) / truth <= 0.04
        return {"correct": ok, "attempts_left": left, "status": "solved" if ok else "open"}

    cls = type("P", (PracticeLabSession,), {"t": 0.0, "wall_t": 0.0, "controls": {}})
    s = cls.__new__(cls)
    s._require_open = lambda: None
    s._note = lambda *a, **k: None
    s.actions, s.status = 0, "running"
    s.box = SimpleNamespace(_c=SimpleNamespace(call=lambda op, f: f()), _s=SimpleNamespace(submit=submit))
    return s, sent


class SizeProbe(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("NJ_SIZE_PROBE", None)

    def test_off_sends_once(self):
        s, sent = fake(5.0)
        with self.assertRaises(RunOver):
            s.submit(value=5.0)
        self.assertEqual(sent, [{"value": 5.0}])
        self.assertNotIn("probe", s.submission)

    def test_stops_at_first_correct(self):
        os.environ["NJ_SIZE_PROBE"] = "1.03,1.0,1.09"
        s, sent = fake(5.0)
        with self.assertRaises(RunOver):
            s.submit(value=5.0)
        self.assertEqual(len(sent), 1)
        self.assertTrue(s.submission["probe"][0]["response"]["correct"])

    def test_walks_on_after_wrong(self):
        os.environ["NJ_SIZE_PROBE"] = "1.03,1.0,1.09"
        s, sent = fake(4.4 * 1.09)
        with self.assertRaises(RunOver):
            s.submit(value=4.4)
        self.assertEqual([round(t["ratio"], 2) for t in s.submission["probe"]], [1.03, 1.0, 1.09])
        self.assertEqual(s.submission["response"]["correct"], False)     # the ratio-1.0 verdict

    def test_positions_untouched(self):
        os.environ["NJ_SIZE_PROBE"] = "1.03,1.0"
        s, sent = fake(5.0)
        s.box._s.submit = lambda **a: sent.append(a) or {"correct": True, "attempts_left": 2}
        with self.assertRaises(RunOver):
            s.submit(x=1e-4, y=2e-4)
        self.assertEqual(sent, [{"x": 1e-4, "y": 2e-4}])


if __name__ == "__main__":
    unittest.main()
