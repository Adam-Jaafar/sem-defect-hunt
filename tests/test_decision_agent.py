"""DecisionAgent with a small fake microscope, and DirectionalSplitCalibrator on the measured beam when it is there."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_calibrators import AstigmaticSession  # noqa: E402
from sem_defect_hunt.decision_agent import DecisionAgent  # noqa: E402

TILES = [(i * 60e-6, 0.0) for i in range(5)]


class Microscope:
    """The 'frame' is only the stage position; the detectors below know where things are."""

    def __init__(self, per_set=1.0):
        self.c, self.t, self.n, self.per_set = dict(stageX=0.0, stageY=0.0, mag=100.0, srot=0.0, focus=0.01), 0.0, 0, per_set
        self.submitted = False

    def get(self):
        return dict(self.c)

    def set(self, **v):
        self.c.update(v)
        self.t += self.per_set
        self.n += 1

    def state(self):
        return dict(run=dict(time_used=self.t, actions_used=self.n))

    def readouts(self):
        return dict(stage=dict(x=self.c["stageX"], y=self.c["stageY"], rot=0.0))

    def acquire(self):
        self.t += 1.0
        return np.array([self.c["stageX"], self.c["stageY"]]), self.readouts()

    def submit(self, **k):
        self.submitted = True


class Detector:
    """things: (x, y, snr in the search, snr after zooming in)"""

    def __init__(self, *things):
        self.things = things

    def detect(self, frame, mag, srot_rad=0.0):
        half = 0.127 / mag / 2
        seen = [(t[3] if mag > 3000 else t[2], t) for t in self.things if abs(t[0] - frame[0]) < half and abs(t[1] - frame[1]) < half]
        snr, t = max(seen, default=(2.0, (frame[0] + half / 2, frame[1])))
        return SimpleNamespace(snr=snr, delta_stage_x_m=t[0] - frame[0], delta_stage_y_m=t[1] - frame[1]), None


class Calibrator:
    runs = 0

    def align_column(self, s, init_readouts=None):
        self.runs += 1
        return SimpleNamespace(focus_m=0.0099, stig_x=0.1, stig_y=-0.1)


def find(detector, microscope=None, **k):
    s, c = microscope or Microscope(), Calibrator()
    return DecisionAgent(c, detector, **k).find(s, TILES, 2000, 4000), s, c


class Agent(unittest.TestCase):
    def test_finds_the_target_and_never_submits(self):
        r, s, _ = find(Detector((125e-6, 3e-6, 30, 30)))
        self.assertTrue(r.sure)
        self.assertAlmostEqual(r.x_m, 125e-6, delta=1e-9)
        self.assertFalse(s.submitted)
        self.assertEqual((s.c["stigX"], s.c["stigY"]), (0.1, -0.1))

    def test_goes_on_after_a_false_hit(self):
        r, _, _ = find(Detector((5e-6, 3e-6, 25, 3), (185e-6, 3e-6, 20, 25)))
        self.assertAlmostEqual(r.x_m, 185e-6, delta=1e-9)

    def test_weak_last_look_is_not_sure(self):
        self.assertFalse(find(Detector((65e-6, 0.0, 12, 5)))[0].sure)

    def test_stays_inside_the_budget(self):
        r, s, _ = find(Detector((245e-6, 0.0, 9, 5)), Microscope(per_set=40.0))
        self.assertLess(r.seconds, 600)
        self.assertLessEqual(s.n, 150)

    def test_aligns_beside_the_target(self):
        places = []

        class Spy(Calibrator):
            def align_column(self, s, init_readouts=None):
                places.append(s.get()["stageX"])
                return super().align_column(s)

        DecisionAgent(Spy(), Detector((5e-6, 0.0, 30, 30)), align_at=(-40e-6, 0.0)).find(Microscope(), TILES, 2000, 4000)
        self.assertEqual(set(places), {-40e-6})


@unittest.skipUnless(importlib.util.find_spec("sem_defect_hunt.directional_alignment"), "not on this branch")
class Column(unittest.TestCase):
    def test_mild_astigmatism_is_removed(self):
        from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator

        blur = []
        for seed in range(5):
            s = AstigmaticSession(seed, unit_um=250.0)
            r = DirectionalSplitCalibrator().align_column(s, init_readouts={**s.readouts(), **s.get()})
            s.set(focus=r.focus_m, stigX=r.stig_x, stigY=r.stig_y)
            blur.append(s.blur_um())
        self.assertLess(np.median(blur), 0.12)


if __name__ == "__main__":
    unittest.main()
