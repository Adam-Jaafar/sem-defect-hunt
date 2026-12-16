"""nj_particle: specimen-dependent layout mask, survey grid and measure detector."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lab.envs.proxy import ProxyEnv  # noqa: E402
from lab.policies import nj_particle  # noqa: E402
from lab.run import run_trial  # noqa: E402
from lab.session import LabSession  # noqa: E402
from lab.tasks import load_tasks  # noqa: E402
from lab.tests.test_lab import TM, _job  # noqa: E402
from lab.timing import TimeModel  # noqa: E402

ROOT = Path.home() / "nano_jacket" / "data" / "live_captures_fable" / "01_overview"
FRAMES = {"asic": ROOT / "asic_s731" / "017_hunt_ov100_bse.png",
          "soimems": ROOT / "soimems_s731" / "018_hunt_ov100_bse.png",
          "mems": ROOT / "mems_s7" / "014_hunt_ov100_bse.png"}
HAVE = all(f.exists() for f in FRAMES.values())
MASKS = {"mems": f"{ROOT / 'mems_s7'}::hunt_{{det}}_m300"}
GRID = "0,0;-300,-400;0,-400;300,-400;-300,0;300,0;-300,400;0,400;300,400"


def _png(path: Path) -> np.ndarray:
    from PIL import Image

    return np.asarray(Image.open(path)).astype(np.float64)


class TestParticleSpecimen(unittest.TestCase):
    def _run(self, **p):
        task = load_tasks()["hunt-particle-find"]
        s = LabSession(task, ProxyEnv(task, np.random.default_rng(1)), TM)
        return nj_particle._Run(s, task, {**nj_particle.DEFAULTS, "survey_mag": 100.0, **p})

    @unittest.skipUnless(HAVE, "real overviews not on this machine")
    def test_mask_follows_specimen(self):
        r = self._run(specimen_masks=MASKS)
        at0 = {"stageX": 0.0, "stageY": 0.0}
        for name, f in FRAMES.items():
            atlas = r._identify(_png(f), at0, "bse")
            self.assertEqual(r.specimen[0], name)
            self.assertGreater(r.specimen[1], 0.5)
            self.assertEqual(atlas is not None, name == "mems", name)
        # away from the stage centre the specimen is not identified and no mask is used
        self.assertIsNone(r._identify(_png(FRAMES["mems"]), {"stageX": 300e-6, "stageY": 0.0}, "bse"))
        self.assertEqual(r.specimen[0], "unknown")

    def test_survey_points(self):
        r = self._run(survey_points_um=GRID)
        pts = r._survey_points()
        self.assertEqual(len(pts), 9)
        self.assertEqual(pts[0], {"stageX": 0.0, "stageY": 0.0})
        self.assertAlmostEqual(pts[-1]["stageY"], 400e-6)
        self.assertEqual(len(self._run()._survey_points()), 3)

    def test_whole_particles_before_border_cut(self):
        # asic s7 rehearsal: a 34 um layout edge cut by the frame border (shape score 0) outranked the
        # whole round particles and became the fallback answer
        r = self._run(survey_points_um="0,0", order="largest")
        r.write = lambda phase, **c: None
        r.frame = lambda phase: (np.full((768, 1024), 1000.0), {"stage": {"x": 0.0, "y": 0.0}})
        cut = {"mean": float("inf"), "bg": 0.0, "cut": True}
        whole = {"mean": float("inf"), "bg": 0.0, "cut": False}
        r._find = lambda img, ro, px, mask: [(cut, 34e-6, -354e-6, 164e-6), (whole, 3.8e-6, -217e-6, 488e-6),
                                             (whole, 5.8e-6, 308e-6, 528e-6), (cut, 20e-6, 420e-6, -520e-6)]
        c = r.survey()
        self.assertEqual([round(x * 1e6) for _, x, _ in c], [308, -217, -354, 420])

    def test_proxy_run_with_live_settings(self):
        params = {"survey_mag": 150.0, "survey_points_um": GRID, "survey_detector": "bse",
                  "measure_detector": "start", "specimen_masks": MASKS}
        for tid in ("hunt-particle-find", "hunt-particle-size"):
            row = run_trial(_job(tid, "nj_particle", params=params,
                                 time_model=TimeModel(rtt_s=0.0, acquire_overhead_s=0.0, download_full_s=0.0).to_dict()))
            self.assertFalse(str(row["outcome"]).startswith("error"), (tid, row["outcome"], row.get("reasons")))
            self.assertLessEqual(int(row["actions"]), 150)


if __name__ == "__main__":
    unittest.main()
