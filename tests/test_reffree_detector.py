"""RefFreeDetector: our lab/recog detectors behind the DefectDetector interface used by agent.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from sem_defect_hunt.agent import DefectHuntAgent  # noqa: E402
from sem_defect_hunt.kinematics import pixel_size_m  # noqa: E402
from sem_defect_hunt.reffree_detector import RefFreeDetector  # noqa: E402


def wires(mag, pitch_m=1.7e-6, break_at=None, w=1024, h=768, seed=0):
    """Vertical wires; ``break_at`` = (u, v) cuts the wire under it over 1 um."""
    px = pixel_size_m(mag, w)
    x = np.arange(w) * px
    img = np.tile(np.where((x % pitch_m) < 0.5 * pitch_m, 0.75, 0.25), (h, 1)).astype(np.float32)
    if break_at is not None:
        u, v = break_at
        k = int(round(u * px // pitch_m))
        u0, u1 = int(k * pitch_m / px), int((k + 0.5) * pitch_m / px)
        dv = int(0.5e-6 / px)
        img[v - dv:v + dv, u0:u1 + 1] = 0.25
    rng = np.random.default_rng(seed)
    return np.clip(img + 0.03 * rng.normal(size=img.shape), 0, 1)


class TestRefFreeDetector(unittest.TestCase):
    def test_interface_and_break(self):
        det = RefFreeDetector("hunt-track-crack")
        cand, m = det.detect((wires(4700, break_at=(600, 300)) * 65535).astype(np.uint16), mag=4700)
        self.assertEqual(m.shape, (768, 1024))
        for k in ("u", "v", "snr", "approx_span_px", "delta_stage_x_m", "delta_stage_y_m"):
            self.assertTrue(hasattr(cand, k), k)
        self.assertGreater(cand.snr, 8.0)
        self.assertLess(abs(cand.v - 300), 25)

    def test_plain_wires_give_no_strong_candidate(self):
        cand, _ = RefFreeDetector("hunt-track-crack").detect(wires(4700), mag=4700)
        self.assertLess(cand.snr, 8.0)

    def test_rotation_follows_kinematics(self):
        det = RefFreeDetector("hunt-track-crack")
        img = wires(4700, break_at=(600, 300))
        a, _ = det.detect(img, mag=4700, srot_rad=0.0)
        b, _ = det.detect(img, mag=4700, srot_rad=np.pi / 2)
        self.assertAlmostEqual(np.hypot(a.delta_stage_x_m, a.delta_stage_y_m),
                               np.hypot(b.delta_stage_x_m, b.delta_stage_y_m), places=9)

    def test_plugs_into_defect_hunt_agent(self):
        agent = DefectHuntAgent(detector=RefFreeDetector("hunt-gap-particle"))
        self.assertIsInstance(agent.detector, RefFreeDetector)

    def test_factory(self):
        from sem_defect_hunt.detector import DefectDetector
        from sem_defect_hunt.reffree_detector import detector_for_task

        self.assertIsInstance(detector_for_task("hunt-pad-crack"), RefFreeDetector)
        self.assertIsInstance(detector_for_task("hunt-cone-angle"), DefectDetector)

    def test_unknown_task(self):
        with self.assertRaises(ValueError):
            RefFreeDetector("hunt-cone-angle")


if __name__ == "__main__":
    unittest.main()
