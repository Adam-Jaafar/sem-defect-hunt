"""Whole runs of the real DecisionAgent with the real calibrators and detectors of the team. Offline.

    python scripts/benchmark_decision_agent.py [runs]

The microscope is decision_scene.WireScene: a break in vertical wires, seven tiles at 4500x, the beam of 15 December. In every fourth run
there is no defect at all. Right = within 0.6 um. Modules that are not on this branch are skipped.
"""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from decision_scene import WireScene  # noqa: E402
from sem_defect_hunt.alignment import AlignmentResult, ColumnCalibrator  # noqa: E402
from sem_defect_hunt.decision_agent import DecisionAgent  # noqa: E402
from sem_defect_hunt.detector import DefectDetector  # noqa: E402

TILES = [(0.0, (i - 3) * 16e-6) for i in range(7)]
ALL = {"DirectionalSplitCalibrator", "CenterROICalibrator", "VoidAndDefectDetector"}
BORDER = (WireScene.EDGE, 170e-6)                                # both edge directions, away from the tiles
# Scale of the two detectors in this scene: 5.1 to 5.2 with the break and 1.0 to 1.1 without, and neither sees it at 2000x or 3300x.
SEARCH, ZOOM, CONFIRM, TYPICAL = 4500, 5000, 3.0, 2.5
BRIEF = "Find the crack in one of the M4 wires."


class Perfect:
    """Not a module of the team: shows what is left when alignment is no longer the problem."""

    def __init__(self, scene):
        self.s = scene

    def align_column(self, s, init_readouts=None):
        q = self.s
        return AlignmentResult(q.surface, -q.split / q.unit, -q.diagonal / q.unit, 50.0, 0.0, 0.0, 0)


def parts():
    cal, det = {"ColumnCalibrator": lambda s: ColumnCalibrator(), "perfect alignment": Perfect}, {"DefectDetector": DefectDetector}
    try:
        from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator
        cal["DirectionalSplitCalibrator"] = lambda s: DirectionalSplitCalibrator()
    except ImportError:
        pass
    try:
        from sem_defect_hunt.center_roi_alignment import CenterROICalibrator
        cal["CenterROICalibrator"] = lambda s: CenterROICalibrator()
    except ImportError:
        pass
    try:
        from sem_defect_hunt.detection_void import VoidAndDefectDetector
        det["VoidAndDefectDetector"] = VoidAndDefectDetector
    except ImportError:
        pass
    return cal, det


def one(job):
    """(verified and right, verified and WRONG, not ready but x, y right, not ready and wrong or nothing to find, seconds, actions)"""
    i, cn, dn, split, diagonal = job
    warnings.filterwarnings("ignore")
    cal, det = parts()
    r = np.random.default_rng(1000 + i)
    target = None if i % 4 == 3 else (r.uniform(-6e-6, 6e-6), r.uniform(-52e-6, 52e-6))
    s = WireScene(i, target, split=split, diagonal=diagonal)
    f = DecisionAgent(cal[cn](s), det[dn](), align_at=BORDER, same_pattern=True, confirm_snr=CONFIRM, typical_snr=TYPICAL).find(
        s, TILES, SEARCH, ZOOM, brief=BRIEF)
    right = s.target is not None and f.x_m is not None and np.hypot(f.x_m - s.target[0], f.y_m - s.target[1]) < 0.6e-6
    return f.ready and right, f.ready and not right, not f.ready and right, not f.ready and not right, f.seconds, f.actions


def main(runs=12):
    cal, det = parts()
    print("These modules are not on this branch and are skipped:", ", ".join(sorted(ALL - set(cal) - set(det))) or "none")
    for beam, split, diagonal in (("no astigmatism", 0, 0), ("mild, as in the sandbox", -36, 0), ("strong, as in track-crack", 60, 90)):
        print(f"\n{beam}\n{'':52s}verified  verified   not ready,  not ready   mean   actions")
        print(f"{'':52s}  right     WRONG     x,y right   x,y wrong   time   mean/max")
        for cn in cal:
            for dn in det:
                with ProcessPoolExecutor() as pool:
                    out = np.array(list(pool.map(one, [(i, cn, dn, split, diagonal) for i in range(runs)])), float)
                got, t, n = out[:, :4].sum(0).astype(int), out[:, 4], out[:, 5]
                print(f"{cn:27s}{dn:24s} {got[0]:5d}     {got[1]:5d}     {got[2]:7d}     {got[3]:7d}     {np.mean(t):4.0f} s   {np.mean(n):3.0f}/{n.max():.0f}", flush=True)



if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
