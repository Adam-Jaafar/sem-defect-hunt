"""Jie's DecisionAgent with our RefFreeDetector against his DefectDetector baseline, on his WireScene. Offline."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from decision_scene import WireScene  # noqa: E402
from sem_defect_hunt.alignment import ColumnCalibrator  # noqa: E402
from sem_defect_hunt.decision_agent import DecisionAgent  # noqa: E402
from sem_defect_hunt.detector import DefectDetector  # noqa: E402
from sem_defect_hunt.reffree_detector import RefFreeDetector  # noqa: E402

import benchmark_decision_agent as B  # noqa: E402

DETS = {"DefectDetector (3/2.5)": (lambda: DefectDetector(), 3.0, 2.5),
        "RefFreeDetector (8/12)": (lambda: RefFreeDetector("hunt-track-crack"), 8.0, 12.0),
        "RefFreeDetector (5/8)": (lambda: RefFreeDetector("hunt-track-crack"), 5.0, 8.0)}
from sem_defect_hunt.coarse_to_fine_alignment import CoarseToFineCalibrator  # noqa: E402
from sem_defect_hunt.prepared_alignment import PreparedCalibrator  # noqa: E402

CALS = {"ColumnCalibrator": lambda s: ColumnCalibrator(), "perfect alignment": B.Perfect,
        "CoarseToFine v2.1": lambda s: CoarseToFineCalibrator(),
        "Prepared v2.2": lambda s: PreparedCalibrator(coat="never", find_patch=False)}


def one(job):
    i, cn, dn, split, diagonal = job
    warnings.filterwarnings("ignore")
    mk, conf, typ = DETS[dn]
    r = np.random.default_rng(1000 + i)
    target = None if i % 4 == 3 else (r.uniform(-6e-6, 6e-6), r.uniform(-52e-6, 52e-6))
    s = WireScene(i, target, split=split, diagonal=diagonal)
    f = DecisionAgent(CALS[cn](s), mk(), align_at=B.BORDER, same_pattern=True, confirm_snr=conf, typical_snr=typ).find(
        s, B.TILES, B.SEARCH, B.ZOOM, brief=B.BRIEF)
    right = s.target is not None and f.x_m is not None and np.hypot(f.x_m - s.target[0], f.y_m - s.target[1]) < 0.6e-6
    return f.ready and right, f.ready and not right, not f.ready and right, not f.ready and not right, f.seconds, f.actions


def main(runs=12):
    for beam, split, diagonal in (("no astigmatism", 0, 0), ("mild, as in the sandbox", -36, 0), ("strong, as in track-crack", 60, 90)):
        print(f"\n{beam}\n{'':45s}verified  verified   not ready,  not ready   mean   actions")
        print(f"{'':45s}  right     WRONG     x,y right   x,y wrong   time   mean/max")
        for cn in CALS:
            for dn in DETS:
                with ProcessPoolExecutor(max_workers=24) as pool:
                    out = np.array(list(pool.map(one, [(i, cn, dn, split, diagonal) for i in range(runs)])), float)
                got, t, n = out[:, :4].sum(0).astype(int), out[:, 4], out[:, 5]
                print(f"{cn:20s}{dn:25s} {got[0]:5d}     {got[1]:5d}     {got[2]:7d}     {got[3]:7d}     {np.mean(t):4.0f} s   {np.mean(n):3.0f}/{n.max():.0f}", flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
