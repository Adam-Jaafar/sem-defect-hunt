"""ADAM: VoidAndDefectDetector.detect(frame, mag, srot_rad=0, brief) of feat/center-out-pipeline 31ab2d6
(eval_branches/adam, read only). One candidate per frame. Acceptance as in center_out_agent: a survey tile counts
when cand.score >= min_coarse_score (3.0); a zoom/verify frame when cand.snr >= 2.2 (the refined-candidate rule).
'confident' = his early-stop rule (snr >= 6.2, score >= 15, span >= 5 px). Frames are fed as 8 bit (the
position and SNR do not depend on it; cand.score scales with the intensity range). Survey ranking value as in center_out_agent: snr * min(score, 80) (* size weight for 'large particle' briefs)."""
import sys

import numpy as np

from det_common import BRIEF, HERE, limit_threads, load16, run_all

sys.path.insert(0, str(HERE.parent.parent / "eval_branches/adam/src"))
from sem_defect_hunt.detection_void import VoidAndDefectDetector  # noqa: E402

DET = VoidAndDefectDetector()


def adam(f):
    a = (load16(f["file"]) >> 8).astype(np.uint8)   # 8-bit: cand.score is intensity-scaled; his cap 80 is 8-bit
    c, _ = DET.detect(a, mag=f["mag"], srot_rad=0.0, brief=BRIEF[f["task"]])
    sx, sy = f["stage_um"]
    survey = f["phase"] == "survey"
    w = min(3.0, max(c.approx_span_px, 4.0) / 10.0) if f["task"] == "hunt-particle-find" else 1.0
    return [dict(xy=[sx + c.delta_stage_x_m * 1e6, sy + c.delta_stage_y_m * 1e6],
                 score=round(float(c.snr * min(c.score, 80.0) * w), 3), snr=round(float(c.snr), 3),
                 adam_score=round(float(c.score), 3), span_px=round(float(c.approx_span_px), 1),
                 found=bool(c.score >= 3.0) if survey else bool(c.snr >= 2.2),
                 confident=bool(c.snr >= 6.2 and c.score >= 15.0 and c.approx_span_px >= 5.0), kind=c.method)]


if __name__ == "__main__":
    limit_threads()
    run_all("adam", adam, int(sys.argv[1]) if len(sys.argv) > 1 else 16)
