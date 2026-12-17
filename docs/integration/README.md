# Decision and detection integration (Yilong, with Jie's decision module)

New files only; no shared file is changed.

| File | Contents |
|---|---|
| `src/sem_defect_hunt/reffree_detector.py` | `RefFreeDetector(task_id)`: our detectors (`lab/recog`, checked on live sandbox frames) behind the `detect(frame, mag=, srot_rad=)` interface of `DefectDetector`; `detector_for_task(task_id)`; `DECISION_SNR` for Jie's `DecisionAgent` |
| `scripts/bench_jie_reffree.py` | Jie's `DecisionAgent` on his `WireScene` with `RefFreeDetector` against `DefectDetector` (needs the files of `jie-hackathon3`) |
| `lab/` | experiment framework, hunt policies, live-sandbox tools; findings in `lab/README.md` |

## Use

```python
from sem_defect_hunt.agent import DefectHuntAgent
from sem_defect_hunt.reffree_detector import detector_for_task, DECISION_SNR

agent = DefectHuntAgent(detector=detector_for_task(challenge["id"]))           # Adam's pipeline

from sem_defect_hunt.decision_agent import DecisionAgent                          # Jie's decision module
agent = DecisionAgent(calibrator, detector_for_task(challenge["id"]), **DECISION_SNR)
```

## Result: Jie's DecisionAgent, his WireScene (break in vertical wires, 7 tiles at 4500x, every fourth run without a defect)

> **Superseded (16 December, evening).** This table was measured with Jie's V2 (cd3f92d) and is offline only. With
> V3.1 (8c0be51) runs under strong astigmatism come back "uncertain" (true blur 0.34-0.56 µm): RefFreeDetector still
> finds the target, but no calibrator brings the beam close enough for V3.1 to confirm. Current numbers:
> `docs/nano_jacket/REPORT_decision.md` §6; team overview: `docs/nano_jacket/TEAM_STATUS.md`.

12 runs per line; "verified, right" = answer ready and within 0.6 um.

| Beam | Calibrator | Detector | verified, right | verified, WRONG | mean time | actions mean/max |
|---|---|---|---|---|---|---|
| strong astigmatism (track-crack start) | ColumnCalibrator | DefectDetector | 0 / 9 | 0 | 36 s | 92 / 101 |
| strong astigmatism (track-crack start) | ColumnCalibrator | **RefFreeDetector** | **9 / 9** | 0 | 25 s | 54 / 94 |
| mild (sandbox) | ColumnCalibrator | DefectDetector | 7 / 9 | 0 | 39 s | 93 / 98 |
| mild (sandbox) | ColumnCalibrator | RefFreeDetector | 7 / 9 | 0 | 38 s | 87 / 98 |
| none | ColumnCalibrator | RefFreeDetector | 9 / 9 | 0 | 25 s | 53 / 92 |
| any | perfect alignment | DefectDetector / RefFreeDetector | 9 / 9 and 8 / 9 | 0 | 19 to 20 s | 16 / 18 and 16 / 26 |

No configuration gave a wrong verified answer. Our detector removes the failure under strong astigmatism, where
the team detector could not see the break in the blurred wires.
