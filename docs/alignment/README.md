# SEM image alignment (image optimization)

Column alignment: brightness/contrast, autofocus and astigmatism correction. This work runs independently of the four-stage agent and leaves its default behaviour unchanged. All code lives in its own modules; the shared files (`alignment.py`, `agent.py`, `__init__.py`, `README.md`) are not edited.

| Item | Code | Documentation |
| --- | --- | --- |
| v1 `optimize_sem` | [image_control.py](../../src/sem_defect_hunt/image_control.py) | [mengkun_alignment.md](../mengkun_alignment.md), [SEM32_Methods_and_Results.pdf](SEM32_Methods_and_Results.pdf) |
| v2 `DirectionalSplitCalibrator` / `align_directional` | [directional_alignment.py](../../src/sem_defect_hunt/directional_alignment.py) | [v2_improvement_report.md](v2_improvement_report.md) |
| Provider baseline `ColumnCalibrator`, frozen at 9c8d839 | [provider_baseline.py](../../src/sem_defect_hunt/provider_baseline.py) | Benchmark reference only; do not edit |
| v2 vs provider comparison | [report/alignment/](../../report/alignment/) | [report/alignment/README.md](../../report/alignment/README.md) |
| v2.1 `CoarseToFineCalibrator` / `adaptive_align` (live-sandbox version) | [coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py), [live_adapter.py](../../src/sem_defect_hunt/live_adapter.py) | [v2_1_improvement_report.md](v2_1_improvement_report.md) |
| v2.2 `PreparedCalibrator` (charging guard, isotropic patch, line-focus astigmatism) | [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py), [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) | [v2_2_improvement_report.md](v2_2_improvement_report.md) |
| v2.2.1: streak gate and remedy retry (defaults of `PreparedCalibrator`) | [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py), [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) | [v2_2_1_improvement_report.md](v2_2_1_improvement_report.md) |
| Live sandbox validation and specimen atlas | [report/alignment/sandbox/](../../report/alignment/sandbox/) | [report/alignment/sandbox/README.md](../../report/alignment/sandbox/README.md) |
| Practice runs (v2.2 on practice problems 1–9) | [report/practice/](../../report/practice/) | [report/practice/README.md](../../report/practice/README.md) |
| Handover: policy, problems, failures, recommendations | [report/handover/](../../report/handover/) | [report/handover/README.md](../../report/handover/README.md) |
| Simulator capabilities (UI and API) | [report/simulator/](../../report/simulator/) | [report/simulator/README.md](../../report/simulator/README.md) |

## Headline result

Medians over 420 held-out paired starts (seeds 501–830, four specimens), offline simulation only:

| | Provider | v1 | v2 |
| --- | ---: | ---: | ---: |
| Frames | 32 | 11 | 8 |
| Absolute focus error (µm) | 5.67 | 8.16 | 1.29 |
| Stigmator error (control units) | 0.0440 | 0.0439 | 0.0207 |

v2 does not win every start and has known failure modes outside the benchmark range. See sections 5 (where v2 does not win) and 6 (limitations) of the [comparison report](../../report/alignment/README.md).

## Live sandbox result

The offline ranking did not carry over to the live sandbox. There, v1 and v2 held at once on every 10,000x far start (the defocused first frame looked featureless). v2.1 was built from the live measurements and is the first of our controllers that aligns from far starts. On cpu at 10,000x it ended within 20 µm in 4 of 6 runs; the provider managed 2 of 6 from the same starts. It is not uniformly better: on mems it ties on focus, and from near starts it is worse on stigmators. See the [sandbox report](../../report/alignment/sandbox/README.md).

v2.2 (`PreparedCalibrator`) succeeded in 19 of 21 clean far starts at 10,000x in the live sandbox, against 7 of 21 for the provider. v2.2.1 (the current defaults: streak gate and remedy retry) is identical on clean specimens and aligns the uncoated insect that v2.2 failed. On all eight practice problems other than cone-angle (each restarted, nothing submitted) v2.2.1 was ready at 2000x on 7 and at 10,000x on 3 ([practice report](../../report/practice/README.md)). Nothing has been run on scored challenges. Summary for decision-making: [handover report](../../report/handover/README.md).

## Use with the agent

`DirectionalSplitCalibrator` has the same `align_column(session)` interface as `ColumnCalibrator`, so it plugs in through the existing constructor argument:

```python
from sem_defect_hunt.agent import DefectHuntAgent
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator

calibrator = DirectionalSplitCalibrator()
agent = DefectHuntAgent(calibrator=calibrator)   # the default agent still uses ColumnCalibrator
# after alignment: calibrator.last_result.status, .stigmation, .trace
```
