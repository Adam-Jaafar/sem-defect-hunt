# SEM image alignment (image optimization)

Offline column alignment: brightness/contrast, autofocus and astigmatism correction. This work runs independently of the four-stage agent and leaves its default behaviour unchanged. All code lives in its own modules; the shared files (`alignment.py`, `agent.py`, `__init__.py`, `README.md`) are not edited.

| Item | Code | Documentation |
| --- | --- | --- |
| v1 `optimize_sem` | [image_control.py](../../src/sem_defect_hunt/image_control.py) | [mengkun_alignment.md](../mengkun_alignment.md), [SEM32_Methods_and_Results.pdf](SEM32_Methods_and_Results.pdf) |
| v2 `DirectionalSplitCalibrator` / `align_directional` | [directional_alignment.py](../../src/sem_defect_hunt/directional_alignment.py) | [v2_improvement_report.md](v2_improvement_report.md) |
| Provider baseline `ColumnCalibrator`, frozen at 9c8d839 | [provider_baseline.py](../../src/sem_defect_hunt/provider_baseline.py) | Benchmark reference only; do not edit |
| v2 vs provider comparison | [report/alignment/](../../report/alignment/) | [report/alignment/README.md](../../report/alignment/README.md) |

## Headline result

Medians over 420 held-out paired starts (seeds 501–830, four specimens), offline simulation only:

| | Provider | v1 | v2 |
| --- | ---: | ---: | ---: |
| Frames | 32 | 11 | 8 |
| Absolute focus error (µm) | 5.67 | 8.16 | 1.29 |
| Stigmator error (control units) | 0.0440 | 0.0439 | 0.0207 |

v2 does not win every start and has known failure modes outside the benchmark range. See sections 5 (where v2 does not win) and 6 (limitations) of the [comparison report](../../report/alignment/README.md). Nothing here has been run on the live server or in the sandbox yet.

## Use with the agent

`DirectionalSplitCalibrator` has the same `align_column(session)` interface as `ColumnCalibrator`, so it plugs in through the existing constructor argument:

```python
from sem_defect_hunt.agent import DefectHuntAgent
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator

calibrator = DirectionalSplitCalibrator()
agent = DefectHuntAgent(calibrator=calibrator)   # the default agent still uses ColumnCalibrator
# after alignment: calibrator.last_result.status, .stigmation, .trace
```
