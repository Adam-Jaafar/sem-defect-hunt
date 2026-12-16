# Decision module (Jie)

Decides the next step of a hunt: look at the next tile, zoom in, refocus, answer or stop. It contains no image code.
All files are new; no shared file is changed.

| File | Contents |
|---|---|
| `src/sem_defect_hunt/decision.py` | `Policy`: the rules. Standard library only |
| `src/sem_defect_hunt/decision_agent.py` | `DecisionAgent`: runs the policy with any calibrator, detector and search order. It never submits |
| `scripts/benchmark_decision.py` | Compares four ways to decide. Offline, all error rates assumed. Output: `benchmark.txt` |
| `scripts/compare_calibrators.py` | Tries the calibrators on wires seen through an astigmatic beam. Offline |
| `tests/test_decision.py`, `tests/test_decision_agent.py` | Tests |

## Use

```python
from sem_defect_hunt.decision_agent import DecisionAgent
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator

agent = DecisionAgent(calibrator=DirectionalSplitCalibrator(), detector=my_detector, align_at=(x, y))
found = agent.find(session, tiles, search_mag=2000, zoom_mag=4000)   # found.x_m, found.y_m, found.sure, found.trace
```

- `align_at`: a place with edges in both directions, for example the border between the M3 and M4 wires. Never the defect itself:
  repeated scanning leaves a dark square that hides it (practice track-crack, 15 December).
- `confirm_snr` and `typical_snr` depend on the detector's scale. Set them with practice runs.
- The stage has to be level (tilt 0). Rotation is taken from the session.

## Rules

1. There is exactly one target, so the chances of all candidates and of the part not seen yet add up to 1.
2. The next step is the one that gains the most chance per second.
3. Stop when one more step costs more than it can gain (score falls by 1.1 % per 10 s).
4. Three or more equal hits on one line are the edge of a pattern, not a defect.
5. `sure` is True only if the last look confirmed the defect.

## State

- The policy ran inside a separate practice script. Correct: patch-etched, patch-unetched, pad-crack. track-crack has no confirmed
  answer yet, because the pictures were blurred by astigmatism. gap-particle and track-short have not been run.
- `DecisionAgent` itself has only been tested offline.
- The stigmator strength of the server is not known. `compare_calibrators.py` assumes three values.
