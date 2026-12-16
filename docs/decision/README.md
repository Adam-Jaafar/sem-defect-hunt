# Decision module (Jie)

Decides the next step of a hunt: look at the next tile, zoom in, refocus, answer or stop. It contains no image code.
All files are new; no shared file is changed.

| File | Contents |
|---|---|
| `src/sem_defect_hunt/decision.py` | `Policy`: the rules. Standard library only |
| `src/sem_defect_hunt/decision_agent.py` | `DecisionAgent`: runs the policy with any calibrator, detector and search order. It never submits |
| `src/sem_defect_hunt/decision_checks.py` | Image checks before an answer counts as verified |
| `scripts/benchmark_decision_agent.py` | Whole runs of `DecisionAgent` with the real modules. Offline. Output: `benchmark_agent.txt` |
| `scripts/compare_versions.py` | V1 against this version with identical seeds. Output: `compare_versions.txt` |
| `scripts/benchmark_decision.py` | Compares four ways to decide, without images. All error rates and costs assumed. Output: `benchmark.txt` |
| `scripts/compare_calibrators.py` | Tries the calibrators on wires seen through an astigmatic beam. Offline |
| `scripts/decision_scene.py` | The stand-in microscope for the tests and the whole-run benchmark |
| `tests/test_decision.py`, `tests/test_decision_agent.py` | Tests |

## Use

```python
from sem_defect_hunt.decision_agent import DecisionAgent
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator
from sem_defect_hunt.explorer import CoarseExplorer

tiles = CoarseExplorer().generate_spiral_waypoints(mag=2000)         # Waypoint objects or (x, y) pairs
agent = DecisionAgent(calibrator=DirectionalSplitCalibrator(), detector=my_detector, align_at=(x, y), confirm_snr=3.0, typical_snr=2.5)
found = agent.find(session, tiles, search_mag=2000, zoom_mag=4000, brief=challenge["brief"])
if found.ready:
    print(found.x_m, found.y_m)
```

| `found.status` | Meaning |
|---|---|
| `verified` | Seen again in a fresh, centred picture that is in focus and large enough. The only status with `ready == True` |
| `uncertain` | There is a candidate, but a check failed. `found.checks` says which |
| `rejected` | Every candidate was refuted by a closer look |
| `not_found` | No candidate |
| `budget_exhausted` | Time or actions ended before the last checks |

`found.chance` is the confidence in the candidate. It is not permission to submit.

- **Set `confirm_snr` and `typical_snr` for each detector.** The defaults (8 and 15) belong to a detector that is not in this repository.
  `DefectDetector` and `VoidAndDefectDetector` gave about 5 with a broken wire and 1 without in the stand-in scene, so 3 and 2.5 fit there.
  In that scene neither of them saw the break at 2000x or 3300x, only at about 4500x and above. Check this before choosing `search_mag`.
- `align_at`: a place with edges in both directions, for example the border between the M3 and M4 wires. Never the defect itself:
  repeated scanning leaves a dark square that hides it (practice track-crack, 15 December).
- `same_pattern=True` when all tiles show the same pattern. Then a blurred tile is noticed at once. For different patterns sharpness
  cannot be compared; there the agent realigns when nothing was found or when the answer is out of focus.
- The stage has to be level (tilt 0). Rotation is taken from the session.

## Last checks

1. Move to the candidate, take a new picture, find it again, move to the new position.
2. Try focus, stigX and stigY on both sides. If one side is sharper, the answer is out of focus.
3. Last picture at the final settings: seen, centred within 0.3 um, at least 15 px large. The microscope stays in this state.

A candidate larger than 400 px is looked at again at half the magnification. A real one is then half as large and is judged there. An
empty picture gives about 800 px again and is dropped.

This needs 8 actions. 10 actions and 20 s are kept for it, and no command is sent beyond the limits, also not by a calibrator.

## Rules

1. There is exactly one target, so the chances of all candidates and of the part not seen yet add up to 1.
2. The next step is the one that gains the most chance per second.
3. Stop when one more step costs more than it can gain (score falls by 1.1 % per 10 s).
4. Three or more equal hits on one line are the edge of a pattern, not a defect.

## State

- `DecisionAgent` has only been tested offline, on simple drawings. Numbers: `compare_versions.txt`.
- **A confident wrong detector is not caught.** `DefectDetector` scores the edge of an empty gold pad (3.9) as high as a pad with a
  crack (4.0). With it, pad-crack gave 9 wrong "verified" answers in 12 runs. Use a detector only for tasks where its scores with and
  without a defect differ.
- `DecisionAgent` returns a position. It does not measure, so particle-size, patch-unetched and cone-angle are not supported.
- `focus_tol` decides how strict the last check is. The default refuses a blur radius above about 0.1 um. What the server accepts is
  not known; compare with practice verdicts before loosening it.
- With strong astigmatism, as in practice track-crack, neither calibrator on main brings the beam into focus, so nothing is verified.
- On real track-crack frames `DefectDetector` and `VoidAndDefectDetector` found nothing: they returned the middle of the frame, about
  800 px large, although the blurred break was visible to the eye. Such hits are now ignored.
- How far the server's stigmators move the focus per unit is not known. The stigmator part of check 2 depends on it (`stig_tol`).
- The policy ran inside a separate practice script. Correct: patch-etched, patch-unetched, pad-crack.
