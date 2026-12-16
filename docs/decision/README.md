# Decision module (Jie)

Decides the next step of a hunt: look at the next tile, zoom in, refocus, answer or stop. It contains no image code.
All files are new; no shared file is changed.

| File | Contents |
|---|---|
| `src/sem_defect_hunt/decision.py` | `Policy`: the rules. Standard library only |
| `src/sem_defect_hunt/decision_agent.py` | `DecisionAgent`: runs the policy with any calibrator, detector and search order. It never submits |
| `src/sem_defect_hunt/decision_checks.py` | Image checks before an answer counts as verified |
| `scripts/benchmark_decision_agent.py` | Whole runs of `DecisionAgent` with the real modules. Offline. Output: `benchmark_agent.txt` |
| `src/sem_defect_hunt/decision_profiles.py` | Which detector, thresholds and magnifications for which task |
| `scripts/check_diagnosis.py` | How often the reason for a poor picture is named correctly |
| `scripts/compare_versions.py` | V1, V2 and this version with identical seeds. Output: `compare_versions.txt` |
| `scripts/benchmark_decision.py` | Compares four ways to decide, without images. All error rates and costs assumed. Output: `benchmark.txt` |
| `scripts/compare_calibrators.py` | Tries the calibrators on wires seen through an astigmatic beam. Offline |
| `scripts/decision_scene.py` | The stand-in microscope for the tests and the whole-run benchmark |
| `tests/test_decision.py`, `tests/test_decision_agent.py` | Tests |

## Use

```python
from sem_defect_hunt.decision_agent import DecisionAgent
from sem_defect_hunt.decision_profiles import plan_for

plan = plan_for(challenge["brief"], [DefectDetector(), VoidAndDefectDetector()])
agent = DecisionAgent(calibrator, plan.detector, confirm_snr=plan.confirm_snr, typical_snr=plan.typical_snr, trusted=plan.trusted,
                      same_pattern=plan.same_pattern, centre_tol_m=plan.centre_tol_m, align_at=(x, y))
found = agent.find(session, tiles, plan.search_mag, plan.zoom_range, brief=challenge["brief"])   # tiles: Waypoints or (x, y) pairs
if found.ready:
    print(found.x_m, found.y_m)
```

| `found.status` | Meaning |
|---|---|
| `verified` | Seen again in a fresh, centred picture that is in focus and large enough. The only status with `ready == True` |
| `uncertain` | There is a candidate, but a check failed. `found.checks` says which |
| `rejected` | Every candidate was refuted by a closer look |
| `not_found` | No candidate, and the pictures were good enough to say so |
| `unresolved` | Nothing found, but the pictures were too blurred to rule a defect out |
| `budget_exhausted` | Time or actions ended before the last checks |

`found.chance` is the confidence in the candidate. It is not permission to submit.

- **Thresholds depend on the detector and the task.** They are in `decision_profiles.py`, read off simple drawings. A pair that is not in
  the table is used for searching but never verifies an answer (`trusted=False`).
- `align_at`: a place with edges in both directions, for example the border between the M3 and M4 wires. Never the defect itself:
  repeated scanning leaves a dark square that hides it (practice track-crack, 15 December).
- `same_pattern=True` when all tiles show the same pattern. Then a blurred tile is noticed at once. For different patterns sharpness
  cannot be compared; there the agent realigns when nothing was found or when the answer is out of focus.
- The stage has to be level (tilt 0). Rotation is taken from the session.

## Is the picture good enough?

Five small pictures at `align_at` (focus on both sides, stigY on both sides) give the rest of the blur in um. Then:

| Diagnosis | How it is recognised | What the agent does |
|---|---|---|
| `sharp` | blur radius at most 0.18 um | No calibration. If nothing is found in a region, nothing is there: next region |
| `defocus` | vertical and horizontal edges both want the same focus change | Moves the focus by the measured amount, at most twice |
| `astigmatism` | they want different ones, or stigY changes the sharpness | Calibrates once. If it stays, nothing is verified |
| `no_signal`, `unknown` | no edges, or in one direction only | Calibrates once |

The result stays valid while the settings do, so at the end only the target is looked at again, centred, at the final settings. Without
`align_at` the agent tries focus, stigX and stigY at the target instead; that costs 6 more actions and cannot tell the three cases apart.

A candidate larger than 400 px is looked at again at half the magnification. A real one is then half as large and is judged there. An
empty picture gives about 800 px again and is dropped. 10 actions and 20 s are kept for the end, and no command is sent beyond the limits.

## Rules

1. There is exactly one target, so the chances of all candidates and of the part not seen yet add up to 1.
2. The next step is the one that gains the most chance per second.
3. Stop when one more step costs more than it can gain (score falls by 1.1 % per 10 s).
4. Three or more equal hits on one line are the edge of a pattern, not a defect.

## State

- `DecisionAgent` has only been tested offline, on simple drawings. Numbers: `compare_versions.txt`.
- Starting conditions in these tests are easier than in the real tasks: level stage, full beam, at most 40 um out of focus.
- `DecisionAgent` returns a position. It does not measure, so particle-size, patch-unetched and cone-angle are not supported.
- What blur the server accepts is not known. `max_blur_um` (0.18) has to be compared with practice verdicts.
- `DefectDetector` cannot tell an empty gold pad from a cracked one. With it, pad-crack is searched but never verified.
- With strong astigmatism, as in practice track-crack, neither calibrator on main brings the beam into focus, so nothing is verified.
- On real track-crack frames `DefectDetector` and `VoidAndDefectDetector` found nothing: they returned the middle of the frame, about
  800 px large, although the blurred break was visible to the eye. Such hits are now ignored.
- How far the server's stigmators move the focus per unit is not known. The stigmator part of check 2 depends on it (`stig_tol`).
- The policy ran inside a separate practice script. Correct: patch-etched, patch-unetched, pad-crack.
