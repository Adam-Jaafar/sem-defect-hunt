# Decision module (Jie)

> **Status: V3.1. Tested offline only. Live validation in the sandbox is pending.** Do not use it for a scored run before
> `scripts/sandbox_check_decision.py` has confirmed the blur measurement on the server.
>
> V3 (commit 56fccda) must not be used on the server: it treats pictures of reduced resolution as if they had full resolution.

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
| `scripts/compare_versions.py` | V1, V2 and this version with identical seeds. Output: `compare_versions_v3.txt`, earlier `compare_versions.txt` |
| `scripts/benchmark_decision.py` | Compares four ways to decide, without images. All error rates and costs assumed. Output: `benchmark.txt` |
| `scripts/compare_calibrators.py` | Tries the calibrators on wires seen through an astigmatic beam. Offline |
| `scripts/decision_scene.py` | The stand-in microscope for the tests and the whole-run benchmark |
| `scripts/sandbox_check_decision.py` | Live check in the unscored sandbox: is the blur measured right, what do calibrators and recovery leave |
| `tests/test_decision.py`, `tests/test_decision_agent.py` | Tests |

## Use

```python
from sem_defect_hunt.decision_agent import DecisionAgent
from sem_defect_hunt.decision_profiles import plan_for

plan = plan_for(challenge["brief"], [DefectDetector(), VoidAndDefectDetector()])
agent = DecisionAgent(calibrator, plan.detector, confirm_snr=plan.confirm_snr, typical_snr=plan.typical_snr, trusted=plan.trusted,
                      same_pattern=plan.same_pattern, centre_tol_m=plan.centre_tol_m, max_drift_m=plan.max_drift_m,
                      align_at=(x, y))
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
| `unresolved` | Nothing confirmed, but some picture was blurred, black, white or taken after a drift, so a defect cannot be ruled out |
| `budget_exhausted` | Time or actions ended before the last checks |

A verified position is not a measurement. For the measuring tasks (particle size, patch side, cone angle) `plan.answer` is `"measure"` and
nothing is verified: `particle-size` can use the position to start, then the measurement module has to take over.

`found.chance` is the confidence in the candidate. It is not permission to submit.

- **Thresholds depend on the detector and the task.** They are in `decision_profiles.py`, read off simple drawings. A pair that is not in
  the table is used for searching but never verifies an answer (`trusted=False`).
- `align_at`: a place with edges in both directions, for example the border between the M3 and M4 wires. Never the defect itself:
  repeated scanning leaves a dark square that hides it (practice track-crack, 15 December).
- `same_pattern=True` when all tiles show the same pattern. Then a blurred tile is noticed at once. For different patterns sharpness
  cannot be compared; there the agent realigns when nothing was found or when the answer is out of focus.
- The stage has to be level (tilt 0). Rotation is taken from the session.

## Is the picture good enough?

If the focus setting is more than 150 um away from the stage height, it is first set to the stage height. Then six small pictures at
`align_at` (settings, focus on both sides, stigmators on both sides, settings again) give the rest of the blur in um, for wires at any
angle:

| Diagnosis | How it is recognised | What the agent does |
|---|---|---|
| `sharp` | blur radius at most 0.18 um | No calibration. If nothing is found in a region, nothing is there: next region |
| `defocus` | both edge directions want the same focus change | Moves the focus by the measured amount, at most twice |
| `astigmatism` | they want different ones, or the stigmators change the sharpness | Calibrates once. If it stays, nothing is verified |
| `exposure` | more than 60 % of the pixels black or white | Calibrates once (contrast and brightness included) |
| `changed` | the same settings gave another picture: movement, slight charging | Next place in `align_at`, then calibrates once |
| `charging` | the picture is nearly all white, or the server reports `charging` and the contrast is washed out | Calls the recovery procedure, see below |
| `no_signal`, `unknown` | no edges, or in one direction only | Next place in `align_at`, then calibrates once |

`align_at` takes one place or a list, best first. A focus peak counts only if the curve has the width that belongs to the fineness of the
pattern: about 90 um out of focus fine wires look sharp a second time, with inverted contrast.

Safeguards of the check:

- The stigmator trials are taken on both sides of the settings in use. If a control is too close to its limit for that, the answer is
  `unknown`, never `sharp`.
- The trial must have an effect. One that is too weak or too strong is repeated once at a better size (2 pictures). In simulation this works
  for stigmators of 100 to 800 um per unit.
- The first and the last picture must show the same pattern (their spectra are compared). Noise has edge energy too, but no pattern.

The result is valid for one hunt only, and only while focus minus stage height and the stigmators stay the same. If they change, the check
is repeated, at most twice; after that nothing is verified and nothing is ruled out. The server may not report that the specimen is higher
at the target than at `align_at`. So the focus is measured there too, before an answer is verified and before "nothing there" is said:
3 small pictures, 4 actions (`local_check`). A difference above 12 um is corrected with the focus and measured again. If there are too few
edges for this on bare film, `found.checks["local_focus"]` says `not testable` and the check at `align_at` alone decides. With
`same_pattern=True` there are always edges, so there it counts as `invalid` and nothing is verified. Then the target is looked at
once more, centred, at the final settings. Without
`align_at` the agent tries focus, stigX and stigY at the target instead; that costs 6 more actions and cannot tell the three cases apart.

A candidate larger than 400 px is looked at again at half the magnification. A real one is then half as large and is judged there. An
empty picture gives about 800 px again and is dropped. 10 actions and 20 s are kept for the end, and no command is sent beyond the limits.

## Which picture counts as evidence

Every picture is tested before anyone looks at its content. One that fails neither confirms nor refutes: the region or candidate stays open and
the hunt ends as `unresolved` or `uncertain` unless a good picture follows. `found.checks["fault"]` and `["local_fault"]` name the reason:
`charged`, `exposure` (black or white), `frozen` (an old picture), `stage` or `settings` (not what was asked for), `drift` (shifted by charge
further than `plan.max_drift_m`, half the allowed error of the task), `no edges`, `softer than beside it`.

Before "nothing there", the focus is measured in the last region and, if all show the same pattern, in up to three that looked softer than the
best one. So the order of the regions does not decide.

At the start tilt and beam shift are set to zero if they are not (one action). One action of the budget is always left for the answer. Time is
counted by the server's clock when it reports one.

## Fresh fields for the focus measurement (optional)

On insulators each further picture of one field is charged more, which looks like a focus change. With

```python
DecisionAgent(..., align_step=(0, 20e-6), local_step=(0, 20e-6))  # along the wires: M4 runs along y
```

every picture of the focus checks is taken on a new field, 20 um further along the pattern. The target itself is then seen 3 times instead of 6.
What this cannot see, a target that alone is higher, is found by comparing sharpness: the last picture of the target must reach 0.85 of the edge
strength beside it (sharp: 1.04, blur radius 0.20 um: 0.73, in simulation). If not, the focus is measured on the target after all.
Off by default: the pattern has to go on for 60 um, and it has not been tried on the server.

## Calibrators of the alignment package

```python
agent = DecisionAgent(PreparedCalibrator(coat="never"), ..., align_at=(x, y))
```

- It gets a `LiveAlignmentSession` around the session with the budget, so its commands are counted and limited like all others.
- It works at 5000x, below which it leaves the stigmators alone (`align_mag` changes that). The magnification is set also without `align_at`,
  and read back; if the server did not take it, nothing is calibrated.
- `coat="never"` is required: only one part may treat charging, and that is `on_charging`.
- Whatever goes wrong inside a calibrator, the settings from before come back and the hunt goes on.
- Stigmators that were proven sharp are set again later in the same run, at the same voltage and spot, instead of calibrating once more. Another
  session starts from nothing.

## What was checked on saved pictures of the server

Two focus series of 15 December, 2000x, 512 x 384, 25 pictures each, read again from disk. Nothing was set or measured anew.

- The server does send 1024 x 768 pixels with every value repeated in a 2 x 2 block, so the reduction to true resolution is needed.
- Sandbox series: three pictures 30 or 40 um apart, reduced, were accepted in 37 of 38 cases. The focus came out with a median error of 3 to 5 um
  against the whole series, the worst of them 44 um off.
- Track-crack series, with stronger astigmatism, wires only: 11 of 18 accepted, median error 5 to 7 um; the others were refused, which leads to a
  new check or no verdict.
- Not independent: the blur per um of defocus was once taken from the sandbox series. The stigmator part, 5000x and whole hunts could not be
  checked this way.

## Check in the sandbox first

```
python scripts/sandbox_check_decision.py
```

Needs the alignment package from main. Unscored. Without options it only checks the blur measurement (nine rows); `--parts` adds `calibrate`,
`switch`, `charge`, `recover` and `cone`. It never has more than one session open. It stops when a session is already open with the key. Look at `valid`, `complete` and `failed` in
`result.json` before using any number. The numbers in this file come from simulation; this script measures the same things on the server.

## Charging

The first picture at `align_at` is judged before any optical check. The same test runs on every later picture.

```python
from sem_defect_hunt.decision_agent import charging_recovery, recovery_for

agent = DecisionAgent(..., on_charging=recovery_for(challenge))  # reads "locked", "specimen" and the brief of the task
agent = DecisionAgent(..., on_charging=charging_recovery(remedy="coat", first=(...), after=(...), locked=(...)))      # or everything by hand
```

`charging_recovery` is configurable and puts `specimen_prep.charging_guard` of the alignment package in the middle:

1. `first`: settings that cost less than a coating. For the chip tasks `recovery_for` tries backscatter detector, 5 kV, spot 5. Our own practice
   pictures of the chip were taken with it, uncoated: no charging, good contrast at 2000x and 4000x.
2. `charging_guard`: gold coating, or low vacuum where the coating is locked (cone-angle). Not started when the budget cannot finish it.
3. Signal check: still dark, white or featureless? Only then `after` is tried, one by one: backscatter detector, 20 kV, 30 kV. The voltage is
   never raised without a coating (also one from before counts), and for the cone-angle voltage and spot stay as they are, because the measurement is calibrated there.
   What does not help is taken back. **Which of these helps is not known yet; change the list when the sandbox results are there.**

Any other `procedure(session)` works too. After a change of the detector the first picture has old rows and is thrown away, unless the
procedure says that it has waited itself (`procedure.settles = True`).

This module only decides when to call the procedure: when a picture is useless because of charge, or when the charge drift at the target is
too large. It is called at most once per hunt and may use 40 actions (`recovery_actions`). If a control is locked (coating in the cone-angle
tasks), the refusal is noted and the hunt goes on. Without a procedure the hunt ends as `unresolved` with
`found.checks["diagnosis"] == "charging"`; the caller can then run the procedure and call `find` again.

- Voltage, vacuum, chamber pressure in low vacuum, coating, probe size and detector are part of what the check is valid for. Whoever changes
  one of them, the optics are checked again before the next decision.
- The `charging` flag does not show everything. In our sandbox pictures of the metalens one frame looked good and had no flag, but the
  server's status text gave a charge drift of 8.7 um: the whole picture was shifted. So a drift above half the allowed error of the task counts
  as charging too: `charging_recovery` goes on until it has stopped, and no answer is verified before. In the track-crack practice run it was at
  most 0.07 um.
- Checked on 21 real sandbox pictures: the 3 useless ones were recognised, none of the other 18 was called charged. The way from the decision
  through a recovery to a new check has only been tested in simulation.

## RefFreeDetector (branch nj/integration-v1)

`plan_for(brief, [RefFreeDetector(task_id)])` knows it for five tasks, with the scores that its author recommends (8 and 12). A detector that
was made for another task is never trusted. patch-etched is not trusted yet: the detector did not see the square in our drawing.

It finds the break in wires blurred by strong astigmatism. That gives the right position, not a sharp picture: in the benchmark of that branch
(V2 of this module, ColumnCalibrator) all 9 positions were right, but the true blur radius was 0.34 to 0.56 um, and V2 called them verified.
This version returns them as `uncertain`, position included. A calibrator that removes the astigmatism is still needed.

## Rules

1. There is exactly one target, so the chances of all candidates and of the part not seen yet add up to 1.
2. The next step is the one that gains the most chance per second.
3. Stop when one more step costs more than it can gain (score falls by 1.1 % per 10 s).
4. Three or more equal hits on one line are the edge of a pattern, not a defect.

## State

- `DecisionAgent` has only been tested offline, on simple drawings with a level stage and a full beam. Numbers: `compare_versions_v3.txt`.
- The check assumes that stigX acts along the axes of the unrotated scan, and takes the scan rotation out while it looks. Not checked on
  the server.
- `DecisionAgent` returns a position. It does not measure, so particle-size, patch-unetched and cone-angle are not supported.
- What blur the server accepts is not known. `max_blur_um` (0.18) has to be compared with practice verdicts.
- `DefectDetector` cannot tell an empty gold pad from a cracked one. With it, pad-crack is searched but never verified.
- With strong astigmatism, as in practice track-crack, neither calibrator on main brings the beam into focus, so nothing is verified,
  whichever detector is used.
- On real track-crack frames `DefectDetector` and `VoidAndDefectDetector` found nothing: they returned the middle of the frame, about
  800 px large, although the blurred break was visible to the eye. Such hits are now ignored.
- Strong charging is not solved. In a simulation with the charging that branch nj/integration-v1 reports for the chip (5.5 kV, spot 5), nothing is
  verified, with or without fresh fields; the result is nearly always `unresolved`. With weak charging 4 of 24 runs still ended as `rejected`
  although the target was there. In our own practice pictures (5 kV, spot 5, backscatter detector) the brightness of one place hardly changed
  over 6 pictures.
- How far the server's stigmators move the focus per unit is not known. The stigmator part of check 2 depends on it (`stig_tol`).
- The policy ran inside a separate practice script. Correct: patch-etched, patch-unetched, pad-crack.
