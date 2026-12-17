# SEM 3.2 alignment: v2.2.1 improvement report

**Version:** v2.2.1, `PreparedCalibrator` defaults `streak_gate=True`, `retry_remedy=True`
([prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py)), with `streak_check`,
`apply_remedy` and a remedy check in `charging_guard`
([specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py)).

**Previous version:** v2.2 ([v2.2 report](v2_2_improvement_report.md)). With both flags set to False,
v2.2.1 behaves exactly like v2.2.

**Owner:** Mengkun Tian (SEM image optimization). **Date:** 16 Dec 2026.

**Status:** offline tested (87 tests); live sandbox validated (section 3). Practice: see section 4. Not
run on scored challenges.

## 1. Why

Two failures from the v2.2 tests ([handover report](../../report/handover/README.md), sections 4.10 and
4.13):

| Failure | Evidence |
|---|---|
| **False "ready" on streak frames** | Practice cone-angle re-test: after the switch to low vacuum the streaks stayed (19 to 29 % of the rows). v2.2 reported "ready" at 2000x on frames of pure streaks, exactly at the WD − 90 µm prior. The pass with the `edge` score did the same |
| **No coat on uncoated insect** | Sandbox, very far starts (1.4 to 1.9 mm): the instrument reported charging, but the frames were under both guard thresholds (clipped 15 % and 2 %, changing rows 3 % and 2 %). v2.2 did not coat and failed in both trials |

## 2. What changed

| Step | v2.2 | v2.2.1 | Cost |
|---|---|---|---|
| Streak gate | A pass that verifies its peak returns "ready" | Before "ready", `streak_check` on the final frame: if more than 10 % of its rows are bright lines and the instrument does not report `charging: False`, one more frame at the same settings; if more than 6 % of the rows change between the two, the pass becomes `hold_charging_streaks`. The hold then triggers the structure survey, which moves to a fresh area | Free on clean frames; 1 frame when the final frame looks streaky |
| Remedy retry | A first pass that holds goes to the survey | If the first pass holds, the instrument reports `charging`, the specimen is uncoated and not in low vacuum: coat (or low vacuum where coating is locked), then the same pass again; the survey only if that also fails | A coat (about 8 requests, 3.5 s of wall time) and a second pass, only on a failed first pass |
| Remedy check | The guard applied the remedy and returned | When the guard acted on streaks, it measures them again after the remedy (2 frames) and logs `remedy_check` (`worked` True / False) | 2 frames, only after a streak remedy |
| Busy server during the coat (added after the sandbox run, section 3.4) | Raw session calls; any exception in the coat meant "refused" and led to low vacuum | All chamber requests retried on 429 / 503; after an error the read-outs decide: coated → finish the cycle (`restore_column`), still uncoated → low vacuum | One read-out, only after an error |

Not changed: the guard's thresholds, the focus and stigmator searches, the defaults of v2.2 otherwise. No
escalation beyond coat / low vacuum was added (BSE detector, higher pressure), because none is validated.

Offline tests (`StreakGateTest` in [test_prepared_alignment.py](../../tests/test_prepared_alignment.py)):

- streaky frames (20 % of the rows, changing every frame) end in `hold_charging_streaks` instead of "ready";
- clean frames cost no extra frame;
- a specimen that is featureless until coated: the first pass holds, the retry coats, the second pass ends
  ready within 20 µm;
- with `retry_remedy=False` it does not coat.

## 3. Measured effect (live sandbox)

All runs: live sandbox, seed 11, the same seeded starts as the v2.2 validation, unscored. Logs in
`outputs/sandbox/validation/v221_*`.

### 3.1 Regression on clean specimens: identical to v2.2

10,000x, far starts (100 to 300 µm out of focus, stigmator error 0.1 to 0.3), uncoated cpu and mems, 6
trials each, compared trial by trial with v2.2 (`v22w_10k_far`):

| | v2.2 | v2.2.1 |
|---|---:|---:|
| Success (focus within 20 µm and stigmators within 0.05) | 9 / 12 | 9 / 12 |
| Median focus error | 6.5 µm | 6.5 µm |
| Median stigmator error | 0.043 | 0.043 |
| Mean frames | 38.25 | 38.25 |

Every trial gave the same status, frame count and end settings. The streak gate never fired: no final frame
had more than 10 % bright-line rows, so the gate did not even take its extra frame. The misses are the same
three as in v2.2 (cpu trial 3, mems trials 1 and 4; section 3.2 of the handover report).

### 3.2 Uncoated, charging specimens: the guard run (order effect)

Very far starts (1.0 to 1.9 mm), uncoated, 2 trials each, methods in the order v2.1, v2.2, v2.2.1 on the same
field ([sandbox_v22_guard.py](../../scripts/sandbox_v22_guard.py)):

| Specimen | v2.2 | v2.2.1 |
|---|---|---|
| insect | ready at 337 µm off (false), hold at 1396 µm | **ready, −0.6 and +1.5 µm, stigmators 0.021 and 0.029** |
| pic | ready, +3.0 and −0.4 µm (coated) | ready, −26 and −2.4 µm (already coated by v2.2) |
| metalens | ready, +10.6 and −0.0 µm (coated) | ready, −3.4 and +0.6 µm (already coated by v2.2) |

**The insect result is not an effect of the new code.** Neither new step fired. On the insect, v2.2's guard
measured 2.9 % and 2.1 % changing rows (limit 6 %) and did not coat. v2.2.1 ran next on the same field,
after more dose: 14.1 % and 9.6 %, so the ordinary guard coated. On pic and metalens, v2.2.1 started on the
specimen v2.2 had coated.

### 3.3 Uncoated, charging specimens: v2.2.1 alone on fresh specimens

The same starts, v2.2.1 only, a fresh uncoated session per trial:

| Specimen, trial | Guard | Result |
|---|---|---|
| insect 0 | changing rows 12 % → coated, remedy check: 0 % after | **ready, −1.2 µm, stigmators 0.020** |
| insect 1 | changing rows 12 % → coated, 0 % after | **ready, +1.3 µm, stigmators 0.029** |
| pic 0 | changing rows 12 % → coated, 0 % after | **ready, +1.0 µm, stigmators 0.026** |
| pic 1 | changing rows 12 % → coat request failed (503 server busy) → low vacuum | **hold_flat_curve** (see 3.4) |

Even on fresh specimens the ordinary guard coated, so the new steps again did not fire. On the insect the guard
decision is borderline and varies from run to run (2 to 14 % changing rows on the same start). The remedy
retry is the backstop for the runs where it falls below the limit.

### 3.4 New bug found and fixed: a busy server turned a coat into low vacuum

On pic trial 1 the coat request returned HTTP 503 ("server busy, try again shortly").
`LiveAlignmentSession` retries 429 and 503 on its own calls, but `coat()` used raw session calls for
vent, pump, beam on and the read-outs, so the error escaped. `apply_remedy` took any exception as "coating
refused" and switched to low vacuum (60 Pa, LVD detector). The coat had in fact gone through (read-out
`coat: au` afterwards). The result was a coated specimen in low vacuum with the noisy LVD detector, and the
10,000x focus curve was flat.

Fix (v2.2.1, before any practice run used the coat path except particle-find, see the practice report):

- every raw session call in `specimen_prep` and `prepared_alignment` goes through `live._call` (helper
  `_req`), which retries 429 / 503 and transport errors;
- the end of the coat cycle is a new `restore_column` (pump unless in vacuum, beam on unless on);
- after an error during the coat, `apply_remedy` reads the read-outs: if the specimen is coated, it
  finishes the cycle and returns "coated"; only a refused coat (still uncoated) falls back to low vacuum,
  after restoring vacuum and beam.

New offline tests (`RemedyErrorTest`): a busy pump is retried; an error after the coat finishes the cycle
without low vacuum; a locked coat still falls back to low vacuum. 87 tests pass.

The reference for pic trial 1 is not valid either (the simulator's autoFocus ran in low vacuum and did not
move), so that trial is excluded from the accuracy numbers.


### 3.5 The remedy retry alone (guard disabled on purpose)

Because the guard coated in every run above, the retry was tested on its own: method `v221_noguard` in
[sandbox_v22_guard.py](../../scripts/sandbox_v22_guard.py) sets the guard's thresholds out of reach for
that call only, so the first pass runs uncoated and only the new steps can coat. The same starts, fresh
uncoated sessions:

| Specimen, trial | First pass | Remedy retry | Result | Frames |
|---|---|---|---|---:|
| insect 0 | `hold_flat_curve` | coated, second pass | **ready, −0.6 µm, stigmators 0.022** | 62 |
| insect 1 | `hold_flat_curve` | coated, second pass | **ready, +3.4 µm, stigmators 0.028** | 58 |
| pic 0 | `hold_flat_curve` | coated, second pass | **ready, +0.8 µm, stigmators 0.024** | 61 |
| pic 1 | `hold_flat_curve` | coated, second pass | **ready, −0.2 µm, stigmators 0.021** | 59 |

**4 of 4 ready**, where v2.2 with the same guard miss failed on the insect (ready at 337 µm off, and a
hold). The backstop costs 10 to 14 frames more than a coat decided by the guard (44 to 51 frames, section
3.3). The streak gate did not fire here (no pass ended "ready" on streaks); it fired live in practice
(section 4).

### 3.6 Weak signal: BSE at 4 kV (practice problem 11)

Three practice problems start with the BSE detector at 3.5 to 6 kV and failed at 10,000x. To test whether
the detector and kV cause this, the practice column was set in the sandbox: coated cpu (so that charging
does not interfere), `detector=bse hv=4000 spot=6`, applied after the reference; the same seeded far starts
(100 to 300 µm, stigmator error 0.1 to 0.3); dwell 3 µs (default), 10 µs and 30 µs
([sandbox_validate_alignment.py](../../scripts/sandbox_validate_alignment.py) `--column`, methods `v221`,
`v221_d10`, `v221_d30`).

| Magnification | Dwell 3 µs | Dwell 10 µs | Dwell 30 µs |
|---|---|---|---|
| 10,000x: ready / focus error / stigmator error | 3 of 3; −0.4, −1.9, +0.4 µm; 0.041, 0.011, 0.059 | 3 of 3; −0.4, −0.7, +0.1 µm; 0.041, 0.010, 0.027 | 3 of 3; −0.4, −0.9, +0.4 µm; 0.041, 0.011, 0.007 |
| 2000x: ready / focus error | 3 of 3; −1.2, +45.8, −2.8 µm | 3 of 3; −1.2, +13.8, −2.8 µm | 3 of 3; −1.2, +13.8, −2.8 µm |

(At 2000x the stigmators are not searched, by design, so their error stays at the start value.)

- **Not reproduced.** BSE at 4 kV with spot 6 aligns as well as the ETD did on this field. The sandbox
  current at spot 5 to 6 is about 14 to 20 pA, close to the practice runs (10.7 to 16.6 pA), so the current
  does not explain it either.
- The simulator's autoFocus moved by 6 µm and the stigmators by 0.001 between the ETD at the default kV and
  BSE at 4 kV: switching the column does not move the optimum much.
- A longer dwell helped once at 2000x (+45.8 → +13.8 µm) and made no difference otherwise.

So the practice failures on BSE starts are more likely caused by the fields (little structure at 10,000x:
a particle interior, a gradient), by uncoated charging (track-crack) and by the specimen's yield
(particle-find hit the brightness limit at 2000x) than by the detector alone. Next test: an uncoated,
low-texture field with BSE at 4 kV.

**The same with the ETD at 4 kV** (`detector=etd hv=4000 spot=6`, same starts):

| Magnification | Dwell 3 µs | Dwell 10 µs | Dwell 30 µs |
|---|---|---|---|
| 10,000x: ready / focus error / stigmator error | 3 of 3; −0.4, +0.3, +0.5 µm; 0.041, 0.007, 0.011 | 3 of 3; −0.4, +0.3, +0.6 µm; 0.041, 0.008, 0.010 | 3 of 3; −0.4, +0.3, +0.6 µm; 0.041, 0.007, 0.010 |
| 2000x: ready / focus error | 3 of 3; −1.2, +13.8, −2.8 µm | 3 of 3; +24.8, +13.8, −2.8 µm | 3 of 3; −1.2, +13.8, −2.8 µm |

- On this field the ETD and BSE at 4 kV align equally well; the ETD is slightly tighter on the stigmators
  at 10,000x (at most 0.041 against 0.059).
- The simulator's autoFocus is identical for the two detectors at 4 kV: **the detector does not move the
  focus.**
- BSE needs far more gain for the same exposure: brightness 25 to 30 and contrast 67 to 73, against 1 to 5
  and 45 for the ETD. Its signal is weaker, but on coated cpu still enough.

**Conclusion for practice problem 11:** the detector is not the main cause. Switching to the ETD costs
nothing in focus and gives more signal, so it remains a cheap thing to try on a weak BSE start, but the
practice failures need the field and charging fixes first.

## 4. Practice (batch of eight problems)

v2.2.1 ran on every practice problem except cone-angle, after a restart each, with no answer submitted
([practice report](../../report/practice/README.md), section "Batch"). Every new step fired live at least
once:

| Step | Where it fired | Outcome |
|---|---|---|
| Streak gate | particle-size, 2000x: the first pass ended "ready" on a streaky frame (24 % bright-line rows, 9.9 % changing) | Became `hold_charging_streaks` → coat → second pass → survey → **ready** |
| Remedy retry | particle-find, particle-size, track-short, patch-etched, patch-unetched, gap-particle (first pass held, the instrument then reported charging) | Coated and re-ran; 5 of 6 ready at 2000x afterwards. particle-find stayed on hold (too little signal, BSE at 4 kV) |
| Remedy check | after streak remedies | Logged; no remedy failed in the batch |
| Gun watchdog (v2.2, first live trigger) | pad-crack, 2000x frame 24: T 0.135 | Re-aligned (12 writes, T 1.000), same optimum as before; the pass ended **ready** |

Results: 2000x ready on 7 of 8, 10,000x ready on 3 of 8. The 10,000x misses come from weak signal on BSE
starts (3), featureless fields (2, verification within 25 µm), and charging streaks that build up after
the guard's check. A new exposure problem was found after coats (6 to 7 saturated frames during a search).
These are open; see the practice report, problems 11 to 15. The weak-signal failures were not reproduced in
the sandbox with BSE alone (section 3.6).

## 5. Verdict

- **Keep v2.2.1 as the default.** On clean specimens it is identical to v2.2 (section 3.1). The two new
  steps rescued real failures live: the remedy retry on the uncoated insect (section 3.5) and on six practice
  problems, and the streak gate on particle-size. The 503 fix removes a failure that turned a successful
  coat into low vacuum.
- **Cost:** nothing on clean frames; one frame for a streaky final frame; a coat plus a second pass (about
  10 to 15 more frames) only after a failed first pass.
- **Not fixed:** escalation when coating is locked (cone-angle), streaks that start after the guard's one
  check, the exposure during a search after a coat, and the failures on weak BSE starts (cause not
  confirmed).
