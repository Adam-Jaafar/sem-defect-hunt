# v2.2 on practice problems 1–9

**Owner:** Mengkun Tian (SEM image optimization). **Date:** 16 Dec 2026.
**Version tested:** v2.2 `PreparedCalibrator` ([prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py),
[specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py)); see the [v2.2 report](../../docs/alignment/v2_2_improvement_report.md).

**What was tested:** the column alignment only (gun, charging, focus, stigmators), not the hunt or the
answer. **Nothing was submitted.** Every run shows `attempts_used: 0`.

Every call went through the guarded client [practice.py](../../src/sem_defect_hunt/practice.py). It works
only on verified practice ids (`try-hunt-*`, title "Practice (0 points)") and refuses submit, feedback and
new sessions. Give-up and restart go only through the explicit methods `give_up_practice` and
`restart_practice`, which check the practice id and the open session first. They were used only with the
user's approval:

- give-up of track-short and gap-particle, to free their session slots;
- one restart of cone-angle, for the re-test.

The cone-angle re-test run was left open. Its budget runs out on its own, and that uses no attempt.

## The nine practice problems

All nine briefs were readable, and all nine titles start with "Practice (0 points)". Every brief says the
same about the start: "The stage starts off centre, tilted and rotated. The column is misaligned and the
image is out of focus. … Automatic corrections are off." The budget per run is 1200 s of wall time,
420 actions and 3 answers.

| # | Challenge | Title | Specimen | Task (tolerance) | Status when we started | Tested here | Alignment result |
|---|---|---|---|---|---|---|---|
| 1 | try-hunt-particle-find | Loose particle | varies | locate the particle centre (2 µm) | abandoned | No | – |
| 2 | try-hunt-particle-size | Particle diameter | varies | measure the diameter (4 %) | abandoned | No | – |
| 3 | try-hunt-pad-crack | Cracked pad | soimems | locate the crack middle (1.5 µm) | solved | No | – |
| 4 | try-hunt-track-crack | Open track | asic | locate an M4 wire break (0.6 µm) | abandoned | No | – |
| 5 | try-hunt-track-short | Short circuit | asic | locate an M3 short (0.6 µm) | available | Yes, 2 runs | Not valid: the gun was rewritten mid-run (problem 2) |
| 6 | try-hunt-patch-etched | Missing pillars | metalens | locate the missing square (3 µm) | solved | No | – |
| 7 | try-hunt-patch-unetched | Unetched film | metalens | measure the square's side (3 %) | solved | No | – |
| 8 | try-hunt-gap-particle | Electrode gap | soimems | locate a sub-µm particle (0.45 µm) | available | Yes, 2 runs | **ready at 10,000x** after the fixes of problems 3 and 4 |
| 9 | try-hunt-cone-angle | Pillar taper | metalens | measure the sidewall angle (10 %) | available | Yes, 3 runs (one after a restart) | **Fails** (problems 6, 8 and 10) |

Problems 1–4, 6 and 7 were already finished when this work started. They could not be started again without
a restart, which was not authorised for them. **They were not tested.**

## Summary of problems found

| # | Problem | Effect | Status |
|---|---|---|---|
| 1 | The gun starts misaligned (T 0.036 to 0.057, 1.2 to 1.7 pA) | Every frame is noise. No alignment can work | **Fixed:** `align_gun`, 12 writes, T 1.000, 30 to 34 pA |
| 2 | The gun controls get rewritten during the run, without any write of ours | Frames turn to noise again, mid-alignment or mid-verification | **Mitigated:** a watchdog in v2.2 re-aligns. Cause unknown |
| 3 | The survey move ignored the scan and stage rotation (306°) | The stage went about 250 µm away from the chosen patch | **Fixed:** rotation-aware move |
| 4 | Torn frame after a stage move | The first frame after the move back mixed rows from two fields | **Fixed:** one extra settle frame after stage moves |
| 5 | Focus does not carry back to the start field on a tilted stage (28°) | The patch's focus leaves the start field blurred | **Open** |
| 6 | Charging streaks: the guard missed them, and low vacuum does not stop them | Streaks clip only 0 to 17 % of a frame, yet add false sharpness. At 60 Pa they persist | Detection **fixed** (two-frame streak test). Remedy **open**: low vacuum did not remove the streaks in either cone-angle run |
| 8 | cone-angle: the focus search fails (coating locked; streaks; noisy low-vacuum frames at 10,000x) | First run: WD −7.7 mm. Second: the window edge. Re-test: hold at 10,000x | **Open** |
| 10 | v2.2 reports "ready" on streak frames | cone-angle re-test: "ready" at 2000x on frames of pure streaks | **Open** (new) |
| 9 | Low vacuum: the wait checked only the flag (0.5 s), not the pressure | Frames right after the switch were taken before the pressure was up | **Fixed:** wait for ≥ 90 % of the target pressure |
| 7 | Server and budget: a 120 s read timeout; wall-time budget; 2 session slots | The 2000x stage was lost once. Idle time is charged. A write after the budget ends the run | Timeout **fixed** (retry). The rest are **process rules** |

## Alignment results

| Run | Stage | Result | Valid? |
|---|---|---|---|
| track-short, column run 1 | 2000x, 10,000x | hold (unverified), hold (flat curve) | No: the gun had been rewritten (1.9 pA) |
| track-short, 200x survey | 2000x, 10,000x | lost (read timeout), hold (flat curve) | No: gun rewritten |
| gap-particle, column run | 2000x, 10,000x | ready, then hold with focus WD +3.6 mm | No: survey rotation bug (problem 3) |
| **gap-particle, traced run (fixes 3 and 4)** | 10,000x | **ready**; stigmators (−0.017, 0.014) → (0.133, 0.164); focus WD −164 µm; 52 frames; 46 s of budget, 60 actions | **Yes** |
| cone-angle, first run | 2000x, 10,000x | hold (unverified) at WD −7.7 mm, then −3.8 mm | Yes: a real failure (problem 8) |
| cone-angle, with the streak test and the focus window | 2000x, 10,000x | low vacuum switched on; hold (unverified) and hold (flat curve), both at WD −1.0 mm (the window edge) | Yes: still failing |
| **cone-angle re-test after a restart** | 2000x (aperture step on), 10,000x, 2000x (`edge` score) | **"ready" at 2000x on streak frames (false)**; hold (flat curve) at 10,000x on the test structure; "ready" again with the `edge` score (false) | Yes: still failing (problems 6, 8 and 10) |

## Problem 1. The gun starts misaligned

![Gun at start](figures/fig1_gun_at_start.png)

Every run started with the source tilt and shift (gtX, gtY, gsX, gsY) at 0. The gun transmission was
0.036 (track-short), 0.044 (gap-particle) and 0.057 (cone-angle), and the probe current 1.2 to 1.7 pA.
`autoSource` is locked. The frames carry no structure at all.

The `gunTransmission` read-out is an exact separable Gaussian: T = exp(−Σ k (x − x\*)²) with k = 16.7 for
the tilts and 10 for the shifts. All 56 read-outs of two alignments fit within 1.3 %:

![Gun model](figures/fig2_gun_model.png)

So the vertex of a parabola in log T through three settings is each axis's optimum, whatever the other
axes are. **Fix:** `specimen_prep.align_gun`, v2.2's step 0, uses one round of 3 settings per axis.
On gap-particle it reached T 0.044 → 1.000 and 1.5 → 34.3 pA in 12 writes, 26 requests and about 10 s of
budget, with no frames. On the cone-angle re-test it took 9 s and 13 actions.

**The optimum is not fixed.** Two alignments on track-short from different starts found the same optimum,
(−0.0881, −0.352, 0.1886, −0.2806). The restart of cone-angle kept every visible start control (stage,
tilt, rotation, focus, stigmators), but it changed the hidden gun misalignment. The optimum moved from
(−0.344, 0.035, −0.117, −0.273) to (0.344, −0.035, −0.273, 0.117): the same numbers, swapped and with
flipped signs. Never hard-code an optimum; align on the read-out each time.

## Problem 2. The gun controls get rewritten during the run

![Gun rewrite](figures/fig3_gun_rewrite.png)

After `align_gun` the controls were later found at other values, with no write of ours to them:

- track-short, twice: (−0.1975, −0.011, 0.124, −0.0266), T 0.059, 1.9 pA. Both times it happened between
  the current-vs-spot read-out and the first frame of v2.2 at 2000x. The two rewrites gave identical values.
- gap-particle, once: (0.1227, 0.2274, 0.2025, 0.1363), T 0.0036, 0.34 pA. It happened during our
  verification frames after the 10,000x alignment. The stigmator frames there scored 30x the focus
  frames, which is what noise does to a gradient metric.
- cone-angle: never, in three runs.

**Not the trigger.** Each action was tested one at a time, and T stayed 1.000 after each
([practice_gun_probe.py](../../scripts/practice_gun_probe.py)):

- resolution, dwell and magnification changes;
- one frame and three frames;
- 5 s idle;
- spot 5 and back;
- `beamShiftReset`;
- hv +1 kV and back;
- focus −20 µm and back;
- brightness and contrast;
- stigX (to its own value and +0.05) and stigY +0.05.

The trigger is still unknown. It may be a time or action-count event of the challenge, or a combination we
did not try. "misalign" appears in the challenge's list of locked actions, so the twin has such a
procedure.

**Mitigation:** every frame's read-outs already contain the transmission. v2.2 now checks it on every
frame. Below 0.9 it re-aligns the gun (about 12 writes) and takes the frame again, at most 3 times per
alignment. An offline test covers this. Scripts outside v2.2 should check the transmission too, before
trusting a frame.

## Problem 3. The survey move ignored the rotation

![Survey rotation](figures/fig4_survey_rotation.png)

The start field of gap-particle has no usable structure at 10,000x. The focus scan from −570 to
+330 µm found no peak, so the first pass ended on hold. v2.2 then surveys at 200x and moves the stage to
the most textured patch.

The practice runs start rotated: scan rotation 0.45 rad plus stage rotation 4.89 rad, 306° in all. The
move used the unrotated sandbox kinematics. So the stage went to a point about 250 µm from the chosen
patch (orange cross instead of the blue circle). On the column run the 10,000x alignment then ended on
hold with the focus 3.6 mm past the WD.

**Fix:** `find_structure` now uses `kinematics.pixel_to_stage_delta` with srot + rot, which was measured
earlier in the sandbox. A unit test checks the move at 0° and at 306°. With the fix, the same start went
to the patch (move +44, −277 µm), and the alignment ended **ready** with the stigmators corrected
(52 frames).

## Problems 4 and 5. Stage move back, and focus on a tilted stage

![Stage move and tilt](figures/fig5_stage_move_and_tilt.png)

**4. Torn frame (fixed).** The practice scripts ran with `settle_frames = 0` to save time. A stage move did
not count as a scan change, so the first frame after the 280 µm move back mixed rows from both fields
(middle panel). Stage keys (stageX, stageY, stageZ, rot, tilt) now trigger one extra frame of settling,
like a magnification change.

**5. Focus transfer on a tilted stage (open).** v2.2 aligns on the patch and carries focus and stigmators
back to the start field. That relied on a sandbox finding: the best focus moved by ≤ 11 µm over ±200 µm
of stage travel. The sandbox stage is flat. The practice stage is tilted 0.39 to 0.58 rad (28° on
gap-particle), so 277 µm of travel can change the surface height by up to about 130 µm. That is five
times the depth of field at 10,000x (about 25 µm). The start field is blurred with the patch's focus
(right panel).

The stigmator values still carry back, because they are a property of the column. Proposed fix:

1. predict the focus change from the stage geometry (travel along the tilt direction x sin(tilt)), with
   its sign and axis calibrated once in the sandbox at a known tilt;
2. then, if the start field has any structure, run a short focus search there.

## Problem 6. Charging streaks

![Charging streaks](figures/fig6_charging_streaks.png)

asic (track-short) at 1000x shows white line streaks. It also shows a dark square where earlier 10,000x
scans charged the surface. soimems (gap-particle) shows streaks on the right half at 10,000x.
`charging_guard` coated only when more than 20 % of the frame was clipped. The frames it checked were
under that (track-short at 2000x 13 %; gap-particle at 10,000x under 1 % when it ran), so the guard did
nothing.

Streaks are rows that jump far above the rows around them. They also add false gradient energy to the
focus metric.

**Detection (fixed).** `charging_guard` now counts the bright-line rows (`streak_rows`). Periodic
horizontal structure looks the same in one frame: sandbox mems at 500x gives 0.11. So when more than 10 %
of the rows are lines and the instrument reports charging, a second frame decides. Only rows that change
between the two frames count, because streaks are random and structure is fixed. Above 6 % the frame is
spoiled, and the guard coats, or switches to low vacuum where coating is locked.

| Pair of frames | Changing rows |
|---|---|
| metalens (cone-angle) | 0.07 to 0.19 |
| cpu, sandbox (charges) | 0.12 |
| soimems at the patch | 0 to 0.09 |
| mems 500x (structure) | 0.00 |
| clean frames | 0.00 |

**Remedy (open): low vacuum does not stop the streaks on cone-angle.** An earlier version of this report
said that it did. That was wrong: the streak-free frames came after the survey had moved the stage to a
fresh area. Counting the streak rows in every frame of both low-vacuum runs:

![Streak timeline](figures/fig9_streak_timeline.png)

- At the start position the streaks stayed at 17 to 29 % of the rows after the switch to 60 Pa, in both
  runs.
- They dropped to 0 % at once when the survey moved the stage (by 230 µm and 92 µm).
- On the new area they built up again with dose: from 0 % to 14 or 15 % within about 10 frames.
- Back at the start position, after about half a minute away, the first frame was clean.

So on this specimen the streaks follow the dose on each area, in low vacuum too. Candidate remedies, not
yet tested:

- a higher chamber pressure;
- the BSE detector (in the sandbox, uncoated insect showed no charging with BSE: drift 32 against
  294 nm/s);
- less dose per area (shorter dwell, fewer frames);
- aligning on a fresh area before coming back.

## Problem 8. cone-angle: the focus search fails

On cone-angle coating is locked and metalens charges. The task is to measure the sidewall angle of the
pillars "in the test area beside the metalens".

### First two runs

![cone-angle](figures/fig7_cone_angle.png)

**First run.** Line streaks filled every frame at 2000x. The clipped fraction was 0 %, so the guard did
nothing. The coarse search at 400x then took the streak and noise frames for sharp ones. It went out to
−1.7, +1.6, −5.0 and +4.8 mm and ended at WD −7.7 mm, the lens limit. The 10,000x pass started from there
and ended at −3.8 mm. The gun stayed aligned the whole run (T 1.000), so it was not the cause this time.

**Second run,** with the streak test, the low-vacuum pressure wait and a focus window of WD ± 1 mm
(`focus_window_m`). The guard fired and switched to low vacuum. The search stayed in the window but ended
at its edge (WD −1.0 mm) at 2000x and 10,000x. In the frames, the square test structure was sharp at
WD −90 to −290 µm. We suspected noisy low-vacuum frames and a field that moves with focus (aperture
misalignment). The run then ran out of budget while we analysed (problem 7).

**Sandbox reproduction (it did not reproduce).** Metalens, uncoated, low vacuum 60 Pa with the lvd detector
([sandbox_focus_metric_probe.py](../../scripts/sandbox_focus_metric_probe.py)). Both the provider score and
v2.1's noise-aware `edge` score peak at autoFocus's focus, at 2000x (−1000 to +1000 µm) and at 10,000x
(−500 to +500 µm). `align_aperture` did not converge in the sandbox: under lvd noise the wobble shift was
too noisy to measure (9 px at the reference aperture, 3 px with the aperture 0.39 off). v2.2 ended ready
within 12 µm with or without a deliberate aperture offset.

### Re-test after a restart

With the user's approval cone-angle was restarted once. It was re-tested in one script with no pauses
([practice_column_probe.py](../../scripts/practice_column_probe.py) `--restart --focus-probe --aperture
--extra-edge --record`). The run used 129 s and 135 actions of 1200 s and 420.

| Step | Budget used, cumulative (s / actions) | Result |
|---|---|---|
| Restart, gun alignment | 9 / 13 | T 0.057 → 1.000, 1.7 → 30 pA |
| 200x look, charging guard, focus probe at 2000x (9 focus settings, 3 aperture wobbles) | 33 / 40 | Guard: streaks 3 % on its first frames, not spoiled. Then every probe frame was streaks |
| v2.2 at 2000x with `aperture=True` | 58 / 65 | Guard: changing rows 19 %, switched to low vacuum. Aperture: wobble shift 13.6 px; the two Newton steps made it worse (16 to 18 px), so it kept the start aperture. **"ready" at exactly WD −90 µm (the prior), on streak frames** |
| v2.2 at 10,000x | 103 / 106 | Start field: streaks. The 500x survey moved 92 µm to the test structure (28x the centre's texture). There: hold (flat curve) |
| Verification at 10,000x (start position) | 117 / 120 | Streak frames; the scores mean nothing |
| v2.2 at 2000x with the `edge` score | 129 / 135 | "ready" at exactly WD −90 µm again, on streak frames |

![cone-angle re-test](figures/fig8_cone_angle_retest.png)

What the frames show (panel numbers in the figure):

1. The start is noise until the gun is aligned (panel 1).
2. Right after the gun alignment the start field streaks (panels 2, 3). Over the focus probe the streaks
   fill every frame (panel 4). Measured offline, the focus scores and the image shifts across the probe are
   random. So neither the focus series nor the aperture wobble carries any information.
3. Low vacuum does not clear them: 19 to 29 % of the rows (panel 5, problem 6).
4. The 500x survey finds the test structure 92 µm away: a square marker and a bevelled bar (panel 6). This
   is most likely the "test area beside the metalens" of the brief.
5. There, at 2000x, the first frames have few streaks (panel 7). Both focus scores peak at WD −90 µm:

   | Focus (from WD) | −1000 | −698 | −293 | **−90** | +113 | +518 | +1000 |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | Provider score (x 10⁴) | 2.3 | 2.9 | 3.2 | **4.1** | 3.6 | 3.3 | 3.8 |
   | `edge` score | 25.6 | 22.3 | 19.3 | **37.2** | 16.5 | 15.9 | 11.7 |
   | Streak rows | 14 % | 14 % | 8 % | 6 % | 11 % | 15 % | 15 % |

   The frames were taken in the order −90, −293, +113, −698, +518, −1000, +1000, so the streaks grow as
   the search goes out. The +1000 µm frame, full of streaks, scores 3.8 on the provider score, nearly
   the peak's 4.1. This fits the window-edge result of the second run: by the time the search reaches
   the window edges, the streaks have built up and inflate the score there.
6. At 10,000x on the same spot the lvd frames (256 x 192, 3 µs) are dominated by noise, and the field shows
   almost no edges (panel 8). The focus curve is flat, so v2.2 holds.

**What the re-test settles:**

- The streaks are dose-driven and follow each area, and low vacuum at 60 Pa does not stop them. This,
  rather than the focus score as such, is the main reason the earlier runs failed.
- The field shift with focus could not be measured on streak frames. The aperture question stays open.
- On the clean test structure at 2000x, the best focus agrees with the WD − 90 µm prior.
- At 10,000x in low vacuum, a 3 µs frame at 256 x 192 is too noisy, and the patch chosen at 500x has too
  few edges at 10,000x.

**Next steps for cone-angle:**

1. Align at the test structure, not at the start position: survey first at low magnification.
2. In low vacuum, use a longer dwell or average frames at 10,000x, and centre on an edge of the structure
   (the bar or the square), not on the flat area.
3. Try the BSE detector or a higher pressure against the streaks, and keep the dose per area low.
4. After a remedy, check that it worked (problem 10).

## Problem 10. "ready" on streak frames (new)

In the re-test v2.2 reported **"ready" at 2000x** although every frame was streaks. It ended exactly on
the WD − 90 µm prior. The pass with the `edge` score did the same. Two gaps let this through:

- The charging guard does not check that its remedy worked. After the switch to low vacuum, nothing looked
  at the streaks again.
- The verification ("the peak clearly beats another frame") can pass by chance when the score jumps
  randomly with the streaks.

**Proposed fix (not implemented):**

- After a remedy, measure the streaks again. If they persist, escalate: BSE detector, higher pressure, or a
  move to a fresh area.
- Never return "ready" while the streak fraction is above the limit; return a new hold status instead.

## Problem 9. The low-vacuum wait

The wait returned after 0.5 s because it checked only the `lowVac` flag, and the first frames were taken
before the pressure was up. It now waits until the pressure is at least 90 % of the target (6 s in the
re-test).

## Problem 7. Server, budget and session slots

- **Read timeout (fixed).** One `wait` got no reply within the client's 120 s timeout, and the 2000x
  stage of a track-short run was lost. `LiveAlignmentSession` now retries transport errors (2 / 4 / 6 s
  apart) as well as HTTP 429 / 503. All its requests are idempotent.
- **Budget clock.** `session.state()["run"]` reports `timing: "wall"`, 1200 s and 420 actions. Engine
  waits are not charged. Idle time between our requests **is** charged. track-short used 1083 s for
  310 actions while we worked, and it read 4838 s an hour later, while we analysed.
- **Over-budget runs end at the next write.** track-short, receiving only reads, was still `open` at
  4838 s of 1200 s. cone-angle ended at its first write after the budget was spent: `409: time budget
  spent: the run is over`, status `budget-time`, no attempt used. A pause to analyse inside a run can end
  it, so the re-test ran as one script.
- **Two session slots per operator,** shared with the sandbox. With two practice runs open, neither a
  third run nor the sandbox can start.
- **Server speed.** With sandbox validation running at the same time, requests took about 1.7 s each,
  against about 0.4 s on a quiet server.

Rules for scored runs:

- never pause inside a run;
- run no sandbox jobs during a run;
- check `state()["run"]` before long steps;
- keep a slot free.

## Survey magnification

At 500x the survey did not reach the textured area of track-short. At 200x it moved 278 µm to a patch with
8.8x the centre's texture (0.635 mm field width). On cone-angle 500x was enough: the test structure was
92 µm away. `PreparedCalibrator` still defaults to 500x, the value validated in the sandbox. The practice
scripts pass 200x where the start field is featureless.

## What is left

- **Problems 6, 8 and 10 (cone-angle):** a streak remedy, low-vacuum frame noise at 10,000x, and a guard
  that checks its own remedy.
- **Problem 5:** the focus carry-back on a tilted stage needs a sandbox calibration of the tilt geometry.
- **Problem 2:** the trigger is still unknown. The watchdog covers it.
- **Six finished practice problems (1–4, 6, 7):** not tested. Testing them needs a restart.

The live sandbox validation of v2.2 has finished: 19 of 21 clean trials ended within 20 µm and 0.05,
against 7 of 21 for the provider ([handover report](../handover/README.md), section 3.2).

## Files

- Scripts:
  - [practice_column_probe.py](../../scripts/practice_column_probe.py): restart (optional), gun, look,
    focus probe, v2.2 at 2000x and 10,000x, verification, `edge` pass;
  - [practice_align_trace.py](../../scripts/practice_align_trace.py): one alignment with every frame saved;
  - [practice_focus_probe.py](../../scripts/practice_focus_probe.py): focus series and aperture wobble;
  - [practice_gun_probe.py](../../scripts/practice_gun_probe.py): what rewrites the gun.
- Figures: [practice_figures.py](practice_figures.py) writes `figures/`.
- Data (git-ignored): `outputs/practice/<challenge>/` (`result.json`, `trace.json`, `gun_probe_*.json`,
  frames). The re-test is in `try-hunt-cone-angle/column_retest/`.
- Code changes:
  - [live_adapter.py](../../src/sem_defect_hunt/live_adapter.py): transport retry, stage settle;
  - [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py): gun step 0, watchdog, focus
    window, optional aperture step;
  - [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py): `align_gun`, rotation-aware
    `find_structure`, streak test in `charging_guard`, low-vacuum pressure wait, `align_aperture`;
  - [coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py): focus bounds as
    parameters (v2.1 defaults unchanged);
  - [practice.py](../../src/sem_defect_hunt/practice.py): explicit `give_up_practice` and
    `restart_practice`.
- Tests: 80 offline tests pass.
