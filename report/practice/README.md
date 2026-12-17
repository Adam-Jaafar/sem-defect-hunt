# v2.2 and v2.2.1 on practice problems 1–9

**Owner:** Mengkun Tian (SEM image optimization). **Date:** 16 Dec 2026.
**Versions tested:** v2.2 `PreparedCalibrator` ([prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py),
[specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py)) on track-short, gap-particle and cone-angle; then
v2.2.1 (the same class with the streak gate and the remedy retry on) on all eight other problems, in one
batch ([v2.2 report](../../docs/alignment/v2_2_improvement_report.md),
[v2.2.1 report](../../docs/alignment/v2_2_1_improvement_report.md)).

**What was tested:** the column alignment only (gun, charging, focus, stigmators), not the hunt or the
answer. **Nothing was submitted.** Every run shows `attempts_used: 0`.

Every call went through the guarded client [practice.py](../../src/sem_defect_hunt/practice.py). It works
only on verified practice ids (`try-hunt-*`, title "Practice (0 points)") and refuses submit, feedback and
new sessions. Give-up and restart go only through the explicit methods `give_up_practice` and
`restart_practice`, which check the practice id and the open session first. They were used only with the
user's approval:

- give-up of track-short and gap-particle, to free their session slots;
- one restart of cone-angle, for the re-test;
- the batch: restart, test and give-up of each of the eight problems other than cone-angle, one at a time
  ([practice_batch.sh](../../scripts/practice_batch.sh)).

The cone-angle re-test run was left open, as asked. Idle time kept counting: 2.5 hours later it showed
8931 s used of its 1200 s, still `open` because nothing wrote to it. It was then given up (23:50, no
attempt used), so no session is open and all nine problems have 3 attempts left. After the batch every other problem is `abandoned` with no open session, and `best` is 0.0
everywhere. Note: pad-crack, patch-etched and patch-unetched showed "solved" before the batch (not by us:
we never submitted). After the restart they show "abandoned" with 3 attempts left.

## The nine practice problems

All nine briefs were readable, and all nine titles start with "Practice (0 points)". Every brief says the
same about the start: "The stage starts off centre, tilted and rotated. The column is misaligned and the
image is out of focus. … Automatic corrections are off." The budget per run is 1200 s of wall time,
420 actions and 3 answers.

| # | Challenge | Title | Specimen | Task (tolerance) | Tested here | Alignment result (v2.2.1 batch unless noted) |
|---|---|---|---|---|---|---|
| 1 | try-hunt-particle-find | Loose particle | varies | locate the particle centre (2 µm) | batch | **Fails:** too little signal (BSE, 4 kV). 2000x `hold_exposure`, 10,000x `hold_flat_curve` |
| 2 | try-hunt-particle-size | Particle diameter | varies | measure the diameter (4 %) | batch | 2000x **ready** (streak gate, then coat and retry); 10,000x unverified (featureless field) |
| 3 | try-hunt-pad-crack | Cracked pad | soimems | locate the crack middle (1.5 µm) | batch | 2000x **ready** (the gun watchdog fired and recovered); 10,000x unverified (noisy, BSE) |
| 4 | try-hunt-track-crack | Open track | asic | locate an M4 wire break (0.6 µm) | batch | 2000x **ready**; 10,000x `hold_flat_curve` (BSE 3.5 kV, streaks) |
| 5 | try-hunt-track-short | Short circuit | asic | locate an M3 short (0.6 µm) | 2 runs (v2.2) + batch | v2.2 runs invalid (gun rewritten). Batch: **ready at 2000x and 10,000x** |
| 6 | try-hunt-patch-etched | Missing pillars | metalens | locate the missing square (3 µm) | batch | 2000x **ready** (coat and retry); 10,000x unverified (featureless field) |
| 7 | try-hunt-patch-unetched | Unetched film | metalens | measure the square's side (3 %) | batch | **ready at 2000x and 10,000x** |
| 8 | try-hunt-gap-particle | Electrode gap | soimems | locate a sub-µm particle (0.45 µm) | 2 runs (v2.2) + batch | **ready at 10,000x** in the traced v2.2 run and in the batch (2000x too) |
| 9 | try-hunt-cone-angle | Pillar taper | metalens | measure the sidewall angle (10 %) | 3 runs (v2.2) | **Fails** (problems 6, 8 and 10). Not in the batch: its run was kept open, given up afterwards |

Before the batch, six of the nine problems (1–4, 6, 7) were already finished and could not be started
without a restart. The batch restarted, tested and gave up each of them (and track-short and gap-particle
again, with v2.2.1). Section "Batch" below has the details and the screenshots.

## Summary of problems found

| # | Problem | Effect | Status |
|---|---|---|---|
| 1 | The gun starts misaligned (T 0.036 to 0.057, 1.2 to 1.7 pA) | Every frame is noise. No alignment can work | **Fixed:** `align_gun`, 12 writes, T 1.000, 30 to 34 pA |
| 2 | The gun controls get rewritten during the run, without any write of ours | Frames turn to noise again, mid-alignment or mid-verification | **Mitigated, now verified live:** the watchdog caught a rewrite on pad-crack (T 0.135 → 1.000) and the alignment ended ready. Cause unknown |
| 3 | The survey move ignored the scan and stage rotation (306°) | The stage went about 250 µm away from the chosen patch | **Fixed:** rotation-aware move |
| 4 | Torn frame after a stage move | The first frame after the move back mixed rows from two fields | **Fixed:** one extra settle frame after stage moves |
| 5 | Focus does not carry back to the start field on a tilted stage (22° to 33°) | The patch's focus leaves the start field blurred | **Open**; seen again in the batch (track-short, gap-particle) |
| 6 | Charging streaks: the guard missed them, and low vacuum does not stop them | Streaks clip only 0 to 17 % of a frame, yet add false sharpness. At 60 Pa they persist | Detection **fixed** (two-frame streak test). Coating removes them (batch: 6 coats, metalens included). Coat-locked remedy **open**: low vacuum did not remove them on cone-angle |
| 8 | cone-angle: the focus search fails (coating locked; streaks; noisy low-vacuum frames at 10,000x) | First run: WD −7.7 mm. Second: the window edge. Re-test: hold at 10,000x | **Open** |
| 10 | v2.2 reports "ready" on streak frames | cone-angle re-test: "ready" at 2000x on frames of pure streaks | **Fixed in v2.2.1** (streak gate). It fired live on particle-size: the "ready" became a hold, then coat, retry, ready |
| 11 | Weak signal on BSE starts: BSE detector at 3.5 to 6 kV, 10 to 17 pA | Brightness at its limit (`hold_exposure`); noise flattens the focus curve | **Open** (new). All three BSE starts failed at 10,000x; all three runs with ≥ 32 pA (ETD, spot 7) were ready there. The sandbox did **not** reproduce it with BSE at 4 kV on a structured field, so the cause is not confirmed |
| 12 | Streaks build up after the guard's one-time check, sometimes with `charging: False` | The guard's first frame was clean (0 to 9 % line rows); later frames were full of streaks | **Open** (new). particle-find, track-crack |
| 13 | Exposure after a coat: the signal keeps rising for seconds, and the fine search reuses an old brightness | 6 and 7 saturated frames in a row (36 to 60 % white) during the 2000x search | **Open** (new, my part). gap-particle, patch-unetched |
| 14 | A busy server (503) during the coat looked like "coating refused" | Sandbox: low vacuum on a coated specimen, then a hold | **Fixed in v2.2.1** (retries; the read-outs decide) |
| 15 | 10,000x on a featureless field | `hold_focus_unverified` although the verification found the focus within 0 to 25 µm | **Field choice** (search / decisions): align at 10,000x on the target, which has edges |
| 16 | Our figures drew saturated (white) frames as black | Misread as "black frames" | **Fixed** (display only) |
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

## Batch: all eight problems with v2.2.1

**What ran.** Every practice problem except cone-angle (its run was kept open), one at a time, 22:21 to
22:50 on 16 Dec ([practice_batch.sh](../../scripts/practice_batch.sh)). Per problem:

1. restart (a new sample and new hidden misalignments);
2. `align_gun`;
3. reconnaissance: frames at 100x, 200x, 500x and 1000x at the start position and at the stage centre
   (no exposure correction, so some look frames are saturated);
4. v2.2.1 at 2000x, then at 10,000x (survey at 200x), with every frame saved;
5. a verification at 10,000x (focus ± 12 and ± 25 µm, stigmators ± 0.03);
6. give-up.

No search, detection or measurement code was used, and nothing was submitted. particle-find ran before
the 503 fix of v2.2.1 (it did not hit a 503); the other seven ran with it.

| # | Problem (specimen) | Start column | Current after the gun | 2000x | 10,000x | Verification at 10,000x | v2.2.1 events | Used |
|---|---|---|---|---|---|---|---|---|
| 1 | particle-find (varies) | BSE, 4 kV, spot 6 | 16.6 pA | `hold_exposure` | `hold_flat_curve` | (on noise: not meaningful) | remedy retry (coat) | 118 s, 108 actions |
| 2 | particle-size (varies) | ETD, 2.5 kV, spot 7 | 25.2 pA | **ready** | unverified | best +25 µm | **streak gate**, then remedy retry (coat) | 123 s, 169 |
| 3 | pad-crack (soimems) | BSE, 6 kV, spot 5 | 10.7 pA | **ready** | unverified | best 0 µm | **gun watchdog** (T 0.135 → 1.000) | 119 s, 151 |
| 4 | track-crack (asic) | BSE, 3.5 kV, spot 6 | 15.9 pA | **ready** | `hold_flat_curve` | best +12 µm | – | 91 s, 123 |
| 5 | track-short (asic) | ETD, 6 kV, spot 7 | 32.7 pA | **ready** | **ready**, stigmators checked | best 0 µm, gain 1.00 | remedy retry (coat) | 108 s, 163 |
| 6 | patch-etched (metalens) | ETD, 7.5 kV, spot 6 | 20.0 pA | **ready** | unverified | best +12 µm | remedy retry (coat) | 121 s, 166 |
| 7 | patch-unetched (metalens) | ETD, 6 kV, spot 7 | 32.7 pA | **ready** | **ready**, stigmators checked | best 0 µm, gain 1.00 | remedy retry (coat) | 118 s, 169 |
| 8 | gap-particle (soimems) | ETD, 7 kV, spot 7 | 34.3 pA | **ready** | **ready**, stigmators corrected | best −12 µm | remedy retry (coat) | 115 s, 161 |

"Unverified" is `hold_focus_unverified`. "Best" is the verification offset with the highest score (0 µm:
the alignment's own focus won). Every run started with the gun misaligned (T 0.036 to 0.058, 0.6 to
1.5 pA) and `align_gun` fixed it in 12 writes each time. Data: [batch_summary.csv](data/batch_summary.csv).

**What the batch shows.**

- **2000x is solved on 7 of 8** problems; the exception is the weakest signal (particle-find).
- **10,000x is ready on 3 of 8.** It was ready in all three runs with at least 32 pA (ETD, spot 7) and in
  none of the five runs with 25 pA or less. The three BSE starts all failed there (problem 11; the sandbox
  did not reproduce this with BSE alone, so the field and charging are likely part of it). The two
  other misses aligned on a featureless field (problem 15); their verification still put the focus within
  25 µm.
- **Both v2.2.1 steps fired live and worked.** The streak gate stopped a false "ready" on particle-size;
  the remedy retry coated and re-ran the pass in six problems, and four of those ended ready at 2000x.
- **The gun watchdog fired live and worked** (pad-crack, problem 2). In track-short and the others the gun
  stayed aligned.
- **Cost.** Gun, eight look frames, two alignments and the verification used 91 to 123 s of the 1200 s
  budget and 108 to 169 of the 420 actions. One alignment pass costs 60 to 78 s of wall time.
- **New problems:** weak signal (11), streaks that build up after the guard (12), exposure after a coat
  (13), featureless fields at 10,000x (15). The tilted-stage focus problem (5) showed again.

Each figure: row 1 is the start (gun misaligned), after `align_gun`, and the looks at 100x and 1000x at the
start position and the stage centre. Row 2 is the last alignment frame on the aligned field, and the
frame after the alignment returned to the start position.

![particle-find](figures/batch_particle-find.png)

*particle-find: BSE at 4 kV. 100x shows the die, but from 1000x up the frames are noise and streaks.
2000x ended `hold_exposure` (brightness +50, the limit). At 10,000x, after the coat, the square edge is
visible but the noise flattened the focus curve.*

![particle-size](figures/batch_particle-size.png)

*particle-size: ETD at 2.5 kV. At 2000x the first pass ended "ready" on a streaky frame (24 % bright-line
rows, 9.9 % changing); the streak gate turned it into a hold, the retry coated, and the pass on a patch
ended ready. At 10,000x the field is the particle's featureless interior.*

![pad-crack](figures/batch_pad-crack.png)

*pad-crack: the gun was rewritten at frame 24 of the 2000x pass (T 0.135). The watchdog re-aligned it to
the same optimum as before, and the pass ended ready on the pad corner. 10,000x: a noisy gradient (BSE,
10.7 pA).*

![track-crack](figures/batch_track-crack.png)

*track-crack: BSE at 3.5 kV. 2000x ready on a textured patch. At 10,000x the frames filled with streaks
although the guard's first frame was clean and the read-out said `charging: False`.*

![track-short](figures/batch_track-short.png)

*track-short: ready at 2000x and 10,000x on a patch 202 µm away; the verification found no better focus.
The frames back at the start position are blurred: the stage is tilted 22° (problem 5). The 1000x looks
are saturated white.*

![patch-etched](figures/batch_patch-etched.png)

*patch-etched: metalens with coating allowed. The coat removed the charging (on cone-angle, where
coating is locked, low vacuum did not). 10,000x aligned on a featureless field.*

![patch-unetched](figures/batch_patch-unetched.png)

*patch-unetched: ready at 2000x and 10,000x. During the 2000x search seven frames in a row were 50 to
60 % saturated: after the coat the signal kept rising (problem 13).*

![gap-particle](figures/batch_gap-particle.png)

*gap-particle: ready at 2000x and 10,000x; the finger edges on the patch are sharp. The start field is
blank at 1000x and 2000x.*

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
- Batch (v2.2.1): pad-crack, once, at frame 24 of the 2000x pass (the first frame of the 200x survey,
  T 0.135). **The watchdog re-aligned the gun (12 writes, T 1.000) and the pass ended ready.** It found
  exactly the same optimum as the first alignment, (0.333, −0.062, −0.292, 0.102), so the hidden optimum
  did not move; the controls were displaced. No rewrite in the other seven batch runs, track-short
  included.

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

The trigger is still unknown. The batch runs skipped the current-vs-spot read-out, and pad-crack was
still rewritten, so that read-out is not the trigger either. It may be a time or action-count event of the
challenge, or a combination we did not try. "misalign" appears in the challenge's list of locked actions, so the twin has such a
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

The batch showed it again: on track-short (tilt 22°, patch 202 µm away) and gap-particle (28°, 202 and
341 µm) the alignment ended ready on the patch, and the frames back at the start position are blurred (row 2
of their figures). The practice stages were tilted 22° to 33° in every batch run.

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

## Problem 10. "ready" on streak frames (fixed in v2.2.1)

In the re-test v2.2 reported **"ready" at 2000x** although every frame was streaks. It ended exactly on
the WD − 90 µm prior. The pass with the `edge` score did the same. Two gaps let this through:

- The charging guard does not check that its remedy worked. After the switch to low vacuum, nothing looked
  at the streaks again.
- The verification ("the peak clearly beats another frame") can pass by chance when the score jumps
  randomly with the streaks.

**Fix (v2.2.1):**

- The streak gate: before a pass returns "ready", if the final frame has more than 10 % bright-line rows,
  one more frame; more than 6 % changing rows makes it `hold_charging_streaks`.
- The remedy check: after a streak remedy, the streaks are measured again and logged.
- The remedy retry: a held first pass on a charging, uncoated specimen is coated and run again.

**Live result (batch):** on particle-size the first 2000x pass ended "ready" on a streaky frame (24 %
bright-line rows, 9.9 % changing). The gate turned it into a hold, the retry coated, and the pass on a
patch ended ready. Escalation beyond coat / low vacuum (BSE, higher pressure) is still not implemented.


## Problem 11. Weak signal on BSE starts (new; cause not confirmed)

Three problems start with the BSE detector at low kV: particle-find (4 kV, spot 6), track-crack (3.5 kV,
spot 6) and pad-crack (6 kV, spot 5). After the gun alignment the current was only 10.7 to 16.6 pA. The
other five start with the ETD (secondary electrons) at 2.5 to 7.5 kV and had 20 to 34 pA.

- particle-find: at 2000x the exposure loop raised the brightness to +50, its limit, and the frame was
  still too dark: `hold_exposure`. At 10,000x the target's edge was visible after the coat, but the noise
  dominated the sharpness score, and the curve was judged flat (both passes ended at the WD − 90 µm prior).
- All three BSE starts failed at 10,000x. All three runs with ≥ 32 pA (ETD, spot 7) were ready there.

Our policy never changes the detector, kV or spot, so the alignment stayed in the weak-signal state. The
sandbox signal probe agrees: BSE at 10 kV, spot 3 left 74 to 75 % of a frame black even at brightness 50
and contrast 100, against 28 % for the ETD; BSE needed ≥ 20 kV or a larger spot. Physically, at low kV
the backscatter yield and a solid-state BSE detector's efficiency are low, while the secondary-electron
yield is high. The in-lens detector was black (99 %) in every sandbox test, at the default WD (about
10 mm); a short WD was never tried.

**Sandbox check: not reproduced.** On coated cpu with BSE at 4 kV and spot 6 (about 14 to 20 pA in the
sandbox, close to the practice currents), v2.2.1 was ready at 10,000x in 9 of 9 trials, focus within 2 µm,
and a longer dwell (10 or 30 µs) changed almost nothing. The simulator's autoFocus moved by only 6 µm
between the ETD at the default kV and BSE at 4 kV. The same test with the ETD at 4 kV was also ready in 9 of
9 (focus within 0.6 µm), with an autoFocus identical to BSE's. So the detector and kV alone do not explain the practice
failures. More likely causes: the fields (little structure at 10,000x: a particle interior, a gradient),
uncoated charging (track-crack's streaks, problem 12), and specimen yield (particle-find's "varies"
specimen hit the brightness limit at 2000x). Details: [v2.2.1 report](../../docs/alignment/v2_2_1_improvement_report.md),
section 3.6.

**Proposal:** first the fixes for problems 12, 13 and 15; trying the ETD on a weak BSE start is cheap and
may help, but it is not proven.

## Problem 12. Streaks that build up after the guard's check (new)

![track-crack frames at 10,000x](figures/batch_track-crack_frames_10000x.png)

*track-crack, every frame of the 10,000x pass (contact sheet). The guard's frame (#1) was clean; from
about #6 the frames fill with streaks, and the 2000x coarse frames (#12 to #18) are covered.*

The guard checks once, on the first frame. On particle-find (9.4 % bright-line rows, under the 10 %
screen) and track-crack (0 %) that frame looked clean and the instrument said `charging: False`. The
streaks then built up with dose during the search. The streak gate (v2.2.1) only checks a pass that ends
"ready", so it does not help a pass that ends on hold because of the streaks.

**Proposal:** check the streaks again when a pass ends on a flat or unverified curve, and apply the remedy
then, as the remedy retry does when the instrument reports charging.

## Problem 13. Exposure after a coat (new, my part)

![Exposure after a coat](figures/fig10_exposure_after_coat.png)

Recorded per frame (`frames.json`) on the last four problems of the batch:

- The first frame after the coat is dark (gap-particle #10, patch-unetched #14). The exposure loop then
  oscillates on a signal that is still changing.
- The signal keeps rising for several seconds after the coat (gap-particle 0.64 → 0.84, patch-unetched
  0.72 → 1.00 in about 2 s of simulated time).
- The exposure is set once per stage. On gap-particle the coarse stage at 400x lowered the brightness to
  26, but the fine search at 2000x went back to +50. On patch-unetched it stayed at +50 throughout. In both
  cases 6 to 7 frames in a row were 36 to 60 % saturated, and the pass ended on hold. Only the pass on the
  survey patch, after a new exposure correction, converged.

**Proposal:** re-run the exposure correction whenever a search frame is more than about 20 % clipped,
carry the corrected brightness from the coarse to the fine stage, and wait for the signal to settle after
a coat (a few frames until the median stops changing).

## Problem 14. A busy server during the coat (fixed in v2.2.1)

Found in the sandbox (pic): the coat request got `503: server busy`, which `apply_remedy` took as
"coating refused"; it switched to low vacuum on a specimen that was in fact coated, and the pass held.
All chamber requests now go through the retrying client, and after an error the read-outs decide
(coated: finish the cycle; still uncoated: low vacuum). No practice run hit a 503.

## Problem 15. 10,000x on a featureless field

particle-size, pad-crack and patch-etched ended `hold_focus_unverified` at 10,000x, on fields without
edges (the inside of the particle, a gradient, a flat film). Their verification put the best focus within
0 to 25 µm, so the focus was probably close; the status says it could not be proven. This is a field
choice: at 10,000x the field is only about 12 µm wide, and the survey picks texture in a 200x frame. In the
full pipeline the search should bring the target (which has edges) into view and the alignment should run
there.

## Problem 16. Saturated frames drawn as black

Our image export scaled each frame between its 0.5 and 99.5 % levels. A uniform (saturated white) frame
then came out black, and some look frames were first read as "black frames". The export and the figures
now use the absolute scale for uniform frames. The raw `.npy` frames were always correct.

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

- **Problems 6 and 8 (cone-angle):** a streak remedy where coating is locked, and low-vacuum frame noise
  at 10,000x. (Problem 10 is fixed in v2.2.1.)
- **Problem 11:** weak signal on BSE starts; not reproduced in the sandbox, cause not confirmed.
- **Problem 12:** streaks that build up after the guard's one check.
- **Problem 13:** exposure during a search after a coat (my part; the fix is small).
- **Problem 5:** the focus carry-back on a tilted stage needs a sandbox calibration of the tilt geometry.
- **Problem 15:** 10,000x should run on the target, which needs the search.
- **Problem 2:** the trigger is still unknown. The watchdog covers it, verified live.

The live sandbox validation of v2.2 has finished: 19 of 21 clean trials ended within 20 µm and 0.05,
against 7 of 21 for the provider ([handover report](../handover/README.md), section 3.2).

## Files

- Scripts:
  - [practice_batch.sh](../../scripts/practice_batch.sh): the batch (restart, test, give up; never
    cone-angle, never submit);
  - [practice_batch_summary.py](../../scripts/practice_batch_summary.py): the batch table
    ([data/batch_summary.csv](data/batch_summary.csv));
  - [practice_column_probe.py](../../scripts/practice_column_probe.py): restart (optional), gun, look,
    focus probe, v2.2 at 2000x and 10,000x, verification, `edge` pass, give-up (optional), per-frame
    settings (`frames.json`);
  - [practice_align_trace.py](../../scripts/practice_align_trace.py): one alignment with every frame saved;
  - [practice_focus_probe.py](../../scripts/practice_focus_probe.py): focus series and aperture wobble;
  - [practice_gun_probe.py](../../scripts/practice_gun_probe.py): what rewrites the gun.
- Figures: [practice_figures.py](practice_figures.py) writes `figures/`.
- Data (git-ignored): `outputs/practice/<challenge>/` (`result.json`, `trace.json`, `gun_probe_*.json`,
  frames). The re-test is in `try-hunt-cone-angle/column_retest/`, the batch in `<challenge>/column_batch/`.
- Code changes:
  - [live_adapter.py](../../src/sem_defect_hunt/live_adapter.py): transport retry, stage settle;
  - [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py): gun step 0, watchdog, focus
    window, optional aperture step;
  - [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py): `align_gun`, rotation-aware
    `find_structure`, streak test in `charging_guard`, low-vacuum pressure wait, `align_aperture`;
  - [coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py): focus bounds as
    parameters (v2.1 defaults unchanged);
  - [practice.py](../../src/sem_defect_hunt/practice.py): explicit `give_up_practice` and
    `restart_practice`;
  - v2.2.1: streak gate, remedy retry and remedy check; retried chamber requests and `restore_column`.
- Tests: 87 offline tests pass.
