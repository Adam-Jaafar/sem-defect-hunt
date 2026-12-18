# Offline localisation benchmark: the teammates' detectors against ours

Prepared 2026-12-17 on h200 (offline: no SEM server calls, no commits; all teammate code read only).
Folder: `~/nano_jacket/gpu_test/eval_team/`. Code compared:

| method | source (read only) | what was run |
|---|---|---|
| ours (shipped) | nj/integration-v1 9939998, exported to `code_ours/` | `nj_fsm._Run._detect_reffree` (lab.recog `find_target` plus the `blob_k_sigma` blobs, candidate-box scoring) with the final `lab/data/live_params.json`; accepted when the scored SNR ≥ `golden_min_snr`. particle-find: `nj_particle` (`find_particles`; survey: whole particles first, largest first; zoom: the particle nearest the centre, accepted when its shape score ≥ `find_min_score`) |
| Adam | feat/center-out-pipeline 31ab2d6 (`eval_branches/adam`) | `VoidAndDefectDetector().detect(frame, mag, srot_rad=0, brief)`; one candidate per frame. Accepted on a survey tile when `score ≥ min_coarse_score` (3.0); on a zoom/verify frame when `snr ≥ 2.2`, both from `center_out_agent`. "confident" = his early-stop rule (snr ≥ 6.2, score ≥ 15, span ≥ 5 px) |
| Yichen | yyang3025/jepa-unet dd6f694 (`eval_branches/yichen`, V8) | the per-task `detect(gray, pixel_um, task)` that V8's `Agent.modules` routes each task to (v7.particles, v7.soi, v8.track, v8.short_retry, v8.patches); found = `accepted` |
| Olivia | olivia/metrology a9cd44e (`eval_branches/olivia/metrology`) | `metrology.auto_measure(im, p)`: segments the object nearest the frame centre and returns its centre. A centring step, not a search detector: zoom/verify frames only |
| Jie | jie-hackathon3 8c0be51 (`eval_branches/jie`) | `DecisionAgent` is a controller, not a detector: run end to end in the engine (section "Jie") |

## How it was measured

- **LIVE data**: our live practice runs (`results/practice`) of the five locate hunts whose sample has at least one correct run.
  - 18 runs over 15 samples (sample = md5 of frame 001).
  - Reference = the mean answer of the correct runs of the sample.
  - Apparent position in a frame = reference + d0·n. d0 is the drift reading of the previous frame; n is the drift direction our policy logged in that run (none logged: no correction).
- **ENGINE data**: 50 hunts of our shipped policy in the offline public simulator (engine mode).
  - 10 own seeds per hunt.
  - Column ideal: hidden astigmatism, aperture and stigmator-centre errors set to 0 (`NJ_ZERO=A0,P0,SC0`); dust 1.
  - Every frame saved with the engine's exact target position (`eng_frames.py`).
- **Frames scored**:
  - target frames = zoom and verify frames with the target inside the field (stig_probe frames left out: they are shifted on purpose);
  - survey tiles with the target;
  - survey tiles without it.
  - Byte-identical frames from repeat runs of one sample count once.
- **Error**: distance from the method's first ACCEPTED detection, converted to stage coordinates, to the target position.
  - All four codes use the same pixel-to-stage sign: target = stage − (u − centre)·pixel.
  - On the frame our live answer came from, our detection lands within 0.1 µm of that answer, which checks the convention.
- **Column definitions**:
  - "found": the method accepted a detection on the frame.
  - "within tol": found and error ≤ the hunt's tolerance.
  - "false hits": survey tiles without the target on which the method accepted a detection.
  - "runs: best survey sighting = target": over all survey tiles of a run, the method's highest-scoring accepted detection is within tolerance of the target.

## Conclusions per method

**Ours (shipped).**
- Survey stage: the only method that finds the target on the survey tile in every hunt, and with almost no false hits.
  - Target tile hit: LIVE 17/17, ENGINE 63/63.
  - False hits on asic and soimems tiles: LIVE 0/45, ENGINE 1/161.
- End to end in the ENGINE (the runs that produced the frames): 46/50 correct.
  - track-short 9/10, track-crack 10/10, pad-crack 10/10, patch-etched 10/10, particle-find 7/10.
  - The three particle-find misses had the right particle, 2.4-3.0 µm off against 2 µm.
- Weak points on single frames:
  - pad-crack verify frames at 3283x are often not accepted (LIVE 9/13, ENGINE 20/30 frames found). The answer comes from the zoom frames, where the crack is always found.
  - patch-etched: no detection at zoom at all (explained below).
- LIVE errors of "ours" are measured against our own answers (caveat 1), so they show consistency, not accuracy.

**Yichen (V8): the strongest alternative, but at zoom scale only.**
- On zoom/verify frames it matches ours:
  - track-short: LIVE 6/6, ENGINE 20/20 within tolerance.
  - track-crack: LIVE 6/6, median 0.03 µm from our answers; ENGINE 20/20.
  - pad-crack: LIVE 9/13; ENGINE 26/30, better than our 20/30 on the 3283x verify frames.
  - patch-etched: LIVE 7/9; ENGINE 23/30.
- False hits are very low: LIVE 1/27, 0/10, 0/8, 0/22; ENGINE 1/90, 1/49, 0/22, 2/67.
- It fails at survey scale, which is where our hunts are won:
  - patch-etched at 150x: LIVE 0/3, ENGINE 0/10 target tiles.
  - particle-find at 150x: LIVE 1/5, ENGINE 1/23.
  - pad-crack at 1000x: LIVE 2/4, ENGINE 7/10.
- So it cannot replace our survey detector. On real frames, it is a possible independent second opinion at zoom for track-crack and pad-crack.

**Adam (VoidAndDefectDetector): not competitive for localisation without his candidate ranking and Gemini step.**
- It always returns a candidate. Its tile acceptance rule (score ≥ 3) passed on every survey tile without the target: LIVE 67/67, ENGINE 228/228. So it gives no "nothing here" signal.
- Its stricter early-stop rule never fires on asic or soimems, and on particle-find tiles it mostly fires on the wrong object (LIVE 19/22, ENGINE 58/67 tiles without the target).
- It never ranks the particle-find target first in a run (LIVE 0/3, ENGINE 0/10).
- track-crack: LIVE 2/6, ENGINE 0/20 target frames.
- pad-crack: within 0.1 µm at 1812x on 3 of 4 samples, but 4-18 µm off at 3283x, where the pad edges leave the field (median 8.55 µm LIVE, 10.3 µm ENGINE). Jie's decision_profiles makes the same remark.
- Good on track-short and on particle zoom frames, and on patch-etched zoom frames in the ENGINE (30/30; LIVE only 4/9).

**Olivia (auto_measure): a centring step, useful only after the target is already near the centre.**
- When the target is the object nearest the frame centre it is within tolerance:
  - patch-etched: LIVE 9/9, ENGINE 28/30.
  - pad-crack: LIVE 9/13, ENGINE 28/30.
- It fails when another object is nearer the centre:
  - particle-find first zoom at 400x: 37-41 µm off; ENGINE median 7.2 µm, 13/41 within.
  - one track-short run: 7.5-8.7 µm.
- It has no acceptance decision, so it cannot reject a frame and cannot search.

## What "ours 0/9 frames but 3/3 runs" on LIVE patch-etched means

- Our patch-etched hunt finds the missing-pillar square on the single 150x survey frame. In all three runs with a reference, that survey sighting was the target, and in the ENGINE 10/10.
- The answer is that sighting, corrected for drift with the drift direction our policy measured. The live drift reached several µm in these runs; the correction logged in the run checked was 3.7 µm.
- At the zoom magnifications (346x and 797x) the 55 µm square fills most of the field. `find_target` (lens_patch_candidates) then sees no square: our detector accepts nothing on all 9 zoom/verify frames, and the policy log of run 2026-12-16_2320 shows n = 0 on each of its zoom and verify frames.
- The zoom frames only bring the target into view, magnified and sharp, as the server requires. They do not refine the position.
- So 0/9 is expected, and it is not a failure of the shipped policy:
  - LIVE: all three patch-etched runs with a reference were correct.
  - ENGINE: 10/10 correct, median answer error 1.15 µm against 3 µm.
- The cost is that a wrong survey sighting would not be caught at zoom. Yichen V8 (ENGINE 23/30) and Olivia (28/30) do centre the square on zoom frames, so either could serve as a zoom-stage check for this hunt.

**Jie (DecisionAgent): runs end to end in our engine harness, but solved none of the 100 ENGINE hunts on its own terms.**
- It is a controller: it takes someone's calibrator, tile order and detector and decides when to look, zoom, realign, and whether a proposal is "verified". It never submits.
- `jie_hunt.py` runs it unchanged inside `engine_hunt.py`. Our session object already offers the set/acquire/get/readouts/act calls it uses, so no adapter was needed; the setup took about 30 minutes.
- Its proposal is then submitted so that the engine can judge it; the agent's own status is recorded beside the verdict.
- Four configurations, 5 seeds × 5 hunts each, same engine conditions as our runs:
  - A: his `plan_for` with the only detector in his branch, `DefectDetector`, at his plan's search magnification. The tiles are a grid over our search area at that magnification.
  - B: as A, at our survey magnification and with our tiles.
  - C and D: as A and B, with `plan_for(brief, [DefectDetector(), VoidAndDefectDetector()])`, the pairing his docstring and table name. Adam's detector is loaded read only from his branch, so plan_for chose VoidAndDefectDetector for every hunt.
- Result over 100 runs: 0 verified, so 0 answers it would have released.
  - 3 unverified proposals happened to be within tolerance (particle-find twice, patch-etched once).
  - Positive side: not one wrong proposal was ever marked verified.
- Why it fails:
  - With `DefectDetector`, his own table has no confirm score for track-short or pad-crack, so these can never be verified by design.
  - With both detectors, the proposals sit on layout features, not on the defect: the corner of the asic window at about (−441, −137) µm for track-crack, and points 190-570 µm from the target for patch-etched and particle-find in most runs.
  - Adam's pad detector came closest: pad-crack proposals with a median error of 2.6-2.9 µm against 1.5 µm.
  - At his plan's 8000x the track-short search took 102 tiles. It used 107-116 of the 150 actions without seeing the target (configs A and C).
  - It often ended early as "unresolved" after visiting all tiles (8-24 actions in configs B and D).
- Conclusion: the controller works mechanically, and its caution held (no false verifications). With the detectors available to it, it does not localise the targets. Its intended best detector is our RefFreeDetector (nj/integration-v1), which it would wrap around our own detection, so it was not run that way.

# Tables

## LIVE

### LIVE hunt-track-short (tolerance 0.6 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 6 | 6/6 | 0.04 | 0.07 | 6/6 | 3/3 | 0/27 | 3/3 |
| Adam VoidAndDefectDetector | 6 | 6/6 | 0.08 | 0.13 | 6/6 | 3/3 | 27/27 (0 confident) | 3/3 |
| Yichen V8 | 6 | 6/6 | 0.10 | 0.17 | 6/6 | 3/3 | 1/27 | 3/3 |
| Olivia auto_measure | 6 | 6/6 | 0.09 | 0.15 | 4/6 | n/a | n/a (centring only) | n/a |

### LIVE hunt-track-crack (tolerance 0.6 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 6 | 6/6 | 0.05 | 0.09 | 6/6 | 2/2 | 0/10 | 2/2 |
| Adam VoidAndDefectDetector | 6 | 2/6 | 0.30 | 0.50 | 2/6 | 0/2 | 10/10 (0 confident) | 0/2 |
| Yichen V8 | 6 | 6/6 | 0.03 | 0.04 | 6/6 | 2/2 | 0/10 | 2/2 |
| Olivia auto_measure | 6 | 6/6 | 0.17 | 0.28 | 5/6 | n/a | n/a (centring only) | n/a |

### LIVE hunt-pad-crack (tolerance 1.5 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 13 | 9/13 | 0.03 | 0.02 | 9/13 | 4/4 | 0/8 | 4/4 |
| Adam VoidAndDefectDetector | 13 | 13/13 | 8.55 | 5.70 | 3/13 | 4/4 | 8/8 (0 confident) | 4/4 |
| Yichen V8 | 13 | 9/13 | 0.10 | 0.07 | 9/13 | 2/4 | 0/8 | 2/4 |
| Olivia auto_measure | 13 | 13/13 | 0.24 | 0.16 | 9/13 | n/a | n/a (centring only) | n/a |

### LIVE hunt-patch-etched (tolerance 3.0 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 9 | 0/9 | – | – | 0/9 | 3/3 | – | 3/3 |
| Adam VoidAndDefectDetector | 9 | 9/9 | 6.77 | 2.26 | 4/9 | 0/3 | – | 0/3 |
| Yichen V8 | 9 | 8/9 | 1.37 | 0.46 | 7/9 | 0/3 | – | 0/3 |
| Olivia auto_measure | 9 | 9/9 | 1.55 | 0.52 | 9/9 | n/a | n/a (centring only) | n/a |

### LIVE hunt-particle-find (tolerance 2.0 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 12 | 12/12 | 0.04 | 0.02 | 12/12 | 5/5 | 4/22 | 3/3 |
| Adam VoidAndDefectDetector | 12 | 12/12 | 0.07 | 0.03 | 12/12 | 0/5 | 22/22 (19 confident) | 0/3 |
| Yichen V8 | 12 | 12/12 | 0.08 | 0.04 | 12/12 | 1/5 | 0/22 | 1/3 |
| Olivia auto_measure | 12 | 12/12 | 0.15 | 0.08 | 7/12 | n/a | n/a (centring only) | n/a |

## ENGINE

### ENGINE hunt-track-short (tolerance 0.6 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 20 | 20/20 | 0.47 | 0.78 | 18/20 | 10/10 | 0/90 | 8/10 |
| Adam VoidAndDefectDetector | 20 | 20/20 | 0.42 | 0.71 | 20/20 | 10/10 | 90/90 (0 confident) | 10/10 |
| Yichen V8 | 20 | 20/20 | 0.42 | 0.70 | 20/20 | 10/10 | 1/90 | 10/10 |
| Olivia auto_measure | 20 | 20/20 | 0.44 | 0.73 | 16/20 | n/a | n/a (centring only) | n/a |

### ENGINE hunt-track-crack (tolerance 0.6 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 20 | 20/20 | 0.40 | 0.66 | 20/20 | 10/10 | 1/49 | 10/10 |
| Adam VoidAndDefectDetector | 20 | 0/20 | – | – | 0/20 | 0/10 | 49/49 (0 confident) | 0/10 |
| Yichen V8 | 20 | 20/20 | 0.38 | 0.64 | 20/20 | 9/10 | 1/49 | 9/10 |
| Olivia auto_measure | 20 | 20/20 | 0.43 | 0.72 | 14/20 | n/a | n/a (centring only) | n/a |

### ENGINE hunt-pad-crack (tolerance 1.5 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 30 | 20/30 | 0.20 | 0.13 | 20/30 | 10/10 | 0/22 | 10/10 |
| Adam VoidAndDefectDetector | 30 | 30/30 | 10.30 | 6.87 | 10/30 | 10/10 | 22/22 (0 confident) | 10/10 |
| Yichen V8 | 30 | 26/30 | 0.22 | 0.15 | 26/30 | 7/10 | 0/22 | 7/10 |
| Olivia auto_measure | 30 | 30/30 | 0.31 | 0.20 | 28/30 | n/a | n/a (centring only) | n/a |

### ENGINE hunt-patch-etched (tolerance 3.0 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 30 | 0/30 | – | – | 0/30 | 10/10 | – | 10/10 |
| Adam VoidAndDefectDetector | 30 | 30/30 | 1.23 | 0.41 | 30/30 | 0/10 | – | 0/10 |
| Yichen V8 | 30 | 23/30 | 1.24 | 0.41 | 23/30 | 0/10 | – | 0/10 |
| Olivia auto_measure | 30 | 30/30 | 1.39 | 0.46 | 28/30 | n/a | n/a (centring only) | n/a |

### ENGINE hunt-particle-find (tolerance 2.0 µm)

| method | n frames | found | median err µm | median err/tol | within tol | survey tiles with target: hit at target | false hits (tiles without target) | runs: best survey sighting = target |
|---|---|---|---|---|---|---|---|---|
| ours (shipped) | 41 | 41/41 | 0.25 | 0.13 | 34/41 | 23/23 | 25/67 | 5/10 |
| Adam VoidAndDefectDetector | 41 | 41/41 | 0.26 | 0.13 | 32/41 | 1/23 | 67/67 (58 confident) | 0/10 |
| Yichen V8 | 41 | 41/41 | 0.26 | 0.13 | 34/41 | 1/23 | 2/67 | 1/10 |
| Olivia auto_measure | 41 | 41/41 | 7.18 | 3.59 | 13/41 | n/a | n/a (centring only) | n/a |

## ENGINE: Jie's DecisionAgent end to end

| config | detector chosen by his plan | hunt | runs | proposal made | verified by the agent | engine: correct | verified and correct | median err µm (proposals) | median actions |
|---|---|---|---|---|---|---|---|---|---|
| A | DefectDetector | hunt-track-short | 5 | 4 | 0 | 0 | 0 | 374.56 | 116 |
| A | DefectDetector | hunt-track-crack | 5 | 5 | 0 | 0 | 0 | 240.19 | 53 |
| A | DefectDetector | hunt-pad-crack | 5 | 5 | 0 | 0 | 0 | 1054.44 | 21 |
| A | DefectDetector | hunt-patch-etched | 5 | 5 | 0 | 0 | 0 | 287.50 | 30 |
| A | DefectDetector | hunt-particle-find | 5 | 5 | 0 | 1 | 0 | 389.93 | 30 |
| B | DefectDetector | hunt-track-short | 5 | 2 | 0 | 0 | 0 | 10.88 | 19 |
| B | DefectDetector | hunt-track-crack | 5 | 1 | 0 | 0 | 0 | 237.05 | 19 |
| B | DefectDetector | hunt-pad-crack | 5 | 5 | 0 | 0 | 0 | 201.16 | 24 |
| B | DefectDetector | hunt-patch-etched | 5 | 0 | 0 | 0 | 0 | – | 13 |
| B | DefectDetector | hunt-particle-find | 5 | 5 | 0 | 0 | 0 | 566.74 | 47 |
| C | VoidAndDefectDetector | hunt-track-short | 5 | 0 | 0 | 0 | 0 | – | 112 |
| C | VoidAndDefectDetector | hunt-track-crack | 5 | 5 | 0 | 0 | 0 | 248.39 | 55 |
| C | VoidAndDefectDetector | hunt-pad-crack | 5 | 5 | 0 | 0 | 0 | 2.57 | 23 |
| C | VoidAndDefectDetector | hunt-patch-etched | 5 | 5 | 0 | 1 | 0 | 248.97 | 44 |
| C | VoidAndDefectDetector | hunt-particle-find | 5 | 5 | 0 | 1 | 0 | 195.38 | 23 |
| D | VoidAndDefectDetector | hunt-track-short | 5 | 5 | 0 | 0 | 0 | 361.84 | 28 |
| D | VoidAndDefectDetector | hunt-track-crack | 5 | 5 | 0 | 0 | 0 | 251.34 | 36 |
| D | VoidAndDefectDetector | hunt-pad-crack | 5 | 5 | 0 | 0 | 0 | 2.93 | 23 |
| D | VoidAndDefectDetector | hunt-patch-etched | 5 | 2 | 0 | 0 | 0 | 351.01 | 13 |
| D | VoidAndDefectDetector | hunt-particle-find | 5 | 5 | 0 | 0 | 0 | 493.96 | 45 |

Agent status counts: A uncertain: 21, A unresolved: 4, B uncertain: 13, B unresolved: 12, C uncertain: 19, C unresolved: 6, D uncertain: 22, D unresolved: 3

## ENGINE: our shipped policy end to end on the same seeds (the runs that produced the ENGINE frames)

| hunt | runs | correct | median err µm |
|---|---|---|---|
| hunt-track-short | 10 | 9 | 0.06 |
| hunt-track-crack | 10 | 10 | 0.04 |
| hunt-pad-crack | 10 | 10 | 0.05 |
| hunt-patch-etched | 10 | 10 | 1.15 |
| hunt-particle-find | 10 | 7 | 0.47 |

## Caveats

1. **The LIVE reference is our own answer.**
   - The truth is unknown. A correct verdict only says that our answer was within tolerance of it.
   - So "ours" is scored against itself: its sub-0.1 µm LIVE errors show consistency, not accuracy.
   - Differences between methods well below the tolerance are not meaningful on LIVE.
   - What is robust on LIVE: found or not found, errors far above the tolerance, false hits, and the run-level ranking. The ENGINE tables use the exact truth.
2. **The LIVE sample is small.**
   - 15 samples: track-short 3, track-crack 2, pad-crack 4, patch-etched 3, particle-find 3. gap-particle has none.
   - 46 distinct target frames, 17 survey tiles with the target, 67 without.
   - patch-etched has no survey tiles without the target (one 150x survey frame per run).
3. **Drift.**
   - LIVE: the drift direction is our policy's own estimate, and runs without one are not corrected. That applies to pad-crack and particle-find, whose tolerances are 1.5 and 2 µm.
   - The engine reports no drift. ENGINE errors therefore include a shift that is common to all methods in a frame: about 0.4 µm on asic by our policy's estimate. That is why all four methods show medians near 0.4 µm on the ENGINE track hunts, and why some within-tolerance counts there are lower than on LIVE.
   - Our policy removes this shift from its answer: its ENGINE answer errors are 0.04-0.06 µm on the track and pad hunts.
4. **ENGINE conditions are kinder than LIVE.** The column is ideal (no hidden astigmatism, aperture or stigmator-centre errors), the seeds are ours, and there is one specimen per hunt (particle-find: asic, soimems and metalens).
5. **The frames are the ones our policy chose.** Magnifications, sites and dwell were picked for our detectors. Adam's and Jie's plans would image some hunts at other magnifications (for example Jie's 8000x search for track-short).
6. **Every detector runs on single frames, outside its own pipeline.** Not reproduced:
   - Adam: multi-tile ranking followed by Gemini `choose_best_candidate` (no external calls here).
   - Yichen: the focus-offset pixel calibration and the repeated-exposure confirmation.
   - Ours: the specimen mask atlas of the particle survey. The particle survey ranking here is simplified to the largest whole particle; the real policy also filters by brightness and zooms on up to `max_candidates` candidates. That is why "ours" shows ENGINE particle-find 5/10 at run level while the policy itself solved 7/10.
7. **Inputs.**
   - Adam's detector got 8-bit frames: positions and SNR are the same as with 16-bit, and his score thresholds are on the 8-bit scale.
   - Yichen's got the 8-bit frame that his own reader makes (`cv2.imread(..., 0)`).
   - Olivia's and ours got the 16-bit frame scaled to [0, 1] (ours as our policy converts it).
8. **Survey tiles without the target come from our survey plans.** The false-hit rates describe the scene types our surveys visit.

## Files (all in `~/nano_jacket/gpu_test/eval_team/`)

- `manifest.py`, `manifest_engine.py`: the frame lists → `manifest.json`, `manifest_engine.json` (per frame: stage, magnification, drift, reference, category).
- `det_common.py`, `det_ours.py`, `det_adam.py`, `det_yichen.py`, `det_olivia.py`: one wrapper per method, each run in its own process (Adam's and Yichen's packages share the name `sem_defect_hunt`) → `dets_<method>.json`, `dets_<method>_engine.json`. Set `NJ_SET=engine` for the ENGINE set.
- `score.py` → `scores.json`, `scores_engine.json` (tables), `rows.json`, `rows_engine.json` (one row per frame and method); `make_tables.py` → `tables.md`.
- `eng_frames.py`: ENGINE capture, our policy through `gpu_test/locate/engine_hunt.py` → `engine/frames/<run>/NNN.png` plus `frames.jsonl`, `engine/runs.jsonl`.
- `jie_hunt.py`: Jie's DecisionAgent end to end in the engine → `engine/jie/runs.jsonl` (engine verdicts) and `engine/jie/jie_info.jsonl` (his plan, status, proposal, trace).
- `code_ours/`: read-only export of nj/integration-v1 9939998, plus `lab/data/challenges.json`, which is not tracked in git.

Rerun:

```
cd ~/nano_jacket/gpu_test/eval_team
PY=~/nano_jacket/.venv/bin/python
$PY -I manifest.py
for m in ours adam yichen olivia; do $PY det_$m.py 16; done
$PY -I score.py
$PY -I manifest_engine.py
for m in ours adam yichen olivia; do NJ_SET=engine $PY det_$m.py 16; done
NJ_SET=engine $PY -I score.py
$PY -I make_tables.py
```
