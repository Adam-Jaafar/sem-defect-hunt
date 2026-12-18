# Nano_jacket SEM Defect Hunt: solution for all nine hunts (17 December 2026)

Branch `nj/integration-v1`. This is the version used for the team's scored runs. The page explains how each hunt is
solved, which settings are used, and the evidence for each choice. It also names who contributed each part and the
risks we know of. No keys and no `.env` files are in this branch.

**Scored result (17 December, 18:00 to 18:30 Central, operator Mengkun_Tian, commit e6e42b8 = 0323177): 9 of 9 correct, 8224.35 points.** Every run, its score check and where later attempts can gain: [SCORED_RUNS.md](SCORED_RUNS.md).

**Best version per hunt** (final team result 8377.79, 9 of 9 correct; which version produced each best run, and why): [BEST_VERSIONS.md](BEST_VERSIONS.md).

**Terms used below.**
- **Live**: practice problems on the competition server; the verdicts come from the server. Practice problems come from
  a small pool and repeat. "Distinct" counts samples told apart by their first frame and answer.
- **ENGINE**: the public simulator, run offline with our own seeds. Variants are paired on the same seeds; differences
  are given as mean ± standard error per run.
- Score per run = 1000 · q · exp(−t/900), where q = 1 − 0.5·err/tol. A wrong answer scores 0.

## 1. Pipeline

`lab/` plays one hunt from start to answer. The steps are:

1. **Start.** `lab/live/score_run.py` (scored) or `lab/live/practice_run.py` (practice) calls the shared `play()`.
2. **Gun.** Every start has the gun controls at 0 (transmission 0.04-0.06, so the frames are noise). `lab/gun_guard.py`
   aligns the gun in 5 writes and then checks every frame.
3. **Preludes** (per hunt, from `flags` in `lab/data/live_params.json`):
   - `coat`: vent, a 20 nm carbon coat, pump, beam on (`lab/live/coat.py`). It removes the charging and the print the
     scan leaves on the bare chip.
   - `jie_column`: column alignment, covering the aperture, the stigmator centre, focus and both stigmators
     (`lab/jie/column.py`). The starts carry a hidden astigmatism that no focus setting can remove.
4. **Policy** (one per task type, chosen by `policy` in `live_params.json`):
   - `nj_fsm`: locate hunts. It surveys, picks candidates with reference-free detectors, then zooms, focuses, verifies
     and answers. The detectors are in `lab/recog/`.
   - `jie_gap`: gap-particle, using Jie Fan's grain chain.
   - `nj_particle`: particle-find and particle-size.
   - `nj_square`: patch-unetched.
   - `nj_cone_jie`: cone-angle, Jie Fan's cone v2 with our network rule first (`net_rule "nj"`).
5. **Answer.** A scored run never sends give-up. If the policy fails, gives up, or ends without an answer, `score_run`
   still answers:
   - a locate task gets the current stage position;
   - a measure task gets the task prior.

   An unanswered run would stay open until 600 s, score 0 and keep the operator busy.

## 2. Settings and evidence per hunt

The settings are in `lab/data/live_params.json`.

"Live, final settings" counts practice runs made with exactly these settings, on 17 December. The ENGINE column
compares them with the settings shipped the night before.

| Hunt | Policy + preludes | Live, final settings | ENGINE |
|---|---|---|---|
| track-crack | `nj_fsm`, coat + `jie_column` | 8/8 right, 7 distinct samples (old setting: 1 of 5) | 20/20, q 0.95, vs 18/20, q 0.70; +168 ± 56 |
| track-short | `nj_fsm`, coat + `jie_column`, `blob_k_sigma 25` | 9/9, 9 distinct | 20/20, q 0.89; +125 ± 53 (coat alone: no gain) |
| gap-particle | `jie_gap` (Jie Fan's grain chain) | 8/8, 7 distinct (old setting: never right) | 19/20, q 0.91, vs 7/20; +635 ± 64 |
| pad-crack | `nj_fsm`, coat only | 6/6, 5 distinct | +180 ± 22 per run, W/L 20/0 |
| particle-find | `nj_particle`, coat, `max_candidates 20` | 20 candidates at the emulated scored beam: 8/9; 4 candidates: 9/11 (both misses on asic, 4 pads checked) | coat 54/60 vs 35/60 |
| particle-size | `nj_particle`, BSE, `final_px 60`, `max_candidates 20`, `d_min_um 3.5`, `measure_frames 1`, size correction (section 3) | practice beam 14/15 (~14 distinct); emulated scored beam 15/17 | 5-10 µm: 58/60; 3.5-6.5 µm at the scored beam: 45/60 vs 26/60 uncorrected, +259 ± 55 |
| patch-etched | `nj_fsm`, defaults | 7/7 today; 10/11 with 16 December (11 distinct) | 19/20 (coat: no clear gain, +22 ± 45) |
| patch-unetched | `nj_square`, coat | 6/6, 5 distinct | 20/20; +30 ± 9 |
| cone-angle | `nj_cone_jie` with `net_rule "nj"`: our network first, Jie Fan's wide-angle estimate when it declines | 8/8 (6.35-12.37°, 6 of them above 10°); old `nj_cone`: 5/5, all 4.2-7.0°, and it clips at 10° | 4-10°: 40/40, q 0.97, +5.0 ± 1.3 vs `nj_cone` (network used on all 40); 10-16°: 11/20 vs 5/20, +209 ± 70 |

The final-config full round (each of 3 operators ran all 9 hunts) was 26/27 right. The one miss was particle-find: the
4 candidates it checked were all wrong. That is why particle-find now checks up to 20 candidates.

A last smoke round ran the committed config with no overrides, one run per hunt: 7/9. Both misses had found the target
but answered with a view that was too small:
- gap-particle saw a clear grain, held it back because it was below 15 px even at 8000x, and sent nothing;
- particle-find answered its last resort at 400x ("target too small in the image").

Both paths now answer magnified (section 3).

## 3. Notes per hunt

**track-crack, track-short.**
- On the bare chip, focus and stigmator scans follow the print the scan leaves, not the wire. The coat removes it.
- `jie_column` then removes the start astigmatism and the image shift with focus. Without that shift fixed, a centred,
  sharp break was judged "not at the target" (0.45-0.6 µm off).
- With both preludes: 17/17 right live. With the coat and our own stigmator alignment (`col_align` v3) instead,
  0/4 track-crack runs were at the target.

**gap-particle.**
- `lab/jie/grain.py` (Jie Fan) works in the gaps between comb fingers.
- If grain.py holds back a clear sighting and sends nothing, `jie_gap` answers that sighting at 16000x. grain.py itself
  is unchanged.
- Each row has its running median subtracted, so only short features remain. A grain is round, so the rows above and
  below are bright too; a detector dash is one row high. `lab/jie/streaks.py` removes those dashes first.

**pad-crack.** The coat alone is better than the coat with our own stigmator alignment: the same 3/3 live, faster (76-92 s
against 128-153 s wall), and +180 ± 22 per run in the ENGINE.

**particle-find, particle-size.**
- Survey with the backscattered-electron detector, then check candidates by size and roundness, zoom in with re-centring,
  focus, and measure the edge diameter (`lab/recog/particle.py`).
- Both hunts check up to 20 survey candidates. With only 4, the particle was often at survey rank 5-11, behind wire ends
  and pads (asic: the 4 first candidates were pads in both particle-find misses). With 20, no wrong particle passed the
  gates in 9 particle-find runs; the one miss found no candidate that passed.
- When nothing passes, particle-find answers its best candidate at the magnification where that candidate spans 60 px,
  not at 400x.
- **Size correction.** Small particles read low: about 0.25 µm low at 5.5 µm and 0.3-0.56 µm at 4.1-4.2 µm, nothing at
  7-10 µm. Above 1150x, which means particles below about 6.3 µm, the answer is d + 1.6/d µm.
  - Fitted on server brackets: practice answers that were tried again at ×0.96 and ×1.04 to bracket the truth.
  - In the first test lanes, all 6 corrected answers were right (5.04→5.36, 5.64→5.93, 4.90→5.23, 4.08→4.47,
    4.87→5.20 and 4.15→4.54 µm).
  - The scored start beam (5500 V, spot 5) is sharper than the practice start (2500 V, spot 7), so we checked the
    correction at the scored beam too. There, a 4.29 µm reading was corrected to 4.66 µm and judged right; the
    uncorrected reading would have been more than 4 % low.
  - At the emulated scored beam (17 runs, `hunt_hv 5500`, `hunt_spot 5`): 15/17 right. Both misses over-corrected by
    about 4 % (6.00 → 6.26 µm and 4.32 → 4.69 µm), while three other small particles needed the correction. Single
    readings scatter by about ±0.2 µm. Other rules (k 1.0-1.4, a constant 0.23 µm, a gate at 1300x or 1500x) score
    within noise of this one on the same runs. Without any correction it scores clearly worse.
  - ENGINE at the scored beam, 3.5-6.5 µm, 60 paired seeds (Study 9): this rule 45/60. The alternatives score lower:
    a gate at 1500x 39/60, a constant 0.23 µm at 1500x 41/60, and no correction 26/60. Between 1150x and 1500x
    (5.1-6.5 µm) it is 30/31 against 24/31 uncorrected.

**patch-etched.** `nj_fsm` finds the patch on the metalens with the lens patch finder (`lab/recog`), zooms onto it and
answers its centre. The coat brought no clear gain, so the hunt runs uncoated.

**patch-unetched.** `nj_square` measures the flat film square on its first frame, because every rescan adds charge. The
width is taken along the fast scan axis only, since charging shears the slow axis.

**cone-angle.**
- The policy brackets focus and stigmators on fresh fields of the pillar lattice beside the lens. It then measures the
  sidewall angle from the edge width at 30,000x (formula, `lab/recog/cone.py`) and with our angle network C
  (`angle_net`, ONNX file on the team server).
- The old policy clipped every answer to 4-10°. Practice shows cones above 10°: we saw 10.4-12.4°, and Jie saw 14.5°.
- The final policy is Jie Fan's cone v2 with our network rule placed first:
  1. If the network is confident (mean log σ ≤ −1.0) and inside 4-10°, its angle is the answer.
  2. Otherwise, a formula reading above 10° goes to Jie's wide-angle estimate.
  3. Otherwise, the formula is the answer.
- Why the network comes first: in the ENGINE, three cones of 8.7-9.7° had formula readings of 10.2-10.3°. Sent to the
  wide branch, they were missed; the network had all three right.
- Live, Jie's original gate is stricter (log σ ≤ −1.5). On one 6° cone it fell back to the formula and was wrong.
- Under `net_rule "nj"`, the network also uses frames that the readouts mark as charging, as `nj_cone` always did.
  ENGINE Study 9 ran this way. In live practice no frame was marked as charging.

## 4. Known risks for the scored runs

- **Start beam.** The scored starts differ from the practice starts:

  | Hunt | Practice start | Scored start |
  |---|---|---|
  | particle-size | 2500 V, spot 7 | 5500 V, spot 5 |
  | particle-find | 4000 V, spot 6 | 5500 V, spot 5 |
  | patch-etched | 7500 V, spot 6, ETD | 4000 V, spot 5, BSE |
  | patch-unetched | 6000 V, spot 7, ETD | 7000 V, spot 6, BSE |

  The ENGINE studies use the scored starts. The practice option `hunt_hv` / `hunt_spot` lets the particle hunts emulate
  the scored beam live (section 3).
- **Wall time.** Server latency has risen during the day: the same 79-action cone run took 150 s in the morning and
  about 280 s at 16:00. The worst final-config runs used 322 s against the 600 s limit (track-short).
- **Repeating pool.** Practice covers 4-14 distinct samples per hunt. The ENGINE fills in the generalisation where it
  models the effect. It does not model particles below 5 µm, or the server's sharpness at the practice beam.
- **Resume.** A lost connection is continued with `--resume` (start returns the open run, per the player guide). This
  has never been needed in a scored run, and the local action and time counters restart at 0.
- **Small particles not found.** In the ENGINE, particles of 4.7 µm and below were not found in 11 of 60 runs with any
  setting. The run then answers the 7.5 µm prior, which is wrong. Live, a 4.29 µm particle was found.
- **Measurement scatter.** A single particle reading scatters by about ±0.2 µm, close to the 4 % tolerance on small
  particles. Most of the remaining particle-size misses come from this scatter.

## 5. How to run

Practice (0 points). Use one operator key per sandbox and keep a quiet window before opening:

```bash
NJ_ENV_FILE=~/nano_jacket/.env.<operator> PYTHONPATH=. python -m lab.live.practice_run --challenge try-hunt-pad-crack --quiet-s 30
```

Scored hunt. Run it only with the team's agreement, one operator per hunt. The wrapper checks the env file, sets the
approval and logs the run:

```bash
bash gpu_test/scored.sh .env.<operator> hunt-pad-crack            # on the team server; or by hand:
NJ_ENV_FILE=... NJ_APPROVED=hunt-pad-crack python -m lab.live.score_run --challenge hunt-pad-crack --approved hunt-pad-crack --quiet-s 30
```

The cone network weights (`angle_net` in `live_params.json`) are a file on the team server, not in git. Without them,
the cone policy falls back to the formula.

Tests: `python -m pytest lab/tests` (197 passed).

## 6. Who contributed what

Integrated in the final scored pipeline:
- **Jie Fan** — the menu runner (`runners/`), used for 14 scored runs and producing 5 of the 9 team bests: adaptive
  per-hunt decision policy and multi-solver orchestration, answer-quality verification before submitting, the scored-run
  guard and crash recovery, integration of the nj lab and the final speed optimization (builds e312037, 4016e56,
  ac89d8c). Instrument and hunt components used by both runners: column alignment and gun watch (`lab/jie/column.py`,
  `beam.py`), the carbon-coat prelude, the gap-particle grain solver and streak removal (`grain.py`, `streaks.py`,
  policy `jie_gap`), cone-angle v2 with its wide-angle estimate (`nj_cone_jie`), and the patch and pad-crack solvers.
- **Yilong Dai** — the `lab/` pipeline and nj runner: the `nj_*` policies, reference-free detectors and recognisers, the
  angle network C, the particle size correction, the fast parameter set for the track hunts, and the practice and
  simulator (ENGINE) evaluation of every setting.
- **Mengkun Tian** — the gun-alignment model behind the gun guard, the charging and coating findings the coat builds on,
  the v2.2.1 prepared calibrator, and the ideas behind the fast version (adaptive alignment, fewer adjustments, faster
  search).
- **Olivia Zhang** — the metrology comparison behind the backscattered-electron particle measurement (outer-edge fit,
  per-case method evaluation) and the unetched-film procedure (first frame, fast scan axis).

Experimental research (evaluated, not in the final scored path):
- **Adam Jaafar** — the repository and the original four-stage prototype (`src/sem_defect_hunt`), including its search
  strategy: low-dwell outward-spiral and centre-out tiling of the stage with periodicity-based defect detection.
- **Yichen Yang** — learned representations for SEM frames (JEPA / U-Net, branch `yyang3025/jepa-unet`) with nine-task
  field acquisition and calibration tools, and a second-opinion detector for the track hunts (see `EVAL_TEAM_METHODS.md`).
- **Mengkun Tian** — sandbox validation of the v2.2 alignment and calibration (branch `mengkun/v2.2-sandbox-validation`).

All six members took part in testing, practice runs and the scored rounds. AI coding assistants were used during development.

Earlier notes: [HANDOVER.md](HANDOVER.md) has the night settings and the 10:00 acceptance. [EVAL_TEAM_METHODS.md](EVAL_TEAM_METHODS.md)
covers the offline evaluation of team methods that were not merged.
