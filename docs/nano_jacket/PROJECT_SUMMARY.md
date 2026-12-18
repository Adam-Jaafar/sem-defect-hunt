# Nano_jacket — Universal SEM Defect Hunt Agent (Microscopy Hackathon 3, challenge 3.2)

**Result:** 9 of 9 scored hunts correct; team score 8377.79 (official leaderboard, 17 December 2026).
**Team:** Jie Fan, Mengkun Tian, Olivia Zhang, Yichen Yang, Adam Jaafar, Yilong Dai (contributions below).

## Problem
The Virtual SEM is a digital twin of a scanning electron microscope. Each of nine hunts asks for one answer on an unknown
specimen: the position of a defect (patch, pad crack, particle, track crack, track short, gap particle) or a measured value
(patch width, particle size, cone sidewall angle). The score is 1000 · q · exp(−t/900) − 50 · alarms, where q is the answer
quality and t the server's working time; a wrong answer scores 0 and each operator has one scored attempt per hunt.

## Approach
One automatic agent for all nine hunts. It runs without human input: survey, align, detect, zoom, verify, answer.

1. **Gun guard.** Every scored start had the electron gun at 4–7 % transmission. A model of the gun tilt and shift
   aligns it in 5 writes before anything else.
2. **Charging control.** A 20 nm carbon coat (vent, coat, pump, beam on, 4 actions) removes charging on the hunts that
   need it.
3. **Column alignment.** On the track and gap hunts the start beam carries astigmatism. The alignment centres the
   aperture and the stigmator, runs a focus series and fits both stigmators from fine scans. Without it the target is
   never sharp enough (0 of 6 right in practice).
4. **Specimen-specific detection.** Reference-free detectors for the ASIC tracks; a lens-patch finder and a first-frame
   square width for the metalens films; candidate checks by size and roundness for particles; a grain solver on the comb
   gaps of the SOI MEMS; an angle network (C, ONNX) for the 30000x cone frames, with a sidewall formula as fallback.
5. **Verify before answering.** Zoom with re-centring, a short focus check and a final centring: on locate hunts these
   steps carry the answer quality.

## Engineering for the scored runs
- A **scored-run guard**: the key is typed at a hidden prompt and never stored; team, operator and type come from
  `/v1/me`; a hunt starts only if it is open with exactly one attempt left and no other session is open; a crashed run is
  resumed without measuring again when an answer was ready.
- **Practice first.** Every version was validated on the zero-point practice tasks (default settings: 98 of 102 right)
  and in an offline fake server before it was used for scoring.
- **Speed.** All answers were right, with an estimated answer quality q ≈ 0.95–1.0 (q is not reported by the server; it is
  estimated from the score and the bounds on t), so most of the remaining loss was time, and on the patch hunts also q. A narrowed focus series and
  fewer fine stigmator rounds cut track-short from 81 to 41 actions (873 → 936 points). Dropping the column alignment or
  the final stigmator scan was faster but lost accuracy, so those were not used.

## Results (team best per hunt)

| # | Hunt | Score | # | Hunt | Score |
|---|---|---|---|---|---|
| 1 | patch-etched | 934.62 | 6 | track-crack | 906.39 |
| 2 | patch-unetched | 957.82 | 7 | track-short | 936.39 |
| 3 | pad-crack | 948.08 | 8 | gap-particle | 862.51 |
| 4 | particle-find | 959.92 | 9 | cone-angle | 906.76 |
| 5 | particle-size | 965.30 | | **Total** | **8377.79** |

All 27 scored runs (three operators × nine hunts) were judged correct; 14 of them by the menu runner, 13 by the nj runner.

## Lessons
- Prune the search, not the final centring: answer quality is decided in the last few actions.
- The server's time is about 1 s per action; the number of actions matters more than the frame dwell.
- Instrument state (gun, astigmatism, charging) must be repaired before any detector can work.

## Where to find things
- `docs/nano_jacket/BEST_VERSIONS.md`: best result per hunt, version and how to rerun it.
- `docs/nano_jacket/SCORED_RUNS.md`: every scored run, with actions, time and lessons.
- `docs/nano_jacket/SOLUTIONS.md`: how each hunt is solved and who contributed what.
- Code: `lab/` (nj pipeline and runner) and `runners/` (menu runner builds
  e312037, 4016e56, ac89d8c).

## Team and contributions (short)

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
