# Scored runs — SEM Defect Hunt (challenge 3.2), 17 Dec 2026

Team Nano_jacket. The scored rounds of our runner (this branch), and what the later attempts can gain. Times are US Central (server clock). The solution methods are described in [SOLUTIONS.md](SOLUTIONS.md).

## How every run is made
- Each hunt was started only after a written approval for that hunt id. One hunt at a time, one attempt, never restarted, never given up.
- Command: `bash scored.sh .env.<operator> <hunt id>` ([scored.sh](scored.sh), run from the project folder on the team server, under nohup).
- Code: commit e6e42b8 (= GitHub nj/integration-v1 0323177), `lab/data/live_params.json` as committed, no overrides.
- Logs (server, not in git): `logs/scored_<hunt id>_<HHMM>.log`; traces and frames: `results/scored/<date>_<HHMM>_<hunt id>_<operator>/`.
- Score check: score = 1000 · q · exp(−t/900) − 50 · alarms. The server's t is wall time minus the time it waited for the engine. The verdict does not report t, so q is bounded from two estimates: the instrument clock (a lower bound on t) and the wall time (an upper bound).

## Operators
| Operator | Key file | Used by | Scored hunts done |
|---|---|---|---|
| Olivia_Zhang | operator key file | the menu runner (last section) | all 9 done: see the last section |
| Mengkun_Tian | operator key file | us | all 9 done, 8224.35 |
| Yichen | operator key file | free | none |
| SEM_JEPA_Yichen | operator key file | us (fast variant) | track-crack, track-short, pad-crack, gap-particle |

## Runs (Mengkun_Tian)
| # | Hunt | Start → end | Verdict | Score | Actions | Clock / wall | Top score then |
|---|---|---|---|---|---|---|---|
| 1 | patch-etched | 17:59:57 → 18:00:51 | correct | 934.34 | 15 | 10.8 s / 20.3 s | 996.5 |
| 2 | track-short | 18:02:20 → 18:05:17 | correct | 873.25 | 81 | 93.8 s / 143.6 s | 996.1 |
| 3 | track-crack | 18:07:07 → 18:10:26 | correct | 849.37 | 81 | 92.4 s / 165.3 s | 996.8 |
| 4 | cone-angle | 18:12:08 → 18:14:38 | correct | 906.76 | 66 | 69.4 s / 116.5 s | 996.2 |
| 5 | gap-particle | 18:16:58 → 18:20:06 | correct | 862.51 | 81 | 84.1 s / 155.2 s | 993.5 |
| 6 | pad-crack | 18:21:49 → 18:23:20 | correct | 947.11 | 36 | 47.5 s / 57.9 s | 995.6 |
| 7 | particle-find | 18:23:59 → 18:25:17 | correct | 956.99 | 23 | 31.2 s / 44.3 s | 996.8 |
| 8 | particle-size | 18:26:11 → 18:27:36 | correct | 965.30 | 31 | 33.8 s / 52.4 s | 997.8 |
| 9 | patch-unetched | 18:28:44 → 18:29:49 | correct | 928.72 | 19 | 23.1 s / 31.2 s | 998.8 |

**Mengkun_Tian total: 8224.35, 9/9 correct** (leaderboard 18:30). Team best per hunt: all Mengkun, except patch-etched where Olivia has 932.8 (ours 934.3). Yichen and SEM_JEPA_Yichen: nothing used yet.

## Per-hunt notes
### 1. patch-etched — 934.34
- The gun started at 4.7 % transmission. The gun guard brought it to 1.0 with 5 writes. The flow was otherwise identical to practice (practice: 14 actions, 18–28 s wall).
- q ≈ 0.95. With t between 10.8 and 20.3 s, the time factor is 0.978–0.988. The main loss is position quality: the answer was inside the 3 µm tolerance but not at the centre.
- For a later attempt: a finer centring before the submit could gain up to about 50 points. It is untested, so it should be tried on practice first.

### 2. track-short — 873.25
- The gun started at 4.5 %. Carbon coat ok (clock 13.7 s). Jie's column alignment: ok, sure, rms 0.09, **51 actions and 91 s wall**, the largest share of the run. 81 actions in total.
- 873.25 is above 1000·exp(−143.6/900) = 852.5, so the server's t is below the wall time: t ≤ 122 s. With t of 94–122 s, q is 0.97–1.0, so the position is good.
- For a later attempt: the time is the loss (about 100–125 points). The column alignment is the obvious place to save time. It is the same in practice, so any shortcut must be tested on practice first.

### 3. track-crack — 849.37
- The gun started at 6.1 %. Carbon coat ok. Jie's column alignment: ok, sure, rms 0.067, **55 actions and 117 s wall** (slower than on track-short, 91 s). 81 actions in total (practice: 73–83).
- The score bounds the server's t at 147 s or less. With t of 92–147 s, q is 0.94–1.0.
- For a later attempt: as on track-short, the time is the loss (about 150 points), and the column alignment takes most of it.

### 4. cone-angle — 906.76
- The gun started at 4.8 %; the guard fixed it with 5 writes. No coat (as configured).
- Answer 0.16129 rad = 9.24°, from the angle network (net_rule nj): 8 frames, mean log sigma −2.62 (accept limit −1.0), spread 0.0036 rad. The formula was not needed.
- The score bounds the server's t at 88 s or less. With t of 69–88 s, q is 0.98–1.0. 66 actions (practice: 79).
- For a later attempt: q is already near 1. Only time could gain (about 70–90 points). The survey at 150x and the 30000x frames are the cost.

### 5. gap-particle — 862.51
- The gun started at 4.4 %. Policy jie_gap (Jie's grain solver with our held-sighting fallback, which was not needed).
- One grain seen, at (−222.84, −143.85) µm, signal 36/75/63 (strong), focus −1.8 µm. Jie's grain solver answered (−222.85, −143.87) µm, sure.
- The score bounds the server's t at 133 s or less. With t of 84–133 s, q is 0.95–1.0. 81 actions (practice: 63–77).
- For a later attempt: the survey is the cost (about 140 points of time). The grain was found on the first sighting.

### 6. pad-crack — 947.11
- The gun started at 6.5 %; the guard fixed it with 5 writes at action 4 (after the coat). Carbon coat ok.
- 36 actions (practice: 31–34), 57.9 s wall.
- The score bounds the server's t at 49 s or less. With t of 47.5–49 s, q is about 1.0: the time is the whole loss (about 50 points).
- For a later attempt: only speed can gain here; Jie's runner did this hunt in 21–27 s server time on practice (vs our ~48 s).

### 7. particle-find — 956.99
- The gun started at 5.6 %; fixed at action 4 after the carbon coat. The specimen check said "unknown" (no mems mask applied), which is the expected path off mems.
- The first candidate (8.6 µm at 434.9, −368.4 µm) passed: zoom measure 8.54 µm, fill 0.79; final view at 1743x, d 8.08 µm (113 px), sharp 0.81, answered there. 23 actions.
- The score bounds the server's t at 40 s or less. With t of 31–40 s, q is 0.99–1.0. The time is the whole loss (about 40 points).
- For a later attempt: Jie's spot/nj chain took 29–34 s server time on practice, about the same as ours; little to gain.

### 8. particle-size — 965.30
- The gun started at 5.1 %; fixed with 5 writes. No coat (as configured). Specimen asic (sure).
- The first candidate (9.61 µm at 512.3, −292.0 µm) was the particle: zoom measure 9.79 µm, fill 0.79. The final view at 760x read 9.75 µm (53 px, sharp 0.70, its own check not ok), so the answer stayed the zoom value: 9.799 µm. The small-particle correction (above 1150x) did not apply.
- The score bounds the server's t at 32 s or less, so q is about 1.0 (the size was within a small fraction of the 4 % tolerance). The time is the whole loss (about 35 points).
- For a later attempt: a large particle is the easy case; little to gain. Jie's chain took 82 s on practice (slower).

### 9. patch-unetched — 928.72
- The gun started at 6.1 %; fixed at action 4 after the carbon coat. 19 actions (practice: 18–21).
- Answer 20.934 µm (square measure). With t of 23–31 s, q is 0.95–0.96: about 4 % lost to measurement quality (the value was off by a small part of the 3 % tolerance), about 3 % to time.
- For a later attempt: Jie's runner took 16 s server time on practice (vs our ~23–31 s), a gain of about 10 points from time; the measurement quality would need its own check.

## Where the later attempts can gain (from these nine runs)
- All nine answers were right; the loss is time on the long hunts and position or measurement quality on the patches.
- Track hunts (849, 873): the column alignment (91–117 s wall, 51–55 actions) is the largest single cost.
- gap-particle (863) and cone-angle (907): the survey and the 30000x frames.
- pad-crack (947): Jie's runner was about 22–26 s faster on practice (server time): about +25 points.
- patch-etched (934) and patch-unetched (929): q ≈ 0.95, centring and measurement quality, not time.
- Any change must be tried on practice first; the right answer is worth far more than the time.

## Speed tests after the scored round (18:40–18:55, practice, Mengkun_Tian operator)
New in practice only: practice_run records the server's own run clock (`server t`, the t of the score) before submitting; `NJ_FLAGS` overrides prelude flags; jie_gap has `skip_column` (default off, plus a gun-only fix when on). The scored path is unchanged.
| Variant | Result | Server t |
|---|---|---|
| track-short, no column alignment | wrong: target not sharp | 33.9 s (40 actions) |
| track-crack, no column alignment | wrong: target not sharp | 34.6 s |
| track-short, no column + finer focus and stigmator scans | wrong: target not sharp | 34.6 s |
| track-crack, same | wrong: not at the target | 32.3 s |
| gap-particle, skip column | no answer (dark gun: 0 combs) | — |
| gap-particle, skip column + gun fix | no answer (2 combs, no grain) | — |
| cone-angle, fewer focus and stigmator points | wrong: value out of tolerance; not faster (71 actions) | 89.5 s |
| pad-crack, as scored | correct | 31.6 s (34 actions) |
| patch-unetched, as scored | correct | 21.0 s (18 actions) |
| patch-etched, as scored | correct | 12.9 s (13 actions) |
- The server's t is close to 0.9–1.2 s per action; the frame dwell matters less than the number of actions.
- Without Jie's column alignment the final picture of the track and gap hunts is never sharp enough (focus not found, stigmators never set): the 51–55 alignment actions (about 50 points per hunt) cannot simply be dropped.
- Jie's runner on practice: pad-crack 21–27 s, patch-unetched 16 s, against ours 31.6 s and 21.0 s: about +5 to +10 points per hunt.

## Fast variant for the later attempts (`lab/data/live_params_fast.json`)
Selected with `NJ_LIVE_PARAMS=<path to live_params_fast.json>` (score_run, practice_run and scored.sh). The default `live_params.json` is unchanged. Only practice data were used to choose these settings; every step still measures and verifies.

| Hunt | Change | Practice | Server t (default) |
|---|---|---|---|
| track-short | Jie's column narrowed (focus 0, ±30, ±60 µm; fine scans of 4 pictures, 2 rounds); no pre-focus bracket after the column; verify focus 3 × 20 µm; survey from y = 233 µm downwards (all 23 right practice answers lay at y 226–243 µm) | 6/6 right (2/2 with the final order) | 42–45 s (scored default ≤ 122 s) |
| track-crack | the same, survey order unchanged | 4/4 right | 42–58 s (≤ 147 s) |
| pad-crack | no pre-focus bracket, verify focus 3 × 20 µm, no stigmator scan | 2/2 right | 15–16 s (31.6 s) |

Tried and not adopted: track and gap without the column (0/6: not sharp); gap with a narrowed column (1/4), with two fine rounds (1/2 and one no-answer); cone with fewer focus and stigmator points (no fewer actions); low voltage instead of the carbon coat (the coat costs 4 actions, about 4 s).

## Runs (SEM_JEPA_Yichen, fast variant; track and pad at commit 1da1da4, gap with the touch-up of this commit)
| # | Hunt | Start → end | Verdict | Score | Actions | Clock / wall | vs Mengkun |
|---|---|---|---|---|---|---|---|
| 1 | track-crack | 19:52:40 → 19:54:40 | correct | 906.39 | 50 | 52.6 s / 86.3 s | 849.37 → 906.39 (+57.0) |
| 2 | track-short | 19:55:19 → 19:57:04 | correct | 933.40 | 45 | 45.9 s / 72.5 s | 873.25 → 933.40 (+60.2) |
| 3 | pad-crack | 19:59:17 → 20:00:27 | correct | 894.56 | 22 | 29.9 s / 36.1 s | 947.11 stays the team best (−52.6) |
| 4 | gap-particle | 20:27:35 → 20:30:25 | correct | 852.67 | 81 | 82.8 s / 136.5 s | 862.51 stays the team best (−9.8) |

- pad-crack fast: faster (22 actions, 36 s wall) but the answer quality fell: q ≈ 0.91–0.93 (Mengkun's default run: q ≈ 1.0). Without the stigmator scan and with the short verify focus, the final centring was less exact. Lesson: on locate hunts the verify steps carry q; prune the search, not the final centring.
- gap-particle fast (column focus series over the full ±90 µm with 5 points, fine scans of 4 pictures, then a 3-point stigmator touch-up on the grain): correct, but no faster. The column needed 47 actions here (39–43 in practice: one more series was added), and with the 6 touch-up pictures the run took 81 actions, as many as the default. Practice for this variant: 3/5 right.

## Runs of the menu runner (Olivia_Zhang and SEM_JEPA_Yichen, folder `runners/` of this branch)
The menu runner (`run_scored.py`) reads team, operator and type from `/v1/me`, takes the key at a hidden prompt, and starts
a scored hunt only when exactly one attempt is left and no other session is open. Times are Central; t is the server's
`run.time_used` read just before the answer.

| Time | Hunt | Operator | Build | Verdict | Score | t [s] | Actions | Team best? |
|---|---|---|---|---|---|---|---|---|
| 17:17 | patch-etched | Olivia_Zhang | e312037 | correct | 932.81 | 13.1 | 15 | |
| 18:41 | pad-crack | Olivia_Zhang | e312037 | correct | 948.08 | 26.6 | 28 | **yes** |
| 18:46 | patch-unetched | Olivia_Zhang | e312037 | correct | 952.78 | 24.7 | 22 | (until 21:41) |
| 18:49 | gap-particle | Olivia_Zhang | e312037 | correct | 847.51 | 108.3 | 81 | |
| 20:40 | particle-find | Olivia_Zhang | 4016e56 | correct | 959.92 | 21.6 | 21 | **yes** |
| 21:16 | track-short | Olivia_Zhang | ac89d8c | correct | 936.39 | 45.7 | 41 | **yes** |
| 21:17 | track-crack | Olivia_Zhang | ac89d8c | correct | 902.68 | 51.7 | 46 | |
| 21:23 | cone-angle | Olivia_Zhang | 4016e56 | correct | 895.46 | 63.0 | 62 | |
| 21:35 | particle-find | SEM_JEPA_Yichen | ac89d8c | correct | 958.00 | 24.3 | 23 | |
| 21:36 | particle-size | SEM_JEPA_Yichen | ac89d8c | correct | 964.55 | 30.5 | 31 | |
| 21:40 | patch-etched | SEM_JEPA_Yichen | ac89d8c | correct | 934.62 | 11.6 | 15 | **yes** |
| 21:41 | patch-unetched | SEM_JEPA_Yichen | ac89d8c | correct | 957.82 | 20.0 | 22 | **yes** |
| ~21:50 | cone-angle | SEM_JEPA_Yichen | ac89d8c | correct | 900.68 | — | — | |
| ~21:50 | particle-size | Olivia_Zhang | ac89d8c | correct | 901.39 | — | — | |

Menu runner: 14 of 14 scored runs correct. Team: all 27 scored runs (three operators × nine hunts) correct.

The last two rows are from the leaderboard; their local logs were not kept, so t and actions are not given.

- **Builds.** e312037: the menu runner with Jie Fan's practice agent bb22c08 (rehearsal 9/9). 4016e56: e312037 with
  `nj` first and 20 candidates on particle-find, guarded stage moves. ac89d8c: e312037 with the lab of `nj/integration-v1` at 44eb2a2
  and `live_params_fast.json`, one fine stigmator round on the track hunts; particle, track and cone hunts run the nj
  policy with its preludes (solver `yj`).
- **Practice before scoring.** ac89d8c: track-short and track-crack right on practice at 40.5 s and 47.3 s instrument
  clock (fast version scored: 45.9 s and 52.6 s). 4016e56: particle-find right twice (t 19.8 s and 22.6 s).
- **Lesson.** All fourteen answers were right; the gains came from fewer actions. q is not reported by the server: the
  q values in this file are estimates from the score and the bounds on t. Practice t is a
  guide only: track-crack ran in 47.3 s clock on practice, but its scored run (902.68) did not beat 906.39.

## Credits
Contributions of all six members (integrated components and experimental research) are listed in [SOLUTIONS.md](SOLUTIONS.md), section 6.
