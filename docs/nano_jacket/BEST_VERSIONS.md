# Best version per hunt — SEM Defect Hunt (challenge 3.2), 17 December 2026

Team Nano_jacket. This page lists, for each of the nine scored hunts:
- the team's best scored result;
- the version of this runner that produced our best result, and how to run it again;
- why that version is the best one we have for the hunt.

All scores are from the competition leaderboard (`GET /v1/leaderboard`), read at 21:58 Central (22:58 EST), after the
last scored run. The team score counts the best operator per hunt. The runs of the nj runner are listed in
[SCORED_RUNS.md](SCORED_RUNS.md); the runs of the menu runner (`run_scored.py`, folder `runners/` of this branch) are
listed there too, in the last section. The methods are described in [SOLUTIONS.md](SOLUTIONS.md).

## Summary — final team result: 8377.79, 9 of 9 correct

| # | Hunt | Team best | Operator | Runner and version | Settings |
|---|---|---|---|---|---|
| 1 | patch-etched | **934.62** | SEM_JEPA_Yichen | menu runner ac89d8c, solver `nj` | default nj settings |
| 2 | patch-unetched | **957.82** | SEM_JEPA_Yichen | menu runner ac89d8c, solver `jie` | Jie's square width on the first frame, carbon coat |
| 3 | pad-crack | **948.08** | Olivia_Zhang | menu runner e312037, solver `jie` | Jie's pad-crack chain, carbon coat |
| 4 | particle-find | **959.92** | Olivia_Zhang | menu runner 4016e56, solver `nj` | `nj_particle`, 20 candidates, carbon coat |
| 5 | particle-size | **965.30** | Mengkun_Tian | nj runner, default, 0323177 | `live_params.json` |
| 6 | track-crack | **906.39** | SEM_JEPA_Yichen | nj runner, fast, df83d76 | `live_params_fast.json` |
| 7 | track-short | **936.39** | Olivia_Zhang | menu runner ac89d8c, solver `yj` (nj policy) | `live_params_fast.json`, 1 fine stigmator round |
| 8 | gap-particle | **862.51** | Mengkun_Tian | nj runner, default, 0323177 | `live_params.json` |
| 9 | cone-angle | **906.76** | Mengkun_Tian | nj runner, default, 0323177 | `live_params.json` |
| | **Total** | **8377.79** | | | |

- **Two runners, one pipeline.** The nj runner (`lab/live/score_run.py`) and the menu runner
  (`run_scored.py`, folder `runners/` of this branch) both run the same `lab/` policies. The menu runner adds a key
  prompt, a guard that refuses a hunt unless exactly one attempt is left, resume after a crash, and Jie Fan's own
  solvers for the patch and pad hunts. Its build ac89d8c carries the lab of `nj/integration-v1` at 44eb2a2.
- **What changed after 20:40 Central (+11.24).** Four new team bests in the last round:
  - particle-find 956.99 → 959.92 (4016e56: `nj` first with 20 candidates; t 21.6 s, 21 actions);
  - track-short 933.40 → 936.39 (fast settings with one fine stigmator round instead of two; t 45.7 s, 41 actions);
  - patch-unetched 952.78 → 957.82 and patch-etched 934.34 → 934.62 (same methods, faster runs: t 20.0 s and 11.6 s).
- **Versions of the nj runner.** The default version is commit 0323177; the Mengkun_Tian round ran it (17:59–18:30).
  The fast version is commit df83d76 with `NJ_LIVE_PARAMS` set to `lab/data/live_params_fast.json`; the SEM_JEPA_Yichen
  round ran it on the track, pad and gap hunts (19:52–20:31). `live_params.json` is unchanged since 0323177, and the
  head of `nj/integration-v1` runs the same settings for every hunt.

## Validation of each best version

Every version was validated on practice problems before it was run scored. Practice runs go through the same flow as
scored runs: the competition server judges each answer as right or wrong and awards 0 points. Practice uses no scored
answers. The ENGINE column gives results from the public simulator, run offline on our own seeds.

| Version | Practice result |
|---|---|
| Default, final settings | 98 of 102 right (96 %) |
| Fast version | the two track hunts 11/11, pad-crack 2/2 |
| Scored runs of this runner | all 13 judged correct |

Per hunt:

| # | Hunt | Version | Practice, these settings (distinct samples) | Final rehearsal, 17:44 | ENGINE | Scored |
|---|---|---|---|---|---|---|
| 1 | patch-etched | default | 7/7 on 17 Dec; 10/11 including 16 Dec (11) | 1/1 | 19/20 | 1/1 |
| 2 | patch-unetched | default | 6/6 (5) | 1/1 | 20/20 | 1/1 |
| 3 | pad-crack | default | 6/6 (5) | 1/1 | +180 ± 22 points per run against the previous setting, wins/losses 20/0 | 1/1 |
| 4 | particle-find | default | 8/9 at the emulated scored beam | 1/1 | 54/60 | 1/1 |
| 5 | particle-size | default | 14/15 at the practice beam (about 14), and 15/17 at the emulated scored beam | 1/1 | 5–10 µm: 58/60; 3.5–6.5 µm at the scored beam: 45/60 | 1/1 |
| 6 | track-crack | fast | 4/4, of which 3/3 with the final settings; default version 8/8 (7) | 1/1 (default) | default 20/20 | 2/2 (default and fast) |
| 7 | track-short | fast | 7/7, of which 3/3 with the final survey order; default version 9/9 (9) | 1/1 (default) | default 20/20 | 2/2 (default and fast) |
| 8 | gap-particle | default | 8/8 (7) | 1/1 | 19/20 | 1/1 |
| 9 | cone-angle | default | 8/8 (cones of 6.4–12.4°) | 1/1 | 4–10°: 40/40; 10–16°: 11/20 | 1/1 |

### What the table shows
- **Default version.**
  - On practice, the final default settings were right in 89 of 93 runs. With the final rehearsal on the scored
    commit, they were right in 98 of 102 runs (96 %).
  - The four misses were on the particle hunts. On particle-find, one run found no candidate that passed its checks.
    On particle-size, three size readings fell outside the 4 % tolerance.
- **Fast version.**
  - On practice it was right in 11 of 11 runs on the track hunts (7 on track-short, 4 on track-crack) and 2 of 2 on
    pad-crack.
  - On pad-crack it is not our best version, because the scored answer quality fell (see below).
- **Scored runs.** All 13 scored runs of this runner were judged correct: 9 in the first round and 4 in the second.

### Limits of the validation
- **Small, repeating pool.** The practice pool repeats: each hunt has 4–14 distinct practice samples.
- **The fast version is lightly tested.** It has only 4–7 practice runs per hunt.
- **Practice gives no answer quality.** Practice reports right or wrong but no q, so changes to answer quality cannot
  be measured there.
- **Different start beams.** The scored starts use different beams on four hunts (SOLUTIONS.md, section 4). The
  particle hunts were therefore also validated at an emulated scored beam.

## How to run a best version again

Run these on the team server from `~/nano_jacket`, one scored hunt per operator. The wrapper is [scored.sh](scored.sh).

```bash
# default version (patch-etched, cone-angle, gap-particle, pad-crack, particle-find, particle-size, patch-unetched)
bash scored.sh .env.<operator> hunt-<id>

# fast version (track-short, track-crack)
NJ_LIVE_PARAMS=$HOME/nano_jacket/sem-defect-hunt/lab/data/live_params_fast.json bash scored.sh .env.<operator> hunt-<id>
```

Practice (0 points) takes the same switch:

```bash
NJ_LIVE_PARAMS=.../live_params_fast.json python -m lab.live.practice_run --challenge try-hunt-<id> --quiet-s 30
```

Every run begins the same way:
- **Gun.** The gun guard aligns the gun in 5 writes. Every start had the gun at 4–7 % transmission.
- **Coat.** On the hunts that use it, a 20 nm carbon coat removes the charging. It takes 4 actions.
- **Answer.** A scored run always answers. It never gives up.

## Per hunt

### 1. patch-etched — team best 934.62 (menu runner ac89d8c, SEM_JEPA_Yichen); nj runner 934.34 (default version, Mengkun_Tian)
- **Version.** Policy `nj_fsm` with its defaults and no coat. The lens patch finder locates the etched patch on the
  metalens survey. The policy then zooms onto the patch and answers its centre.
- **Run.** 15 actions, 10.8 s on the instrument clock, 20.3 s wall.
- **Where the points went.** The quality was q ≈ 0.95: the answer was inside the 3 µm tolerance but not at the patch
  centre. The time factor was 0.98–0.99.
- **Why it is the best.** It is the only version of this runner that was run scored. Olivia_Zhang's run scored 932.81.
  No faster variant was tested: the run is already short, and a finer centring cannot be checked on practice, which
  reports only right or wrong.

### 2. patch-unetched — team best 957.82 (menu runner ac89d8c, SEM_JEPA_Yichen); nj runner 928.72 (default version, Mengkun_Tian)
- **Version.** Policy `nj_square` with the coat. It measures the flat film square on its first frame, because every
  rescan adds charge. The width is taken along the fast scan axis only.
- **Run.** The answer was 20.934 µm. 19 actions, 23.1 s clock, 31.2 s wall. The quality was q ≈ 0.95–0.96, and about
  3 % was lost to time.
- **Why it is our best.** It is the only version of this runner that was run scored.

### 3. pad-crack — team best 948.08 (menu runner e312037, Olivia_Zhang); nj runner 947.11 (default version, Mengkun_Tian)
- **Version.** Policy `nj_fsm` with the carbon coat. It surveys, zooms in, focuses, scans the stigmator and centres
  the crack before it answers.
- **Run.** 36 actions, 47.5 s clock, 57.9 s wall. The quality was q ≈ 1.0, so time was the whole loss.
- **Why the default is our best.** The fast version scored 894.56 for SEM_JEPA_Yichen:
  - it dropped the stigmator scan and shortened the verify focus;
  - this cut the run to 22 actions;
  - but the final centring was less exact, and q fell to 0.91–0.93.

  The lesson: on locate hunts, prune the search, not the final centring.

### 4. particle-find — team best 959.92 (menu runner 4016e56, Olivia_Zhang); nj runner 956.99 (default version, Mengkun_Tian)
- **Version.** Policy `nj_particle` with the coat. It surveys with the backscattered-electron detector and checks up
  to 20 candidates by size and roundness. It then zooms with re-centring, focuses and answers.
- **Run.** The first candidate passed (8.54 µm, fill 0.79). The run answered at 1743x. 23 actions, 31.2 s clock,
  44.3 s wall. q ≈ 0.99–1.0.
- **Why it is the best.** Time was the whole loss, about 40 points. No faster variant was found on practice.
- **Team best (menu runner 4016e56, Olivia_Zhang): 959.92.** `nj` first with up to 20 candidates, `spot` as fallback:
  21 actions, t 21.6 s. Practice before scoring: right twice, t 19.8 s and 22.6 s.

### 5. particle-size — 965.30 (default version, Mengkun_Tian)
- **Version.** Policy `nj_particle` with the backscattered-electron detector and no coat. It checks up to 20
  candidates and measures the edge diameter. A size correction (d + 1.6/d µm) applies above 1150x.
- **Run.** The first candidate was the particle, and the answer was 9.80 µm. The correction did not apply, because
  this was a large particle. 31 actions, 33.8 s clock, 52.4 s wall. q ≈ 1.0.
- **Why it is the best.** Time was the whole loss, about 35 points. Little is left to gain.

### 6. track-crack — 906.39 (fast version, SEM_JEPA_Yichen)
- **Version.** The same as track-short: coat, narrowed column alignment, no pre-focus bracket and the short verify
  focus. The survey order is unchanged from the default.
- **Run.** 50 actions, 52.6 s clock, 86.3 s wall. The default version had taken 81 actions and scored 849.37.
- **Why it is the best.** The fast version gained +57.0 points. On practice it was 4/4 right, at 42–58 s server time.

### 7. track-short — team best 936.39 (menu runner ac89d8c, Olivia_Zhang); nj runner 933.40 (fast version, SEM_JEPA_Yichen)
- **Version.** Policy `nj_fsm` with the carbon coat and Jie Fan's column alignment. In `live_params_fast.json`:
  - **Column alignment, narrowed.** The wide focus series uses 0, ±30 and ±60 µm. It widens to ±90 µm only when the
    best focus lies at the edge. The fine stigmator scans take 4 pictures each, in 2 rounds instead of 4.
  - **Pre-focus bracket.** The policy drops the pre-focus bracket after the column alignment. The column alignment has
    already set focus.
  - **Verify focus.** The final verify focus uses 3 points, 20 µm apart.
  - **Survey order.** The survey starts at y = 233 µm and moves downwards. All 23 correct practice answers lay at
    y = 226–243 µm.
- **Run.** 45 actions, 45.9 s clock, 72.5 s wall. The default version had taken 81 actions and scored 873.25.
- **Why it is the best.** The time saving was +60.2 points. The quality was kept: on practice the fast version was 7/7
  right, at 42–48 s server time.
- **Known risk.** The survey order is a prior from the practice samples. If a scored sample lay far from that band,
  the survey would still reach it, only later.
- **Team best (menu runner ac89d8c, Olivia_Zhang): 936.39.** The same fast settings with one fine stigmator round instead
  of two: 41 actions, t 45.7 s (server `run.time_used`). On practice it was right at 40.5 s instrument clock.

### 8. gap-particle — 862.51 (default version, Mengkun_Tian)
- **Version.** Policy `jie_gap`, which is Jie Fan's grain solver (`lab/jie/grain.py`) with the full column alignment.
  Short detector streaks are removed first. If grain.py holds back a clear sighting, our fallback answers it at
  16000x; this was not needed in the run.
- **Run.** One strong grain at (−222.85, −143.87) µm, answered on the first sighting. 81 actions, 84.1 s clock,
  155.2 s wall.
- **Why it is the best.** It is the highest of the team's three scored runs on this hunt. The other two scored
  852.67 (SEM_JEPA_Yichen) and 847.51 (Olivia_Zhang).

### 9. cone-angle — 906.76 (default version, Mengkun_Tian)
- **Version.** Policy `nj_cone_jie`, which is Jie Fan's cone v2 with `net_rule "nj"`. No coat.
- **How the angle is chosen.**
  1. If our angle network C is confident (mean log σ ≤ −1.0) and its angle lies within 4–10°, that angle is the answer.
  2. Otherwise, a formula reading above 10° goes to Jie's wide-angle estimate.
  3. Otherwise, the formula reading is the answer.
- **Run.** The network answered 9.24° from 8 frames (mean log σ −2.62, spread 0.0036 rad). 66 actions, 69.4 s clock,
  116.5 s wall. The quality was q ≈ 0.98–1.0.
- **Why it is the best.** It is the highest of the team's three scored runs on this hunt (906.76; the others 900.68,
  SEM_JEPA_Yichen, menu runner ac89d8c, and 895.46, Olivia_Zhang, menu runner 4016e56). Its estimated answer quality was near 1.

## Credits
Contributions of all six members (integrated components and experimental research) are listed in [SOLUTIONS.md](SOLUTIONS.md), section 6.
