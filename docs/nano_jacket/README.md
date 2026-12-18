# Nano_jacket documents (branch `nano-jacket-final`)

Team Nano_jacket's documents for challenge 3.2 (SEM Defect Hunt). They give the scored results, the method behind
each result, and how to run it again.

## Start here
0. **[PROJECT_SUMMARY.md](PROJECT_SUMMARY.md)**: the 1–2 page summary of the project.
1. **[BEST_VERSIONS.md](BEST_VERSIONS.md)** has the best result per hunt, which version produced it, how to run it
   again, why it is the best we have, and the validation accuracy of each version. The final team result is **8377.79, 9 of 9 correct** (leaderboard, 17 December 21:58 Central).
2. **[SCORED_RUNS.md](SCORED_RUNS.md)** records every scored run of this runner. It covers two rounds:
   - Mengkun_Tian, default version: 9 of 9 correct, 8224.35;
   - SEM_JEPA_Yichen, fast version: track-crack, track-short, pad-crack and gap-particle;
   - the menu runner (`run_scored.py`, folder `runners/` of this branch): Olivia_Zhang (9 hunts) and SEM_JEPA_Yichen
     (6 hunts), with five of the nine team bests.

   For each run it gives the actions, the time, the score check and the lessons learned.
3. **[SOLUTIONS.md](SOLUTIONS.md)** explains how each hunt is solved, which settings are used and the practice and
   simulator evidence for each. It also lists the known risks and who contributed what.

## Settings and launcher
- **Default version:** `lab/data/live_params.json`.
- **Fast version:** `lab/data/live_params_fast.json`, selected with `NJ_LIVE_PARAMS`. It is used for track-short and
  track-crack.
- **[scored.sh](scored.sh):** the scored-run wrapper used on the team server. It takes one operator key file per run
  and refuses the key that teammates use for their own runs.

## Background
- [HANDOVER.md](HANDOVER.md): the night settings and the 10:00 acceptance on 17 December.
- [EVAL_TEAM_METHODS.md](EVAL_TEAM_METHODS.md) and [eval_team/](eval_team/): the offline evaluation of team methods
  that were not merged.
- [REPORT_decision.md](REPORT_decision.md): the decision module (16 December).
- [TEAM_STATUS.md](TEAM_STATUS.md) and [team/](team/): everyone's work, collected on 16 December.
- [figures/](figures/) and [progress_and_replay.html](progress_and_replay.html): figures and a replay of runs.

No keys and no `.env` files are in this branch.
