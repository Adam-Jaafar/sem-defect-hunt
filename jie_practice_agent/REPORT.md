# Practice agent: status report (Jie), 17 December 2026

Branch `jie-hackathon3-practice-agent`, folder `jie_practice_agent/`. Everything is in this one new folder; no existing file of the
repository is changed, and the branch `jie-hackathon3` stays as it is.

**This is the agent version, for practice only.** The program refuses scored hunts (section 2). No scored run was made with it.

**Not integrated yet:** Yilong's cone-angle network weights (network C) and his MEMS reference pictures (`nj/integration-v1`
cb58799, `shared/`). They will be added in a later version.

## 1. Status of the nine tasks

Verdicts are from the competition server, zero-point practice, a new sample in each run.

READY means: the last two runs of one version were right *and* the agent was sure, each within 480 s and 120 actions, with no touch alarm.

| Task | Status | Right / runs | Time | Actions | Answered by | Version |
|---|---|---|---|---|---|---|
| patch-etched | **READY** | 2 / 2 | 13-15 s | 14 | `nj` | 3a470b3 |
| patch-unetched | **READY** | 2 / 2 | 20-21 s | 21-22 | `jie` | 3a470b3 |
| pad-crack | **READY** | 2 / 2 | 25-28 s | 25-26 | `jie` | 3a470b3 |
| track-short | **READY**, carbon coat | 4 / 4 | 92-126 s | 89-99 | `strict` | 3a470b3 |
| track-crack | **READY**, carbon coat | 4 / 4 | 82-124 s | 82-92 | `nj` | 3a470b3 |
| gap-particle | **READY** | 2 / 2 | 83-95 s | 72-77 | `grain` | 3a470b3 |
| particle-find | **READY**, carbon coat | 3 / 3 | 40-50 s | 42-45 | `nj` 2, `spot` 1 | 1dc7ffd |
| particle-size | **NOT READY**, carbon coat | 3 / 3 | 86-109 s | 71-98 | `nj` 2, `spot` 1 | 1dc7ffd |
| cone-angle | **NOT READY** | 0 / 2 | 142-156 s | 136-138 | no answer | 3a470b3 |

- **particle-size:** all three answers were right, but the agent was sure only once. It is close, not proven.
- **cone-angle:** no answer in both runs. It was right once, with the first version (59c38dd). Until network C is integrated, use
  **Yilong's** pipeline: his handover reports 5 of 5 practice runs right, the last two answered by network C.
- The numbers of runs are small. Two right out of two does not prove a high success rate.

![Final pictures](report/figures/answers.jpg)

### All 61 runs of the night

| Version | Right / runs | What changed |
|---|---|---|
| 59c38dd | 7 / 11 | first version; tracks, gap-particle and particle-size wrong |
| 01d756d, 2f85dbc | 0 / 8 | hard tasks only; attempts to fix focus and stigmators |
| 297ded3 | 1 / 4 | particle-size right |
| eb80271 | 2 / 4 | gap-particle and particle-size right |
| **3a470b3** | 18 / 22 | carbon coat on the tracks; six tasks READY |
| 21c53d9 | 3 / 6 | particle tasks only; carbon coat there too |
| **1dc7ffd** | 6 / 6 | particle tasks only; loose-particle check |

Every run is in [report/practice_runs.csv](report/practice_runs.csv).

### Which code this is

The code here is version 1dc7ffd, cleaned for the repository: one solver renamed to `strict`, unused files removed, comments shortened.
The steps of the agent are the same. This folder reports itself as version `6b37015`.

- The **cleaned copy has passed the offline tests but has not been run on the server.**
- The six tasks tested with 3a470b3 were not run again with 1dc7ffd. The changes between the two are for the particle tasks, but
  `column.py`, `solvers.py` and `run_practice.py` are shared.
- So one practice round of all nine tasks with this folder is the first thing to do.

## 2. Scored hunts are refused

- `practice_guard.py` is the only way to the server. It accepts a task only if its id starts with `try-hunt-`, its title starts with
  `Practice (0 points)` and its scoring formula is 0. Everything else is refused before a request leaves the computer.
- There is no flag for scored hunts. The scored runner and the other live scripts of `nj/integration-v1` are not in this folder.
- It never takes over a run that another program has open.
- A scored version would be a separate program, only after the team agrees.

## 3. What was merged, from whom, and how

| From | What | How it is used |
|---|---|---|
| **Yilong Dai**, `nj/integration-v1` 2277462 (checked again at f8f2d1f) | `lab/`: the solver `nj`, gun guard, sample recognition, settings per hunt | copied; `nj_particle.py` changed; runners, tests, offline environments and unused policies left out. First solver on patch-etched, track-crack, particle-size and cone-angle |
| **Yilong Dai**, 2c2ca15 | measure the particle with BSE, particle at least 60 px wide | setting taken over for particle-size |
| **Mengkun Tian**, `main` 2354631 and `report/practice` | gun starts at 0 and can be rewritten during a run; coat and vent procedure; charging findings | no code copied; used in `beam.py` and `prep.py`. His gun-alignment idea is also the basis of Yilong's gun guard |
| **Adam**, `main` 2354631 | detector, kinematics and image metrics in `src/sem_defect_hunt/` | three modules copied unchanged, because `nj` needs them |
| **Jie** | solver `jie` (`practice_task.py`, `agent/`), solver `strict` (`strict/`) | own work, changed after the real runs |
| **Jie**, new in this folder | `run_practice.py`, `solvers.py`, `practice_guard.py`, `prep.py`, `beam.py`, `column.py`, `finish.py`, `grain.py`, `spot.py`, `size.py`, `streaks.py`, `fake_server.py`, `test_practice.py` | joins the parts into one agent |

Olivia's metrology evaluation and Yichen's detector work were read but not merged.
AI coding assistants were used to write and review the code in this folder.

**How the solvers work together.** They play one after the other in the same run. The order per task comes from the practice results.
The first sure answer is sent. If nobody is sure, two solvers that agree count, then the best find that has a real picture behind it.
The agent does not send a fixed guess, the stage centre or an expected value.

## 4. What made the difference

**Charging on the chip samples.** The scan leaves a sharp print of the wires that grows with dose and does not blur with focus. Focus and
stigmator scans then follow the print, not the beam, so every earlier version failed on the tracks. A 20 nm carbon coat removes it. It
costs four actions. With it, both track tasks went from 0 right to 8 of 8.

![Print of the wires at wrong focus, bare and coated](report/figures/charging.jpg)

*First picture, then the same place 170 um out of focus on either side. Bare sample: the wires appear although the beam is far out of focus.
Coated: no print.*

**Focus on the target.** Focus measured 273 um away was wrong on the target. `finish.py` now focuses there before a track answer.

**Round particles.** A ball has a soft edge in BSE, and the strict edge test refused real particles. `spot.py` looks for one bright,
round, isolated disc of 3.3-14 um instead.

## 5. Failures and open items

1. **cone-angle:** add network C and its loader (needs `torch`), then two practice runs.
2. **MEMS samples:** the reference pictures are not used yet. The layout mask for MEMS is off, so a layout feature could be taken for a
   particle.
3. **particle-size:** right but often not sure. The limit for "sure" is a 3 % edge spread and was not loosened to make it look better.
4. **One practice round with this cleaned folder** (section 1).
5. **The coat is a choice for the whole run.** It is on for both track and both particle tasks. gap-particle is also a chip task, but was right
   without it.
6. **Offline tests only show that the parts fit together.** The fake samples are simple and say nothing about the success rate.

## 6. Checks

- 55 offline tests pass, including: scored ids are refused, at most one answer is sent per run, a lost connection does not send it twice, an open run of another program is left alone.
- No key is in this folder. A key is read from the environment or typed in hidden, and is not stored.
