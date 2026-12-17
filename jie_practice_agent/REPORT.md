# Practice agent version 2: status report (Jie), 17 December 2026

Branch `jie-hackathon3-practice-agent`, folder `jie_practice_agent/`, build `bb22c08`. No file of the team outside this folder is changed, and the branch
`jie-hackathon3` stays as it is.

**This is the agent version, for practice only.** The program refuses scored hunts (section 2). No scored run was made with it.

## 1. Result: two full rounds, 18 of 18 right

On 17 December, 14:32 to 15:42, all nine practice tasks were run twice in a row with exactly this build (`bb22c08`), with no change in between, one
answer per run. Verdicts are from the competition server, zero points.

| Task | Round 1 | Time | Actions | Solver | Round 2 | Time | Actions | Solver |
|---|---|---|---|---|---|---|---|---|
| patch-etched | right, sure | 15 s | 14 | `nj` | right, sure | 14 s | 14 | `nj` |
| patch-unetched | right, sure | 21 s | 21 | `jie` | right, sure | 19 s | 22 | `jie` |
| pad-crack | right, sure | 27 s | 26 | `jie` | right, sure | 27 s | 25 | `jie` |
| particle-find, carbon coat | right, sure | 42 s | 42 | `nj` | right, sure | 51 s | 42 | `nj` |
| particle-size, carbon coat | right, sure | 105 s | 75 | `nj` | right, sure | 124 s | 88 | `nj` |
| track-crack, carbon coat | right, sure | 122 s | 84 | `nj` | right, sure | 121 s | 86 | `nj` |
| track-short, carbon coat | right, sure | 146 s | 91 | `strict` | right, sure | 184 s | 120 | `jie` |
| gap-particle | right, sure | 110 s | 67 | `grain` | right, sure | 91 s | 61 | `grain` |
| cone-angle | right, not sure | 108 s | 79 | `nj` | right, not sure | 97 s | 78 | `nj` |
| **Total** | **9 / 9 right** | 698 s | 499 | | **9 / 9 right** | 729 s | 536 | |

Time is the server's run time at the answer. No touch alarm and no program error in any run. As a file: [report/full_rounds.csv](report/full_rounds.csv).

### Status

READY means: the last two runs of one version were right *and* the agent was sure, each within 480 s and 120 actions, with no touch alarm.

- **READY (8):** patch-etched, patch-unetched, pad-crack, particle-find, particle-size, track-crack, track-short, gap-particle.
- **cone-angle: right 4 of 4 with this build, but not READY by this rule.** It was sure only once. Above 10 degrees, or when network and formula
  differ, the agent always says "not sure". The four answers were 10.57, 9.55, 4.56 and 14.49 degrees.

### How to read this

- **Practice samples come back.** There is a limited number of samples per task, so several of the 18 samples had been met earlier in the day,
  for example track-short and cone-angle in round 2. The agent stores no answers and does not use earlier ones, but the rules were
  developed on some of these samples. New samples may be harder.
- **track-short in round 2 was close.** The first solver (`strict`) gave no answer, the second (`jie`) found it, with 120 actions, just at the limit of READY.
- 18 of 18 is still a small number. It does not prove a success rate of 100 %.

![Final pictures](report/figures/answers.jpg)

### All 94 runs of 17 December

| Version | Right / runs | What changed |
|---|---|---|
| 59c38dd | 7 / 11 | first version; tracks, gap-particle and particle-size wrong |
| 01d756d, 2f85dbc | 0 / 8 | hard tasks only; attempts to fix focus and stigmators |
| 297ded3 | 1 / 4 | particle-size right |
| eb80271 | 2 / 4 | gap-particle and particle-size right |
| 3a470b3 | 18 / 22 | carbon coat on the tracks; six tasks READY |
| 21c53d9 | 3 / 6 | particle tasks only; carbon coat there too |
| 1dc7ffd | 6 / 6 | particle tasks only; loose-particle check |
| **6b37015 (version 1)** | 8 / 9 | one round of all nine; cone-angle wrong |
| 742d344 | 3 / 4 | cone-angle and particle-size only; network C, no angle limits |
| **bb22c08 (version 2)** | **20 / 20** | the network decides when it differs from the formula; two cone-angle runs, then two full rounds |

Every run is in [report/practice_runs.csv](report/practice_runs.csv).

## 2. Scored hunts are refused

- `practice_guard.py` is the only way to the server. It accepts a task only if its id starts with `try-hunt-`, its title starts with
  `Practice (0 points)` and its scoring formula is 0. Everything else is refused before a request leaves the computer.
- There is no flag for scored hunts. The scored runner and the other live scripts of `nj/integration-v1` are not in this folder.
- It never takes over a run that another program has open, and sends one answer per run.
- A scored version would be a separate program, only after the team agrees.

## 3. What was merged, from whom, and how

| From | What | How it is used |
|---|---|---|
| **Yilong Dai**, `nj/integration-v1` 2277462 | `lab/`: the solver `nj`, gun guard, sample recognition, settings per hunt | copied; `nj_cone.py` and `nj_particle.py` changed; runners, tests, offline environments and unused policies left out. First solver on patch-etched, track-crack, particle-size and cone-angle |
| **Yilong Dai**, cb58799, `shared/` (**new**) | cone-angle network C | weights converted to ONNX with 16-bit numbers (22 MB), so OpenCV runs them without PyTorch. Same result to 0.001 degrees on saved pictures |
| **Yilong Dai** (**new in use**) | edge-width law for the angle | used together with the formula above 10 degrees |
| **Yilong Dai**, 2c2ca15 | measure the particle with BSE, particle at least 60 px wide | setting taken over for particle-size |
| **Yilong Dai**, cb58799, MEMS reference pictures | layout reference for particle search | the code can use them, but the pictures are **not included**: no particle run so far was on a sample recognised as MEMS, and an offline test showed no gain |
| **Mengkun Tian**, `main` 2354631 and `report/practice` | gun starts at 0 and can be rewritten during a run; coat and vent procedure; charging findings | no code copied; used in `beam.py` and `prep.py`. His gun-alignment idea is also the basis of Yilong's gun guard |
| **Adam Jaafar**, `main` 2354631 | detector, kinematics and image metrics in `src/sem_defect_hunt/` | three modules copied unchanged, because `nj` needs them |
| **Jie** | solver `jie` (`practice_task.py`, `agent/`), solver `strict` (`strict/`) | own work, changed after the real runs |
| **Jie** | `run_practice.py`, `solvers.py`, `practice_guard.py`, `prep.py`, `beam.py`, `column.py`, `finish.py`, `grain.py`, `spot.py`, `size.py`, `streaks.py`, `practice_assets.py`, `lab/recog/cone_review.py`, `fake_server.py`, tests | joins the parts into one agent |

Olivia's metrology evaluation and Yichen's detector work were read but not merged.
AI coding assistants were used to write and review the code in this folder.

**How the solvers work together.** They play one after the other in the same run. The order per task comes from the practice results.
The first sure answer is sent. If nobody is sure, two solvers that agree count, then the best find that has a real picture behind it. Two
diameters of the same particle do not confirm each other that way.
The agent does not send a fixed guess, the stage centre or an expected value.

## 4. What made the difference

**Charging on the chip samples.** The scan leaves a sharp print of the wires that grows with dose and does not blur with focus. Focus and
stigmator scans then follow the print, not the beam, so every earlier version failed on the tracks. A 20 nm carbon coat removes it. It
costs four actions. With it, both track tasks went from 0 right to 14 of 14. Only carbon was tried, not gold.

![Print of the wires at wrong focus, bare and coated](report/figures/charging.jpg)

*First picture, then the same place 170 um out of focus on either side. Bare sample: the wires appear although the beam is far out of focus.
Coated: no print.*

**Focus on the target.** Focus measured 273 um away was wrong on the target. `finish.py` now focuses there before a track answer.

**Round particles.** A ball has a soft edge in BSE, and the strict edge test refused real particles. `spot.py` looks for one bright,
round, isolated disc of 3.3-14 um instead.

**Angle limits (new).** Version 1 read 12.1 degrees, cut it to the limit of 10, and the server said wrong. Edges wider than 65 nm were called
blurred, but a steep wall has a wide edge too. Both limits are gone.

**Network against formula (new).** At 14:07 the formula read 4.88 degrees and was wrong, the network read 4.14. Now the network is sent when the two
differ, if it is steady. Above 10 degrees, outside its training range, it has no vote.

**Diameter measured twice (new).** The particle is measured at two magnifications. The answer is sure only when both agree within 1.5 % and both rims
are clean.

## 5. Failures and open items

1. **Large angles rest on few runs.** 10.57 and 14.49 degrees were accepted. So the limit of 10 degrees was wrong, but the new rule has been tested only twice.
2. **"Network before formula" has been sent once live and was accepted** (4.56, the formula read 5.05). The rule comes from one wrong answer of the
   formula and from Yilong's simulation (85 against 74 of 96).
3. **track-short:** the solver `strict` gave no answer in round 2, because its focus curve was too flat for its own rule. `jie` is the safety net, at the cost of time.
4. **track-crack, track-short, particle-size, cone-angle and gap-particle take 90 to 185 s.** They are right, but time costs points.
5. **The coat is a choice for the whole run.** It is on for both track and both particle tasks. gap-particle is also a chip task, but was right
   without it. On cone-angle the server does not allow a coat.
6. **Offline tests only show that the parts fit together.** The fake samples are simple and say nothing about the success rate.

## 6. Checks

- 86 offline tests, 83 pass and 3 are skipped without the MEMS pictures. They include: scored ids are refused, at most one answer is sent per run, a lost connection
  does not send it twice, an open run of another program is left alone.
- No key is in this folder. A key is read from the environment or typed in hidden, and is not stored.
