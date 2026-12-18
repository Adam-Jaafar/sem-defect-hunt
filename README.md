# Nano_jacket — Universal SEM Defect Hunt Agent (Microscopy Hackathon 3, challenge 3.2)

**Final result: 9 of 9 scored hunts correct, team score 8377.79** (official leaderboard `GET /v1/leaderboard`,
17 December 2026). Every hunt is solved by an automatic agent on the Virtual SEM digital twin: it repairs the instrument
state (gun, astigmatism, charging), surveys the specimen, detects the target, zooms, verifies and answers — without human input.

- Challenge portal: https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=sem-defect-hunt
- **1–2 page summary:** [docs/nano_jacket/PROJECT_SUMMARY.md](docs/nano_jacket/PROJECT_SUMMARY.md)
- **Best version per task, how to rerun it, validation:** [docs/nano_jacket/BEST_VERSIONS.md](docs/nano_jacket/BEST_VERSIONS.md)
- **Every scored run:** [docs/nano_jacket/SCORED_RUNS.md](docs/nano_jacket/SCORED_RUNS.md) ·
  **How each task is solved:** [docs/nano_jacket/SOLUTIONS.md](docs/nano_jacket/SOLUTIONS.md)

## The challenge (3.2, Universal SEM Defect Hunt Agent)

Challenge by Diogo Aguiam and Joana Santos (INL); contacts Diogo Aguiam and Boris Slautin.

- **Task.** Build an agent that controls a digital twin of a scanning electron microscope (SEM). Each run starts with a
  task description and a misaligned microscope at an unknown position on the sample; the agent has to adjust the
  microscope, explore the sample, and find or measure the requested defect: particles, cracks, broken electrical
  connections and fabrication defects.
- **Input.** The Virtual SEM with a Python API and a Gymnasium environment; four specimen types; nine practice tasks with
  randomized defects and microscope settings.
- **Expected output.** One algorithm or agent that solves all nine tasks (computer vision, reinforcement learning, AI
  agents or any combination).
- **Competition.** Agents are trained and tested in practice mode, then run on the nine scoring tasks. Each operator has
  one attempt per task; accuracy and speed determine the score.
- **Resources.** Competition portal, API documentation and leaderboard:
  https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=sem-defect-hunt

## Results — team best per task

| # | Task | Score | Operator | Runner and version | Method |
|---|---|---|---|---|---|
| 1 | patch-etched | **934.62** | SEM_JEPA_Yichen | `runners/final_runner` (ac89d8c) | lens-patch finder on the metalens survey, zoom, answer the patch centre |
| 2 | patch-unetched | **957.82** | SEM_JEPA_Yichen | `runners/final_runner` (ac89d8c) | carbon coat; width of the film square on the first frame along the fast scan axis |
| 3 | pad-crack | **948.08** | Olivia_Zhang | `runners/jie_scored` (e312037) | carbon coat, survey, zoom, focus and stigmator scan, centre the crack |
| 4 | particle-find | **959.92** | Olivia_Zhang | `runners/particle_find_4016e56` (4016e56) | carbon coat, backscattered survey, up to 20 candidates by size and roundness, zoom |
| 5 | particle-size | **965.30** | Mengkun_Tian | `lab/` nj runner, default (0323177) | backscattered survey, candidate check, edge diameter with small-particle correction |
| 6 | track-crack | **906.39** | SEM_JEPA_Yichen | `lab/` nj runner, fast (df83d76) | carbon coat, narrowed column alignment, reference-free track detector |
| 7 | track-short | **936.39** | Olivia_Zhang | `runners/final_runner` (ac89d8c) | as task 6, one fine stigmator round, survey from the practice band downwards |
| 8 | gap-particle | **862.51** | Mengkun_Tian | `lab/` nj runner, default (0323177) | full column alignment, streak removal, grain solver on the comb gaps |
| 9 | cone-angle | **906.76** | Mengkun_Tian | `lab/` nj runner, default (0323177) | 30000x frames; angle network C (ONNX) when confident, else the sidewall formula |
| | **Total** | **8377.79** | | | |

Score = 1000 · q · exp(−t/900) − 50 · alarms. All 27 scored runs of the team were judged correct (14 by the menu runner,
13 by the nj runner). The server does not report q; estimated from the score and the bounds on t it was about 0.95–1.0, so
most of the remaining loss is time, and on the patch hunts also answer quality.

## Repository layout

| Path | Content |
|---|---|
| `lab/` | the nj pipeline: policies (`lab/policies/nj_*`, `jie_gap`, `nj_cone_jie`), recognisers (`lab/recog/`), column alignment, grain solver and coat prelude (`lab/jie/`, `lab/live/coat.py`), live runners (`lab/live/practice_run.py`, `score_run.py`), settings (`lab/data/live_params.json`, `live_params_fast.json`) |
| `runners/jie_scored/` | menu runner e312037: key prompt, scored-run guard, resume after a crash, practice agent bb22c08 |
| `runners/final_runner/` | menu runner ac89d8c: e312037 with the `lab/` of 44eb2a2 and the fast track settings |
| `runners/particle_find_4016e56/` | menu runner 4016e56: faster particle-find path |
| `docs/nano_jacket/` | final documents (results, scored runs, solutions, summary), figures, team notes |
| `src/`, `scripts/`, `tests/`, `metrology/`, `report/` | earlier prototype, metrology evaluation and benchmarks (see [README_prototype.md](README_prototype.md)) |

## How to run

nj runner (from the repository root):
```bash
pip install -r requirements.txt
python -m lab.live.practice_run --challenge try-hunt-track-short --quiet-s 30                        # practice, 0 points
NJ_LIVE_PARAMS=lab/data/live_params_fast.json python -m lab.live.practice_run --challenge try-hunt-track-crack
bash docs/nano_jacket/scored.sh .env.<operator> hunt-<id>                                            # scored, one attempt
```

Menu runner (any folder under `runners/`):
```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python test_scored.py                      # offline tests, no key
.venv/bin/python run_scored.py --practice            # menu on the practice tasks, 0 points
.venv/bin/python run_scored.py rehearse particle-find
.venv/bin/python run_scored.py                       # scored menu: choose a task number, confirm with y
```
The key is typed at a hidden prompt and never saved. A scored task starts only if it is open with exactly one attempt left.
No keys or `.env` files are in this repository.

## Reproducibility notes

- `lab/data/live_params.json` refers to two files by team-server paths: the MEMS reference masks (`specimen_masks`) and
  the angle network (`angle_net`). Copies are in this repository: `shared/mems_s7_reference/` and
  `runners/final_runner/lab/data/angle_net_C.onnx`; point the two entries there (the runners in `runners/` already do).
- `docs/nano_jacket/scored.sh` expects the code in a project folder with a virtual environment one level up and a
  named operator key file `.env.<operator>`; keys are not part of the repository.
- `runners/final_runner/lab/live/score_run.py` differs from the scored build ac89d8c only in one docstring word
  (an approval phrase translated to English); `run_scored.py` does not use that file, and no measuring step changed.

## Team and contributions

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
