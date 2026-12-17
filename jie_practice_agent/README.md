# Practice agent for the nine SEM defect hunts

This is the **agent version**: one command plays a practice task from start to answer without a person.

> **Practice only. This program refuses scored hunts.** It can only start the zero-point `try-hunt-*` tasks.
> `hunt-*` cannot be read, started or answered with it, and there is no option that changes this. No scored run was made with it.

> **Not integrated yet:** the cone-angle network weights (network C) and the MEMS reference pictures from
> `nj/integration-v1`, folder `shared/`. They will come in a later version of this branch. Until then cone-angle is not ready.

Status, evidence, sources and failures: [REPORT.md](REPORT.md). All server verdicts: [report/practice_runs.csv](report/practice_runs.csv).

## Run it

```bash
pip install -r requirements.txt
pip install "semtwin @ git+https://github.com/daguiam/semtwin-hackathon"

cd jie_practice_agent
python run_practice.py patch-etched pad-crack     # these two, one new sample each
python run_practice.py                            # all nine
python run_practice.py track-crack --rounds 2     # twice
python run_practice.py --report                   # table of the saved results, no server
python test_practice.py                           # 55 offline tests, no server, about 7 minutes
```

The operator key is read from `SEMTWIN_KEY` or typed in hidden. It is never written to a file or log. One key per person, and
only one program at a time on a key. Pictures, log and verdict of each run go to `outputs/practice/` (ignored by git).

## What happens in a run

1. A new practice sample starts. On the track and particle tasks the sample gets a 20 nm carbon coat (vent, coat, pump, beam on).
2. The electron gun is aligned. Where it matters, aperture, stigmator centre, focus and both stigmators follow (`column.py`).
3. The solvers for that task play in a fixed order, in the same run, until one is sure or two agree.
4. One answer is sent, at the view it belongs to, and the server verdict is saved. A fixed guess is never sent.

Limits are those of the real hunts: 600 s, 150 actions, one answer.

## Files

| File | Role |
|---|---|
| `run_practice.py` | start here: runs the tasks, sends one answer, writes the result table |
| `practice_guard.py` | the only way to the server; lets nothing but practice tasks through |
| `solvers.py` | which solver plays first on which task, and when an answer is good enough |
| `prep.py`, `beam.py`, `column.py`, `finish.py` | coat, beam check, column alignment, last focus on the target |
| `grain.py`, `spot.py`, `size.py`, `streaks.py` | gap-particle, loose particle, second diameter measurement, noise streaks |
| `practice_task.py`, `agent/` | solver `jie` |
| `strict/` | solver `strict` |
| `lab/` | solver `nj` and the gun guard (Yilong) |
| `src/sem_defect_hunt/` | three modules of the team package in `main` that `nj` needs |
| `fake_server.py`, `test_practice.py` | offline server and tests |
