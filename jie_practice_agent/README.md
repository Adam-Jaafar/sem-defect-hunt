# Practice agent for the nine SEM defect hunts, version 2

This is the **agent version**: one command plays a practice task from start to answer without a person. This build is `bb22c08`.

> **Practice only. This program refuses scored hunts.** It can only start the zero-point `try-hunt-*` tasks.
> `hunt-*` cannot be read, started or answered with it, and there is no option that changes this. No scored run was made with it.

**Practice result: 18 of 18 right** in two full rounds of all nine tasks with this build (17 December, 14:32 to 15:42).

New in version 2: the cone-angle network of Yilong Dai, no limits on the measured angle, and a better check of the particle diameter.
Status, evidence and sources: [REPORT.md](REPORT.md). Details of the new parts: [INTEGRATION.md](INTEGRATION.md).
The two rounds: [report/full_rounds.csv](report/full_rounds.csv). All server verdicts of the day: [report/practice_runs.csv](report/practice_runs.csv).

## Run it

Python 3.12. PyTorch is not needed, the network runs in OpenCV.

```bash
pip install -r requirements.txt
pip install "semtwin @ git+https://github.com/daguiam/semtwin-hackathon"

cd jie_practice_agent
python run_practice.py patch-etched pad-crack     # these two, one new sample each
python run_practice.py                            # all nine
python run_practice.py cone-angle --rounds 2      # twice
python run_practice.py --report                   # table of the saved results, no server
python -m unittest test_bundle test_integration test_practice      # offline tests, no server, about 7 minutes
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
| `lab/` | solver `nj` and the gun guard (Yilong), with local changes |
| `lab/recog/cone_net.py`, `lab/recog/cone_review.py`, `lab/data/angle_net_C.onnx` | network C in OpenCV, and the rules for its use |
| `practice_assets.py` | finds the network and the optional MEMS pictures (not included) |
| `src/sem_defect_hunt/` | three modules of the team package in `main` that `nj` needs |
| `fake_server.py`, `test_*.py` | offline server and tests |
