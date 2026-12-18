# lab: offline experiment framework

Batch evaluation of complete task policies against an offline environment,
scored the way the competition server scores. Offline only: no server
client, no key.

```sh
# from the repository root, with the project virtual environment active
python -m unittest discover -s lab/tests -t . -v
python -m lab.run --task all --policy oracle --seeds 5 --workers 8 --name oracle_check
python -m lab.run --task particle-find,track-short --policy adam_fsm --seeds 20 --workers 40
```

Results go to `results/<date>_<name>/` (ignored by git):

- `trials.csv`: one row per (task, seed): outcome, predicted score, answer
  quality q, error, modelled time t, actions, frames, per-phase time and
  actions, failure reasons.
- `summary.md`: per-task success rate, mean predicted score, outcome
  distribution, reasons for wrong answers, time and actions per phase.
- `config.json`: arguments, time model, git commit, package versions.

## Pieces

| file | role |
|---|---|
| `tasks.py` | the nine scored challenge definitions (`data/challenges.json`), answer quality and the official score |
| `timing.py` | wall-clock model: request round trip, frame overhead, download, frame time, waits; replaced by calibrated values with `--time-model file.json` |
| `session.py` | `LabSession`: the semtwin session calls our agents use, with server accounting (one action per write call, 150-action and 600-second budgets, locked actions, live-format read-outs, one submission) |
| `envs/proxy.py` | proxy environment: Adam's three texture archetypes mapped to six tasks, scan rotation, challenge-like misaligned starts; three tasks explicitly unsupported |
| `policies/` | `oracle` (ceiling; reads the truth), `null` (never answers), `adam_fsm` (Adam's four-stage agent, unchanged) |
| `device.py` | `get_device()` from `NJ_DEVICE` (`cpu` default, `cuda`) |
| `run.py` | parallel runner: one fresh process per trial, at most 75% of cores, deterministic seeds |

## Outcomes

`solved`, `wrong` (with reasons `not_at_target`, `target_not_in_view`,
`target_too_small`, `target_not_sharp`, `value_out_of_tolerance`),
`budget-actions`, `budget-time`, `no-submit`, `policy-unsupported`,
`env-unsupported`, `error:<exception>`.

## Predicted score

`1000 · q · exp(−t/900) − 50 · touch alarms`, zero for a wrong or missing
answer. `t` is the modelled request time plus the policy's measured compute
time between calls, because the server counts wall-clock time.

## Limits

The proxy environment is not calibrated against the live server: image
appearance, stigmator scale, tilt and the time model are placeholders.
Compare policies with it; do not read its success rates as predictions.

## Findings on the live sandbox (Nano_jacket, 15-16 December)

Measured on sandbox sessions (never on a scored challenge) and checked offline.

- **Charging on asic at the hunt settings.** At 5.5 kV, spot 5 the first frame of a fresh field is clean,
  but every further exposure of the same field charges it: the insulator-to-wire level rises 0.31, 0.42,
  0.52, 0.62, 0.73 over five frames at 2350x, and the second frame at 9400x is already inverted. The charge
  survives a change of settings and decays only partly within 10 s; 3 kV, spot 5 charges about half as fast.
  A focus bracket on one field is biased towards its first frame. Consequence in `policies/nj_fsm.py`:
  survey tiles do not overlap, both focus brackets run on a neighbouring band (`pre_focus_away_um`,
  `focus_away_fields`), and the candidate gets one zoom frame and one verify frame.
- **Charge drift moves the image.** The accumulated charge deflects the beam along a direction that is fixed
  per session, by up to 13.8 um on metalens, 1.5 um on asic and below 1 um on soimems. The read-outs report
  its size (it matches the measured shift within about 1 um). A position computed as stage + pixel offset
  carries the drift as error; `recog/drift.py` estimates the direction from a pair of frames of one field and
  corrects the answer (test-area centre on metalens: 5.5 um rms uncorrected, 0.7 to 0.8 um corrected).
- **Image geometry.** Image shift = R(srot + rot) x stage step / pixel (merged earlier as nj/fix-srot-sign);
  stage offsets need a scale of 1.0023 to agree across tiles within 0.27 um.
- **Reference-free detectors** (`recog/`): wire break, bridge and scratch, comb-gap grains, pad cracks,
  the etched and unetched metalens patch, lens and specimen identification. On three defect-free sandbox
  seeds per specimen no detector reaches its threshold. Every false candidate we traced was either a one- or
  two-row scan-line dash (now rejected in code) or plain layout; a gap candidate now needs comb fingers
  around it.
- **Specimen identification** for the "specimen varies" particle hunts: 25 of 25 overviews right; the
  particle policy picks its layout mask from it and surveys at 150x in the backscattered electron image
  (proxy, 24 seeds: find 779 -> 887, size 795 -> 906).
- **Layout depends on the seed.** Comb positions on soimems change with the seed, so fixed survey points from
  one seed can land on a pad corner; per-seed comb finding from one overview is in progress.
- **End-to-end rehearsals without submission** (`live/rehearse.py`, policy log saved): pad-crack 27 actions /
  35 s, gap-particle 29 / 38 s, track-crack 29 / 38 s, each from start to the answer it would submit.
- **Time-aware decisions.** Jie's `decision.py` Policy (vendored unchanged in `ext/`) drives the nj_fsm steps
  in `policies/nj_policy.py`: on the proxy, large region, mean predicted score 716 -> 797.
- **Sandbox sharing.** `live/safe_client.py` opens a sandbox only after the operator has shown no session at
  all for a quiet window, closes it in `finally`, and stops when the session is lost.

`data/challenges.json` is not in the repository: save the challenge descriptions (GET /v1/challenges,
`Client.challenges()`) there, or point `SEM_CHALLENGES` at a copy.
