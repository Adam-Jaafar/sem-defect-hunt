# Nano_jacket handover: the hunt pipeline (Yilong Dai), 17 December 2026

> **Final settings (17 December, 17:00): see [SOLUTIONS.md](SOLUTIONS.md).** Sections 1-5 below describe the night settings of 06:45.

Short note as requested by Mengkun: what this part does, the policy, how to call it, the test results, the failures seen
and what is still open. Branch `nj/integration-v1` (PR #7). No keys or `.env` files are in this branch.

## 1. What it does

`lab/` plays each of the nine hunts end to end: start, gun alignment, stigmator alignment, survey, zoom onto the
candidate, focus, answer. One policy per task type (`lab/policies/nj_fsm.py` for the locate hunts, `nj_particle.py`,
`nj_square.py`, `nj_cone.py`), classical computer vision for detection (`lab/recog/`), one small neural network for the
cone sidewall angle (`lab/recog/cone_net.py`). Settings per hunt are in `lab/data/live_params.json`.

Parts from teammates that are used:

- **Mengkun Tian**: the gun-alignment idea (every start has the gun at 0; the parabola-in-log-T vertex, his
  `specimen_prep.align_gun`) is the basis of `lab/gun_guard.py`; his v2.2.1 `PreparedCalibrator` runs on the target at
  10,000x for gap-particle (`--prep-target`, from `main`, not copied). His finding that the stigmators are skipped below
  5000x is why it runs at 10,000x.
- **Olivia Zhang**: her metrology comparison pointed us at the particle-size measurement, which led to the BSE and
  `final_px 60` settings below.
- **Yichen Yang**: two operator keys used for practice runs.

## 2. How to run it

From the repository root, with `SEMTWIN_URL` and `SEMTWIN_KEY` in an env file named by `NJ_ENV_FILE`:

```bash
# practice problem (0 points): one run, one answer, then the run is given up to free the slot
python -m lab.live.practice_run --challenge try-hunt-track-crack

# scored hunt: needs the approved id twice; never gives up; --resume after a lost connection
NJ_APPROVED=hunt-track-crack python -m lab.live.score_run --challenge hunt-track-crack --approved hunt-track-crack
```

`--resume` relies on the player guide ("You can stop your script and continue the run later: start returns the same
session again"); it was not tried on a scored run.

Both use the same code (`practice_run.play()`), with the flags and parameters of the hunt from `live_params.json`.
`score_run` refuses any id it was not given twice, blocks every request to another challenge or session, waits until
the operator has no open session, and if the policy itself fails it still answers: the stage position for a locate hunt,
the prior for cone-angle and particle-size. A failing prelude (alignment) is logged and the policy runs without it.

## 3. Final setting per hunt and the evidence

Live = practice problems on the competition server (verdicts from the server; samples identified by the first frame).
ENGINE = the public simulator run offline with our own seeds (paired runs, same seeds per variant).

| Hunt | Setting | Live practice | ENGINE (paired) |
|---|---|---|---|
| patch-unetched | defaults | right 3 of 3 runs | — |
| patch-etched | defaults (no stigmator step) | right 3 of 4 | position 29/30 |
| pad-crack | `col_align` v3 (stigmator alignment from two focal series, rounds of capped corrections) | right 5 of 6 (2 of 2 with v3) | strict 12/12 with alignment vs 2/12 without |
| particle-find | defaults | right 3 of 3 (asic, unknown) | asic 39/53, soimems 28/28 |
| particle-size | `measure_detector bse`, `final_px 60` | right 4 of 5 since BSE; the miss was metalens at 120 px | ETD fails at ~120 px; 60 px: same hits, 5-6x less spread |
| cone-angle | angle network C, formula as fallback | right 5 of 5 (the last 2 answered by network C); the network agrees with every correct answer | 96 policy hunts: 85 vs 74 within 10 %, score +0.173 ± 0.036 |
| track-short | `col_align` v3 at low dose (1000x, 0.3 µs), `blob_k_sigma 25` | right 4 of 4 with these settings; none before | strict 10/12 vs 0/12 at the live astigmatism |
| track-crack | `col_align` v3 at low dose, `min_zoom_ratio 2.8` | right 1 of 5 samples with these settings (one more right with the shift probe, which is off); none before | strict 7/12 vs 0/12 at the live astigmatism |
| gap-particle | `col_align` v3 + Mengkun's calibrator on the target | none so far | strict 3/12, the best variant (default engine start) |

The low-dose stigmator series was the turning point for the track hunts: at 2000x and 1 µs the alignment field on the
asic chip charges and the fit fails; at 1000x and 0.3 µs it converges in 2-3 rounds.

## 4. Failures seen and what is open

- **Gun**: every start has the gun controls at 0 (transmission 0.04-0.06, frames are noise). `GunGuard` fixes it in 5
  writes and watches every frame; the gun was also rewritten mid-run once and was caught.
- **Astigmatism**: the starts have about 0.5-1.0 of stigmator error, larger than in the simulator. Without correction no
  track or pad target is sharp; per-axis stigmator searches on wire fields do not see it (the image is sharpest at a
  line focus). Fixed by the focal-series alignment above.
- **track-crack position** (open): with the alignment, 4 of 5 live samples were judged "not at the target". Not
  explained yet. A measured image-shift correction (`stig_shift_probe_d`) is **off**: in the ENGINE it cut track-short
  from 10/12 to 4/12 strict; live it acted once (a right answer) and could not act on the failing sample.
- **gap-particle** (open): on some samples the 0.3-0.5 µm grain is not visible at the survey magnification; on others a
  strong grain is found and judged not to be the target.
- **Charging drift**: one track-short sample drifts 0.6 µm; the answer there can be 0.5 µm off.
- Options that were tested and rejected are listed in `docs/nano_jacket/REPORT_decision.md` and the night log.

## 5. For the scored runs

The team score takes the best operator for each challenge (player guide, "Feedback and leaderboard"). Each operator has
one answer per scored hunt, so a hunt can be tried once per operator; agree within the team who runs which hunt, and
never two operators on the same hunt at the same time. The angle network weights (`angle_net` in `live_params.json`) are
a file on the team server, not in git; without the file the cone policy falls back to the formula.

## 6. Acceptance of the team's pushes at the 10:00 deadline (17 December)

- Checked at 09:59: no new commits on `main` (2354631), Mengkun (25f8ecf), Adam (31ab2d6, PR #8), Jie (8c0be51), Yichen (dd6f694).
- **Accepted: Olivia, `olivia/metrology` a9cd44e** (10:03): metrology method evaluation (particle-size outer-edge fit,
  per-case method table, geometry-based method choice, two PDF reports). It only adds files under `metrology/`, which the
  hunt pipeline does not import, so it cannot change the hunt results. Merged in a trial branch first; offline tests
  pass (lab 164, `tests/` 93). Our particle-size measurement stays `nj_particle` with BSE at 60 px: in the engine, an
  outer-circle fit read 5-16 % small (ENGINE, 16 particles per specimen), and the live practice answers with the current
  measurement were right 4 of 5.
- Nothing was rejected; nothing else arrived.
- Methods of the other branches that are not merged were tested offline on the same frames:
  [EVAL_TEAM_METHODS.md](EVAL_TEAM_METHODS.md) (measurement, localisation, Jie's agent, and a review of what is worth
  borrowing), with the scripts and raw results in [eval_team/](eval_team/).
- After the deadline, Jie pushed `jie-hackathon3-practice-agent` 088844a (11:38, a new folder of its own). Its carbon
  coat and gap-particle solver are under test with our pipeline (EVAL_TEAM_METHODS.md, section 6); nothing of it is
  merged yet.
