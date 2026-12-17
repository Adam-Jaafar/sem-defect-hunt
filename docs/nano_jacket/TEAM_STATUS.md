# Team status: everyone's work in one place (16 December, evening)

Collected from every branch of `Adam-Jaafar/sem-defect-hunt` (fetched 16 Dec ~20:00, updated ~21:00 CST with Adam's 31ab2d6 and Mengkun's d7938e4) and the Teams chat of 16 Dec.
Detailed notes per person: `team/mengkun.md`, `team/jie_adam.md`, `team/olivia_yichen.md`, `team/teams_chat.md`.
No scored challenge was started by us. **Where it was tested matters**: Mengkun's point in chat is that sandbox
tests differ a lot from offline data, so sandbox-tested results are marked as such below.

## 1. Who did what

| Person | Branch (latest commit) | What it is | Method / backbone | Tested where | State |
|---|---|---|---|---|---|
| Mengkun Tian | `main` (dd09ebb) + `mengkun/v2.2-sandbox-validation` (d7938e4, not yet in main) | Column alignment v1 → v2 (DirectionalSplit) → v2.1 (CoarseToFine) → **v2.2 PreparedCalibrator** (Au coat when saturated, low-mag texture patch, line-focus fix); `SandboxClient` guard; `LiveAlignmentSession`; simulator UI/API inventory `report/simulator/README.md`; alignment report `report/alignment/` | Classical search on sharpness and line foci, no neural network | Sandbox, 10000x, far starts, 4 specimens: **v2.2 as shipped (walk + revisit) 19/21 against 7/21 for the provider**, median focus error 2.3 µm, stigmator 0.032, line-focus starts 7/8 (`docs/alignment/v2_2_improvement_report.md`). Practice problems started but never submitted: gap-particle aligned, cone-angle still fails. Handover: `report/handover/README.md` | dd09ebb in main; d7938e4 on his branch |
| Jie Fan | `jie-hackathon3` (8c0be51, **V3.1**) | Decision agent: tells defocus, astigmatism, exposure and charging apart; frame checks; budget; charging recovery hook; uses Mengkun's calibrators and our RefFreeDetector by name | Rule-based state machine with image-quality checks | **Offline only.** Live validation pending; never used an API key. Do not use V3 (56fccda): it misreads 1024x768 frames | Open branch |
| Adam Jaafar | `feat/center-out-pipeline` (31ab2d6) | CenterOutAgent: 120x overview → region of interest → center-out spiral; 100x particle screening; own focus/stig calibrator; VoidAndDefectDetector; optional Gemini check (external API, only if a key is set). 2e6d152: search 2.3x faster (ROI pruning, overview-pixel mapping), `RetryingSession` settle frames, `scripts/benchmark_sandbox_search.py`, PDF `SEM_Search_Optimization_Report.pdf`; 31ab2d6 merges main into his branch | Classical CV + search strategy | Sandbox seed 7: mems particle found (20 s, 8 tiles). Practice: 2/9 solved (patch-etched, patch-unetched) with an earlier snapshot; refactored code not re-run | Open branch |
| Adam Jaafar | `main` initial, `feat/live-semtwin-and-gemini`, `feat/practice-exploration-and-fsm-benchmark` | Original DefectHuntAgent; snapshot (marked not for merging); FSM+CV vs RL benchmark (73 % vs 0 %) | FSM+CV; RL baseline | Offline twin / standalone simulator | Snapshot / offline |
| Olivia Zhang | `olivia/metrology` (superset of her other two) | `metrology/`: particle diameter, square side, gap width, crack size, tilt-corrected angles, sidewall formulas, with uncertainties; report PDF | Analytic formulas; a small U-Net never trained | Synthetic frames; practice: particle-find and film side accepted (score 0), particle-size rejected | Open branch |
| Yichen Yang | `yyang3025/jepa-unet` (19 commits) | JEPA / U-Net detectors (V3, V5, tiny CNNs) and **V8 classical per-task `detect()`**; field acquisition and calibration tools | V3/V5: small CNN (JEPA masked predictor, U-Net); V8: classical | Offline 9/9 per task; live practice: candidates on 7/9, no answers; **"bad in sandbox"** (his words) | Open branch |
| Yilong Dai (us) | `nj/integration-v1` (PR #7) | Policies for all 9 hunts (`lab/policies/nj_*`), reference-free detectors and estimators (`lab/recog/*`), RefFreeDetector adapter, engine-on-GPU harness, cone-angle hybrid search + rescue, w-based cone answer | Rule-based state machine + classical CV; Bayesian optimisation (optuna TPE) | Sandbox rehearsals of all 9 hunts; public simulator engine with known answers (96-192 seeds) | Open PR |

## 2. Same problem solved more than once

| Problem | Versions | What the data says | Proposal |
|---|---|---|---|
| Focus + stigmator | Mengkun v2.1/v2.2, Jie (uses Mengkun's), Adam's own, ours (`nj_fsm`, `nj_cone`) | Mengkun's v2.1 has sandbox data on cpu/mems at 10000x; ours has sandbox data at 150-2500x surveys and 30000x cone; v2.2 default validated live (19/21, clean far starts at 10000x) | Keep ours inside our hunt flows; use Mengkun's in Jie's agent; compare both on the same sandbox seeds before choosing one |
| Charging | Mengkun: Au coat (sandbox: removes charging on 11/11 specimens, focus moves ≤ 1 µm); ours: fresh-field focus walk at 5.5 kV, spot 5 (sandbox asic); Jie: detection + recovery hook; Adam: retry/flush | Different specimens, not compared head to head. "Au coat, then higher kV when sharpness drops" is Mengkun's recommendation, **not yet measured** | Test coat + kV on asic in the sandbox (Mengkun's point 3, open) |
| Cone sidewall angle | Ours (ring model, 30000x; w-based answer), Yichen (SE calibration), Olivia (no simulator calibration) | Ours: on the engine 82/96 unseen seeds with the w-based answer; sandbox pillars are 0° (no cone flaw requested), the engine with the flaw off gives the same 15-17 nm edge floor | Use ours |
| Particle size | Ours (/0.979-0.989), Yichen (/0.9421, `benchmarks/nine_tasks/readout.py`), Olivia (none) | Only ours is calibrated against the simulator | Use ours; Olivia's practice acceptances are the only ground truth to test it on |
| Square / film side | Ours (`square.py`), Yichen (21.18 µm), Olivia (22.77 µm, accepted in practice) | Yichen's is 7 % off Olivia's accepted value | Test ours on Olivia's 22.77 µm |
| Rotation fix | Ours (merged in main), Adam's copy | Same law | Keep main's |
| Sandbox guard | Mengkun's `SandboxClient`, ours (`lab/live/safe_client.py`), Yichen's, Olivia's live client has **none** (calls start/submit directly) | | Never run Olivia's live client without a guard |
| Score time constant | Adam 300 s (`kinematics.py` default_score); Mengkun's comment in `specimen_prep.py` also 300 s; Jie and ours 900 s | Task file: 900 s | 900 s |
| Time budget | Adam's slides 1200 s (that is the **practice** budget: try-hunt-* have 1200 s wall, 420 actions, 3 attempts) | Scored hunt-* in the task file: 600 s, 150 actions, 1 attempt, t_ref 900 s. Time is wall time: idle time between requests counts, and the first write after the budget ends the run (409 budget-time) | 600 s / 150 for scored runs; do not pause to analyse during a run |

## 2b. When the parts are combined: where 1 + 1 < 2

Merging the code (section 3) only puts the files side by side. The risk is in the wiring: two parts that each work alone
can weaken each other when they act on the same thing. Measured cases first, then the places to watch.

**Measured (offline, Jie's WireScene, §6 of REPORT_decision.md):**

| Combination | Alone | Together | Why |
|---|---|---|---|
| Jie's V3 + Mengkun's v2.2 calibrator, mild astigmatism | v2.2 validated in the sandbox; V3 confirms 9/9 with perfect alignment | **0 / 9 confirmed** | V3 ran v2.2 at the search magnification (4500x); v2.2 skips its stigmator stage below 5000x but reports "ready". Integration gap fixed in V3.1 (5000x entry). Part of the 0/9 is a WireScene artefact: the scene uses the old astigmatism law (θ = +φ/2, 400 µm per unit), so aligned at 5000x v2.2 still confirms only 1/9 (6-7/9 with WireScene's own law). Not re-measured with V3.1 |
| Jie's V3 verification + our RefFreeDetector, strong astigmatism (measured with V3; V3.1 has the same 0.18 µm limit) | RefFreeDetector finds the target 9/9 | **0 / 9 confirmed** | V3 confirms only below 0.18 µm blur (`max_blur_um`); no calibrator gets there. Safer (no wrong answers) but the hunt ends without an answer |

**To watch when wiring (not measured):**

| Shared job | Parts that do it | Possible harm | Rule proposed |
|---|---|---|---|
| Charging | Mengkun's `charging_guard` (coat, low vacuum), Jie's recovery hook, our fresh-field focus walk at 5.5 kV spot 5, Adam's retry/flush | Two handlers react to the same frame: double coating or kV changes; our detector thresholds were set on uncoated frames at 5.5 kV | One handler per pipeline. Jie already requires `coat="never"` in the calibrator for this reason |
| Frames after a setting change | Adam's `RetryingSession` (CenterOutAgent passes 1.5 frames + 0.25 s), Jie's extra frame after a detector change (skipped when the charging procedure sets `settles=True`, as his `charging_recovery` does), Mengkun's `LiveAlignmentSession` (`settle_frames=1.0` after scan changes) | Frames thrown away twice: more actions and time, the score falls with time | One settle rule |
| Session and budget wrappers | Mengkun's `LiveAlignmentSession`, Adam's `RetryingSession`, our `safe_client` | Retries counted twice or not at all against the 150 actions | One wrapper that counts every write |
| Alignment | Mengkun v2.2, Adam's calibrator, ours inside `nj_*` | Calling two in a row undoes the first; each spends 25-45 frames | One calibrator per pipeline, run once (astigmatism is a column property) |
| Search → detector | Adam's center-out (120x overview, 250x), our per-hunt surveys (150x-2500x) | Detector thresholds are set per magnification; a different survey magnification shifts them | Use a detector only at the magnification it was tuned at, or re-tune |
| Measurements | Particle size: ours /0.979-0.989, Yichen /0.9421, Olivia none | Both corrections enlarge the size; stacked they enlarge it by about 8 % | One measurement function per quantity |
| Time weight | Adam 300 s, ours and Jie 900 s | Different trade-offs of accuracy against time | 900 s (task file) |

**What this means for the final runs:** pick **one complete pipeline per hunt**, not a stack of parts: either our
self-contained `nj_*` policy (sandbox-rehearsed end to end on all 9 hunts) or Jie's agent with exactly one calibrator,
one detector and one charging handler, once it has been run end to end in the sandbox. Choose per hunt on sandbox evidence.

## 3. Integration branch `nj/team-latest` (local, not pushed)

Built on our `nj/integration-v1`, then merged: `main` (Mengkun), `jie-hackathon3` (V3.1), `olivia/metrology`,
`feat/center-out-pipeline` (Adam, 46f54d4, then 31ab2d6), `mengkun/v2.2-sandbox-validation` (d7938e4). One conflict: both main and Adam added `tests/test_scan_rotation.py`; main's is
kept, Adam's is kept as `tests/test_scan_rotation_center_out.py`. **All tests pass: lab 140, tests/ 225** (network
blocked during the run, no keys). Mengkun's d7938e4 adds code for practice problems (`practice.py`, `scripts/practice_image_test.py`); we never run it.

Left out on purpose: `yyang3025/jepa-unet` (conflicts in `agent.py` with main, ours and Olivia's; same package name as
main, so one shadows the other; sandbox performance poor by his own account), `feat/live-semtwin-and-gemini`
(marked not for merging), `feat/practice-exploration-and-fsm-benchmark` (conflicts with main in `agent.py`;
offline twin only).

## 4. Our results of 16 December evening (all new options off by default)

- **Cone-angle answer from the edge width** (`answer_w_coef`): on the public simulator engine, fitted on 93 seeds,
  **82 of 96 unseen seeds right against 65 of 96** for the ring-model median.
- **Sandbox pillars are 0°**: our sandbox sessions request no flaw, and the engine with the cone flaw off shows the
  same 15-17 nm edge floor and 2-3° readings as the sandbox. So sandbox cone readings cannot test the angle, and the
  engine is the only place with known answers.
- **Hybrid search + rescue in the sandbox** (seeds 202, 101, 23, no submit): 56, 54 and 112 actions against 69, 60, 65
  with full scans. On seed 23 the first pass ended blurred (w 155 nm); **rescue fired on the server** (98 actions and
  427 s left) and the second pass reached w 14.9 nm.
- **Engine, 96 seeds:** hybrid + rescue 70 against 67 correct for full scans, 4 fewer actions, not significant.
- Bayesian optimisation and RL on the engine were **stopped** until the team version above is confirmed as latest.

## 4b. Run rules measured by Mengkun (handover §2.6, `report/practice/README.md`)

- Each operator has **2 session slots**, shared by sandbox and challenge runs; with two practice runs open, a sandbox cannot start. Keep one slot free.
- Do not run a sandbox during a scored run on the same operator: requests slow from about 0.5 s to 1.7 s.
- His cone-angle practice re-test run was left open (`report/practice/README.md`); on a shared operator it may hold a slot.
- Known v2.2 limits (open): it can report "ready" on frames with charging stripes (handover §4.13, practice item 10); on cone-angle, where coating is locked, 60 Pa low vacuum does not remove the stripes (19-29 % of rows stay striped). The 19/21 above is for clean far starts in the sandbox.
- Other advice: keep aperture alignment off (`PreparedCalibrator(aperture=True)` is unvalidated); on coated dark specimens use a larger spot, or BSE at 20 kV or more; refocus after moving more than 50 µm on a tilted stage; 6 of the practice problems are still untested.

## 5. Open items

1. Live validation of Jie's V3.1 (`scripts/sandbox_check_decision.py`). (Mengkun's v2.2 default is now validated live: 19/21.)
2. Au coat + higher kV on asic (Mengkun's point 3).
3. Choose one alignment per flow after a head-to-head on the same sandbox seeds.
4. Test our square/particle measurements against Olivia's accepted practice answers.
5. Then: Bayesian optimisation and RL on the engine, on top of the merged version.
