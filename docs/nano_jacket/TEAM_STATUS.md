# Team status: everyone's work in one place (16 December, evening)

Collected from every branch of `Adam-Jaafar/sem-defect-hunt` (fetched 16 Dec ~20:00) and the Teams chat of 16 Dec.
Detailed notes per person: `team/mengkun.md`, `team/jie_adam.md`, `team/olivia_yichen.md`, `team/teams_chat.md`.
No scored challenge was started by us. **Where it was tested matters**: Mengkun's point in chat is that sandbox
tests differ a lot from offline data, so sandbox-tested results are marked as such below.

## 1. Who did what

| Person | Branch (latest commit) | What it is | Method / backbone | Tested where | State |
|---|---|---|---|---|---|
| Mengkun Tian | `main` (dd09ebb) | Column alignment v1 → v2 (DirectionalSplit) → v2.1 (CoarseToFine) → **v2.2 PreparedCalibrator** (Au coat when saturated, low-mag texture patch, line-focus fix); `SandboxClient` guard; `LiveAlignmentSession`; simulator UI/API inventory `report/simulator/README.md`; alignment report `report/alignment/` | Classical search on sharpness and line foci, no neural network | Sandbox: v2.1 reached focus 4/6 on cpu (provider 2/6); v2.2 probe variant 4/6 (provider 3/6). **The v2.2 default (walk + revisit) has no live run yet** | Merged in main |
| Jie Fan | `jie-hackathon3` (8c0be51, **V3.1**) | Decision agent: tells defocus, astigmatism, exposure and charging apart; frame checks; budget; charging recovery hook; uses Mengkun's calibrators and our RefFreeDetector by name | Rule-based state machine with image-quality checks | **Offline only.** Live validation pending; never used an API key. Do not use V3 (56fccda): it misreads 1024x768 frames | Open branch |
| Adam Jaafar | `feat/center-out-pipeline` (46f54d4) | CenterOutAgent: 120x overview → region of interest → center-out spiral; 100x particle screening; own focus/stig calibrator; VoidAndDefectDetector; optional Gemini check (external API, only if a key is set) | Classical CV + search strategy | Sandbox seed 7: mems particle found (20 s, 8 tiles). Practice: 2/9 solved (patch-etched, patch-unetched) with an earlier snapshot; refactored code not re-run | Open branch |
| Adam Jaafar | `main` initial, `feat/live-semtwin-and-gemini`, `feat/practice-exploration-and-fsm-benchmark` | Original DefectHuntAgent; snapshot (marked not for merging); FSM+CV vs RL benchmark (73 % vs 0 %) | FSM+CV; RL baseline | Offline twin / standalone simulator | Snapshot / offline |
| Olivia Zhang | `olivia/metrology` (superset of her other two) | `metrology/`: particle diameter, square side, gap width, crack size, tilt-corrected angles, sidewall formulas, with uncertainties; report PDF | Analytic formulas; a small U-Net never trained | Synthetic frames; practice: particle-find and film side accepted (score 0), particle-size rejected | Open branch |
| Yichen Yang | `yyang3025/jepa-unet` (19 commits) | JEPA / U-Net detectors (V3, V5, tiny CNNs) and **V8 classical per-task `detect()`**; field acquisition and calibration tools | V3/V5: small CNN (JEPA masked predictor, U-Net); V8: classical | Offline 9/9 per task; live practice: candidates on 7/9, no answers; **"bad in sandbox"** (his words) | Open branch |
| Yilong Dai (us) | `nj/integration-v1` (PR #7) | Policies for all 9 hunts (`lab/policies/nj_*`), reference-free detectors and estimators (`lab/recog/*`), RefFreeDetector adapter, engine-on-GPU harness, cone-angle hybrid search + rescue, w-based cone answer | Rule-based state machine + classical CV; Bayesian optimisation (optuna TPE) | Sandbox rehearsals of all 9 hunts; public simulator engine with known answers (96-192 seeds) | Open PR |

## 2. Same problem solved more than once

| Problem | Versions | What the data says | Proposal |
|---|---|---|---|
| Focus + stigmator | Mengkun v2.1/v2.2, Jie (uses Mengkun's), Adam's own, ours (`nj_fsm`, `nj_cone`) | Mengkun's v2.1 has sandbox data on cpu/mems at 10000x; ours has sandbox data at 150-2500x surveys and 30000x cone; v2.2 default not run live | Keep ours inside our hunt flows; use Mengkun's in Jie's agent; compare both on the same sandbox seeds before choosing one |
| Charging | Mengkun: Au coat (sandbox: removes charging on 11/11 specimens, focus moves ≤ 1 µm); ours: fresh-field focus walk at 5.5 kV, spot 5 (sandbox asic); Jie: detection + recovery hook; Adam: retry/flush | Different specimens, not compared head to head. "Au coat, then higher kV when sharpness drops" is Mengkun's recommendation, **not yet measured** | Test coat + kV on asic in the sandbox (Mengkun's point 3, open) |
| Cone sidewall angle | Ours (ring model, 30000x; w-based answer), Yichen (SE calibration), Olivia (no simulator calibration) | Ours: on the engine 82/96 unseen seeds with the w-based answer; sandbox pillars are 0° (no cone flaw requested), the engine with the flaw off gives the same 15-17 nm edge floor | Use ours |
| Particle size | Ours (/0.979-0.989), Yichen (×0.9421), Olivia (none) | Only ours is calibrated against the simulator | Use ours; Olivia's practice acceptances are the only ground truth to test it on |
| Square / film side | Ours (`square.py`), Yichen (21.18 µm), Olivia (22.77 µm, accepted in practice) | Yichen's is 7 % off Olivia's accepted value | Test ours on Olivia's 22.77 µm |
| Rotation fix | Ours (merged in main), Adam's copy | Same law | Keep main's |
| Sandbox guard | Mengkun's `SandboxClient`, ours (`lab/live/safe_client.py`), Yichen's, Olivia's live client has **none** (calls start/submit directly) | | Never run Olivia's live client without a guard |
| Score time constant | Adam 300 s; Jie and ours 900 s | Task file: 900 s | 900 s |
| Time budget | Adam's slides 1200 s | Task file: 600 s | 600 s |

## 3. Integration branch `nj/team-latest` (local, not pushed)

Built on our `nj/integration-v1`, then merged: `main` (Mengkun), `jie-hackathon3` (V3.1), `olivia/metrology`,
`feat/center-out-pipeline` (Adam). One conflict: both main and Adam added `tests/test_scan_rotation.py`; main's is
kept, Adam's is kept as `tests/test_scan_rotation_center_out.py`. **All tests pass: lab 140, tests/ 214** (network
blocked during the run).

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

## 5. Open items

1. Live validation of Jie's V3.1 (`scripts/sandbox_check_decision.py`) and of Mengkun's v2.2 default.
2. Au coat + higher kV on asic (Mengkun's point 3).
3. Choose one alignment per flow after a head-to-head on the same sandbox seeds.
4. Test our square/particle measurements against Olivia's accepted practice answers.
5. Then: Bayesian optimisation and RL on the engine, on top of the merged version.
