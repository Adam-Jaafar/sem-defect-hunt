# Jie Fan and Adam Jaafar: what is on their branches (read-only review, 2026-12-16)

Clone: `/tmp/claude-1000/s/047627610636/scratchpad/push/repo` (Adam-Jaafar/sem-defect-hunt). All facts come from `git show` / `git log` / `git merge-tree`. No code was run against any server.

Branch bases:
- `origin/jie-hackathon3`: base 7109997 (main before Mengkun's v2.2 merge dd09ebb).
- `origin/nj/integration-v1`: base 7109997.
- `origin/feat/center-out-pipeline`: base 9c8d839 (Adam's initial commit). It is NOT rebased on main, so it lacks the srot fix b3897a4 and all of Mengkun's alignment work.
- `origin/feat/live-semtwin-and-gemini`: base b3897a4.
- `origin/feat/practice-exploration-and-fsm-benchmark`: base 9c8d839.

---

## A. Jie Fan: `origin/jie-hackathon3` (V1 ea08752 -> V2 af56f8a -> V2.1 cd3f92d -> V3 56fccda -> V3.1 8c0be51)

### A1. What was built
New files only. No shared file changed (`git diff origin/main...origin/jie-hackathon3` shows 19 added files, 0 deletions).
- `src/sem_defect_hunt/decision.py`: `Policy`. Pure decision rules, standard library only:
  - exactly one target, so candidate probabilities sum to 1;
  - each step is chosen for the largest gain in probability per second;
  - stop when the next step costs more than it can gain, using `t_ref = 900 s`;
  - 3 or more aligned hits on one line count as a pattern edge, not a defect.
  - This file has not changed since V2 (empty diff af56f8a..8c0be51).
- `src/sem_defect_hunt/decision_agent.py` (1061 lines): `DecisionAgent.find(session, tiles, search_mag, zoom_range, brief)`. It runs the Policy with any calibrator and detector and **never submits**. Status values: `verified`, `uncertain`, `rejected`, `not_found`, `unresolved` and `budget_exhausted`; only `verified` sets `ready`.
  - Optics diagnosis: 6 small frames at `align_at` give sharp / defocus / astigmatism / exposure / changed / charging / no_signal. The sharp threshold is `max_blur_um = 0.18`.
  - `local_check`: refocuses at the target before it verifies.
  - Charging: `charging_recovery()` and `recovery_for(challenge)` wrap `specimen_prep.charging_guard` (Mengkun). Order: BSE, 5 kV, spot 5; then coat or low vacuum; then BSE, 20 kV, 30 kV.
  - `BudgetedSession` counts actions. It keeps 10 actions and 20 s in reserve and always keeps 1 action for the answer.
- `src/sem_defect_hunt/decision_checks.py`: evidence checks for each frame: charged, exposed, frozen, wrong stage or settings, drift, no edges, softer than beside it. Also `BLUR_PER_UM`, `charge_drift_um`, and the 2x2 block reduction of 1024x768 frames.
- `src/sem_defect_hunt/decision_profiles.py`: `plan_for(brief, detectors)`. Brief keywords map to a task. For each task it sets search_mag, zoom_range, the confirm and typical scores for each detector class, and the tolerance. `ALIGN_MAG` = Column 2000x, DirectionalSplit 9000x, Prepared and CoarseToFine 5000x; V3.1 added the last two.
- Scripts:
  - `scripts/decision_scene.py`: offline stand-in microscope (WireScene, TaskScene, ServerScene).
  - `scripts/compare_versions.py`, `scripts/benchmark_decision_agent.py`, `scripts/benchmark_decision.py`, `scripts/check_diagnosis.py`, `scripts/compare_calibrators.py`.
  - `scripts/sandbox_check_decision.py`: live sandbox check, unscored. It uses `SandboxClient`, opens 1 session and exits if one is already open.
- Tests: `tests/test_decision.py` (19 tests) and `tests/test_decision_agent.py` (105). The commit message says "188 tests pass together with main".
- Docs: `docs/decision/README.md`, `docs/decision/compare_versions.txt` (V1/V2/V2.1), `compare_versions_v3.txt`, `compare_versions_v3.1.txt`, `benchmark.txt` and `benchmark_agent.txt`.

### A2. Where it was tested: V3.1 is OFFLINE ONLY
The README header says: "V3.1. Tested offline only. Live validation in the sandbox is pending. V3 (56fccda) must not be used on the server" (V3 misread the 2x2-block reduced frames). V3.1 is the following, all offline:

**Simulated benchmarks** (scripts/decision_scene.py, simulated seconds):
- **V2.1, 108 runs** (commit message): 77.8 % correct verified, against 74.1 % for V1 and 66.7 % for V2. 0 wrong, 0 blurred confirmations, 28 actions on average.
- **V3 and V3.1 on HARD** (seeds 31000, 81 runs with a defect): 61/81 verified and right, 0 wrong, 27/27 no-defect runs not verified. Mean 37 actions (max 69) and 17 s (max 25). V3.1 matches V3 exactly.
- **Strong astigmatism**: 0/9 with ColumnCalibrator, 0/9 with DirectionalSplitCalibrator, 9/9 only with "perfect alignment".
- **V3.1 ServerScene** (stig 150 um/unit, start 300-500 um out of focus, seeds from 52000, 24 runs with a defect per line):

  | stig error | ColumnCalibrator | PreparedCalibrator |
  |---|---|---|
  | 0.15 | 24/24 | 24/24 |
  | 0.30 | 24/24 | 14/24 |
  | 0.45 | 16/24 | 16/24 |

  0 wrong in every line. Jie notes that the live tests of Mengkun's alignment package rank the calibrators the other way round.

**Saved server frames, re-read from disk** (no new live session):
- 2 focus series from 15 Dec (2000x, 512x384, 25 frames each) confirm the 2x2 block replication.
- Sandbox series: 37/38 accepted, median focus error 3-5 um, worst 44 um.
- Track-crack series: 11/18 accepted, median focus error 5-7 um.
- Charging detector: 3/3 useless frames flagged and 0/18 false flags, on 21 sandbox frames.
- The recovery path, the stigmator check, the 5000x work and whole hunts are simulation only.

**Not tried on the server:**
- `sandbox_check_decision.py` (pending).
- `charging_recovery` order ("which of these helps is not known yet").
- The `max_blur_um = 0.18` limit and the `stig_tol` stigmator scale.
- The stigX-axis assumption under scan rotation.
- Fresh-field `local_step` / `align_step`.
- Use with PreparedCalibrator and LiveAlignmentSession.

**Practice runs:** one line only: "The policy ran inside a separate practice script. Correct: patch-etched, patch-unetched, pad-crack." That script is not in the repo, and no numbers are given.

### A3. Strengths and known limits
**Strengths:**
- Strict evidence rules: 0 wrong verified answers in every offline table.
- Runs with any calibrator and detector, and never submits.
- Budget-aware, and respects locked controls.
- Clear status semantics; covers charging drift (the 8.7 um metalens drift case).

**Limits (from the README "State" section):**
- Locate tasks only. Particle-size, patch-unetched and cone-angle are not supported, because `plan.answer == "measure"` never verifies.
- No calibrator removes the strong astigmatism seen in track-crack, so nothing gets verified there.
- `DefectDetector` cannot verify pad-crack, and returns about 800 px frame-centre hits on real track-crack frames.
- Strong charging is unsolved: with the chip charging of nj/integration-v1 (5.5 kV, spot 5) the result is nearly always `unresolved`, and with weak charging 4 of 24 runs end `rejected`.
- All thresholds were read off simple drawings.

### A4. Dependencies
- **Hard imports from main**:
  - eager: `.agent._image_rotation`, `.alignment.ColumnCalibrator`, `.detector.DefectDetector`, `.kinematics`;
  - lazy: `.live_adapter.LiveAlignmentSession`, `.specimen_prep` (charging_guard, coat, expose, low_vacuum), `.prepared_alignment.PreparedCalibrator`.
  - The lazy modules exist only on main at dd09ebb, not on Jie's base 7109997, so the branch needs main merged in. That merge is clean (see section D).
- **Soft dependency on Adam:** `VoidAndDefectDetector` and `CenterROICalibrator` (feat/center-out-pipeline). They are named in `decision_profiles.TASKS` and in the benchmark scripts. In `benchmark_agent.txt` they were skipped because they are absent from the branch; for V2.1 they were "copied from feat/center-out-pipeline for these runs" and were not committed.
- **Soft dependency on us:** `RefFreeDetector` (origin/nj/integration-v1 `src/sem_defect_hunt/reffree_detector.py`). `REF_FREE = (8.0, 12.0)` for 5 tasks; patch-etched is not trusted. `scripts/compare_versions.py reffree` imports it.

---

## B. Adam Jaafar

### B1. origin/main initial prototype (9c8d839)
**What:** `src/sem_defect_hunt/`:
- `agent.py`: `DefectHuntAgent` + `HuntConfig`, a 4-stage FSM:
  1. pre-check and align;
  2. spiral scan;
  3. top-K high-mag check;
  4. centre and submit.
  - Magnification sequence: coarse_mag, then 2000x, then 4200x verify, with at least 15 px span.
- `alignment.py`: `ColumnCalibrator`. p1-p99 stretch, golden-section focus on Tenengrad + FFT, sequential stigX / stigY, WD guard of 3.05 mm.
- `explorer.py`: `CoarseExplorer` spiral.
- `detector.py`: `DefectDetector`. Autocorrelation pitch plus periodic shift residual.
- `kinematics.py`: hfw = 0.127/mag; `default_score` with `t_ref_s = 300`.
- `metrics.py`.
- Entry point: `scripts/run_offline_poc.py`.

**Tested:** offline only, on 7 PNGs in `data/samples/`. Numbers:
- Resist break found at 19.4x peak SNR.
- Tenengrad x2.56 between misaligned and aligned CPU frames.
- 12 unit tests.

**Later fixes:** the rotation fix b3897a4 (ours) changed `agent.py`. Mengkun later moved v2 alignment out into `directional_alignment.py` and `provider_baseline.py` (c3df92c), so `alignment.py` is back to Adam's version.

### B2. origin/feat/center-out-pipeline (a22de04, a05341c, 4a17c61, 46f54d4)
**What:** "Option B" refactor of the snapshot branch into new files. 36 added files, no shared file changed.
- `center_out_agent.py`: `CenterOutAgent(DefectHuntAgent)` + `CenterOutConfig`:
  - coarse 450x, mid 2000x, verify 4200x, max 49 tiles;
  - `choose_search_profile` picks the profile from brief keywords;
  - Stage 0 geometry reset: focus = stage WD; stig, beam shift, srot, rot and tilt set to 0; `fastMove=False`;
  - `_run_cone_angle_task` and `run_locate_or_measure`.
- `center_out_search.py`:
  - `discover_roi_waypoints`: 120x local-std ROI;
  - `discover_loose_particle_waypoints`: 100x two-frame screen;
  - `CenterOutExplorer`;
  - `image_rotation` and `pixel_to_stage_delta_rotated`, a **copy of the b3897a4 srot fix**.
- `center_roi_alignment.py`: `CenterROICalibrator(ColumnCalibrator)`. Quadratic-peak ROI focus plus directional stigmators.
- `detection_void.py`: `VoidAndDefectDetector(DefectDetector)`. Detects dark bare-Si voids, bright unetched film, pad cracks with line scoring, and 1D/2D periodic anomalies.
- `metrology.py`: `measure_feature`. FWHM widths and sub-pixel square side.
- `line_operators.py`: `AnalyticLineBank`, a 32-kernel steerable filter. **Needs torch.**
- `session_utils.py`:
  - `RetryingSession`: 503 retry; flushes the post-set frame with wait(2*frameTime + 0.35) + image(); caches readouts after the 404 that follows a submit;
  - `ensure_uncharged` and `compatible_detector`.
- `vlm_gemini.py`: `GeminiSEMVerifier`, gemini-2.5-flash. It is instantiated by default in CenterOutAgent. It calls an external API when `GEMINI_API_KEY` or `GOOGLE_API_KEY` is set, and falls back to CV otherwise.
- Entry point: `scripts/run_center_out_pipeline.py`:
  - `--mode sandbox` (default) or `--mode practice`;
  - `assert_is_practice` allows only `try-hunt-*`;
  - `SafeSubmitSession` submits only with `--allow-submit`.
- Docs:
  - `docs/search_strategy/SEM_Search_Strategy_Slides.pptx`, built by `scripts/build_search_strategy_slides.py`, with figures and previews;
  - `docs/practice/try-hunt-patch-etched.md`.
- Tests: 31 test functions in 8 files.

**Tested (numbers from the slide builder and the practice note):**
- **Sandbox, mems seed 7:** particle found and centred at (+43.18, +543.24) um, 4200x ETD. 8 tiles, sim_t 20.35 s (wall 28.67 s), SNR 9.33 (252 px).
- **Sandbox, metalens seed 7:** centred at (-27.51, +22.31) um, 900x, 2 tiles, sim_t 22.20 s. No defect in this seed (a clean check only). High-kV charging stripes were seen.
- **Practice scoreboard "2/9 solved"** (from `c.scores()`):
  - `try-hunt-patch-etched`: solved twice, back to back, on fresh seeds. sim_t 16.4 s, wall 16.03 s, 2 tiles, 900x, stage (+28.54, -49.23) um.
  - `try-hunt-patch-unetched`: solved on attempt 1. sim_t 17.55 s, measured 50.08 um, 2 tiles, 900x.
  - The other 7 are open: particle-find, particle-size, pad-crack, cone-angle, track-crack, track-short and gap-particle.
- The practice note credits the solve to commit `0a81f7d`. That commit is on `feat/live-semtwin-and-gemini`, not on center-out. No re-run of the refactored center-out code is recorded.

**Strengths:**
- Practice-proven for the 2 metalens tasks, including measurement (patch-unetched side).
- Fast: about 16-18 s and 2 tiles.
- Useful simulator findings: one-frame lag after set(), `fastMove=True` locking 8x8 block frames, 1024x768 at 1.5 us beating 512x384 at 0.5 us for noise, and 404 on readouts after submit.

**Limits:**
- 7/9 untested on the server.
- Not rebased on main (base 9c8d839), so it ignores the Mengkun calibrators and `LiveAlignmentSession` budget counting.
- Heuristics are tuned by hand per specimen.
- The slides state a "1,200 s budget", but the task limit is 600 s and 150 actions.
- The 4.4 MB pptx and figure PNGs are committed.

### B3. origin/feat/live-semtwin-and-gemini: snapshot, README says "not for merging"
- Commits 4a3ba65..a5fb402: the working copy Adam ran live.
  - It rewrites the shared `agent.py` (+831 lines), `detector.py` (+576) and `alignment.py`. It merges b3897a4.
  - Adds `offline_env.py`, `scripts/run_practice_live.py` (practice-only guard) and `scripts/benchmark_rl_vs_fsm.py`.
- The patch-etched and patch-unetched practice solves come from this code (0a81f7d).
- center-out-pipeline is its clean re-packaging. The two share `line_operators.py`, `metrology.py`, `session_utils.py`, `vlm_gemini.py` and their tests.

### B4. origin/feat/practice-exploration-and-fsm-benchmark (0075abc)
- **Specimen survey:** all 12 specimens were explored in the **standalone browser simulator**, not the server sandbox, because there was no API key yet. 17 captures are in `data/samples/`.
- **Charging findings:**
  - dielectric at 15 kV: 34.4 % saturation and 27.4 um drift; 1.5 kV gives 3.4 %;
  - optics at 5 kV ETD: 73.4 % white; low vacuum + LVD gives 0 %.
- **Code:** `AnalyticLineBank` (`line_operators.py`) and `offline_env.py` (`OfflinePracticeSession`, an offline physics twin with score `1000*q*exp(-t/300) - 50*alarms - 100*(attempt-1)`).
- **Benchmark:** `scripts/benchmark_rl_vs_fsm.py` on offline_env.

  | Agent | Training | Success | Mean score | Mean time |
  |---|---|---|---|---|
  | FSM+CV | zero-shot | **73.3 % (11/15)** | 614.1 | 43 s |
  | PyTorch actor-critic RL, sparse reward | 150 episodes (2852 frames) | **0 %** | | |
  | PyTorch actor-critic RL, dense reward | 150 episodes (2721 frames) | **0 %** | | |

  FSM+CV by archetype: 100 % on periodic gratings, 80 % on particles, 40 % on the CPU grid.
- **Report:** `docs/SEM_Defect_Hunt_Technical_Report.docx` (Word). It recommends FSM + CV + selective VLM on the top-3 crops.
- **All numbers are offline, on Adam's own twin.**
- **Status:** `agent.py`, `alignment.py` and `detector.py` were edited, and the branch conflicts with main in `agent.py` (see section D).

---

## C. Integration points

| From | Uses | Where |
|---|---|---|
| Jie `DecisionAgent` | Mengkun's calibrators: ColumnCalibrator, DirectionalSplit, CoarseToFine, PreparedCalibrator (`coat="never"`), LiveAlignmentSession, specimen_prep.charging_guard | `decision_agent.py` (lazy imports), `decision_profiles.ALIGN_MAG` |
| Jie `DecisionAgent` | Adam's `DefectDetector` (main), `VoidAndDefectDetector` and `CenterROICalibrator` (center-out, by class name) | `decision_profiles.TASKS`, `scripts/benchmark_decision_agent.py` |
| Jie `DecisionAgent` | our `RefFreeDetector(task_id)` (nj/integration-v1) | `decision_profiles.REF_FREE`; `plan_for` matches `task_id.endswith(task)` |
| Jie `DecisionAgent` | main `agent._image_rotation` (our b3897a4) | `decision_agent.py` line 29 |
| ours (nj/integration-v1) | Jie `decision.py` V2 Policy, vendored unchanged | `lab/ext/jie_decision.py`; still identical to V3.1's `decision.py` |
| ours | Jie `DecisionAgent` + `decision_scene` | `scripts/bench_jie_reffree.py`, `scripts/bench_team_v3.py` (both need jie-hackathon3 merged in) |
| ours | Adam `DefectHuntAgent` (run unchanged, phase-tagged) | `lab/policies/adam_fsm.py`; also `lab/envs/proxy.py` ("Adam's three texture archetypes") |
| ours `RefFreeDetector` | the `DefectDetector.detect(frame, mag=, srot_rad=)` interface; `lab.recog.api.find_target` | `src/sem_defect_hunt/reffree_detector.py`; `lab/` must be importable from the repository root |
| Adam `CenterOutAgent` | `DefectHuntAgent`, `ColumnCalibrator`, `DefectDetector` and `CoarseExplorer` from the 9c8d839 versions | `center_out_agent.py` |

---

## D. Overlaps and conflicts

### Textual (`git merge-tree --write-tree A B`, git 2.53, base chosen by git)

| Pair | Base | Result |
|---|---|---|
| nj/integration-v1 x jie-hackathon3 | 7109997 | **clean** |
| nj/integration-v1 x feat/center-out-pipeline | 9c8d839 | **CONFLICT (add/add) `tests/test_scan_rotation.py`** |
| jie-hackathon3 x feat/center-out-pipeline | 9c8d839 | **CONFLICT (add/add) `tests/test_scan_rotation.py`** |
| main x jie-hackathon3 | | clean |
| main x nj/integration-v1 | | clean |
| main x feat/center-out-pipeline | | CONFLICT (add/add) `tests/test_scan_rotation.py` |
| main x feat/live-semtwin-and-gemini | | clean, but it is a snapshot that rewrites shared files |
| main x feat/practice-exploration-and-fsm-benchmark | | CONFLICT (content) `src/sem_defect_hunt/agent.py` (vs. b3897a4) |
| center-out x live-semtwin | | CONFLICTS in `src/sem_defect_hunt/metrology.py`, `tests/test_metrology_and_vlm.py` and `tests/test_scan_rotation.py` (add/add) |

- **Changed-file overlap:** the sets changed relative to main by nj/integration-v1, jie-hackathon3 and center-out are pairwise disjoint. The only conflict among the three is the `test_scan_rotation.py` add/add. main's version (from b3897a4) tests `agent._image_rotation` + `kinematics.pixel_to_stage_delta`; Adam's version tests his copies `center_out_search.image_rotation` + `pixel_to_stage_delta_rotated` with the same numbers. To resolve it, keep both test sets, or point Adam's code at main's functions.

### Same problem solved more than once
1. **Image rotation and centring:**
   - main b3897a4 (ours): `agent._image_rotation` and `kinematics.pixel_to_stage_delta`;
   - Adam: a verbatim-logic copy in `center_out_search.py`;
   - Jie imports main's version. Two copies to keep in sync.
2. **Focus and stigmation:**
   - Adam: `CenterROICalibrator` (center-out) and the snapshot `alignment.py`;
   - Mengkun: Column, DirectionalSplit, CoarseToFine and PreparedCalibrator (main);
   - Jie: her own optics diagnosis + `local_check` (decision_agent);
   - ours: lab `nj_fsm` focus brackets, `nj_cone` stig_once / adaptive_fine.
3. **Charging:**
   - Adam: `session_utils.ensure_uncharged`, plus the HV and low-vacuum table in the report;
   - Jie: `charging_recovery` / `recovery_for` + `decision_checks.charged`, `charge_drift_um`;
   - Mengkun: `specimen_prep.charging_guard`;
   - ours: `lab/recog/drift.py`, `drift_correct`, `hunt_spot` 5.5 kV / spot 5 in `lab/policies/nj_fsm.py`.
4. **Stale frames after set():**
   - Adam: `RetryingSession` flush, wait 2*frameTime + 0.35;
   - Jie: drops the first frame after a detector change, plus a "frozen" check;
   - Mengkun: `scripts/sandbox_mag_freshness.py` on main.
5. **Detectors for the same tasks:**
   - pad-crack, patch-etched, patch-unetched: Adam `VoidAndDefectDetector` vs our `lab/recog/pad.py`, `square.py` (via RefFreeDetector);
   - particle: Adam 100x screen vs our `lab/recog/particle.py`;
   - Jie's profiles pick between them by class name.
6. **Metrology:**
   - Adam: `metrology.measure_feature` (square side 50.08 um in practice) and `_run_cone_angle_task`;
   - ours: `lab/policies/nj_square.py`, `particle_size.py`, `nj_cone.py` + `lab/recog/cone.py`.
7. **Brief to task routing:**
   - Adam: `choose_search_profile`, keywords;
   - Jie: `decision_profiles.TASKS` words;
   - ours: `lab/tasks.py`, which reads the challenge JSON.
8. **Practice and sandbox safety guards:**
   - Adam: `assert_is_practice` + `SafeSubmitSession`;
   - Mengkun: `sandbox.SandboxClient`;
   - ours: `lab/live/safe_client.py`;
   - Jie: exits if a session is already open.

### Different constants for the same quantity

| Quantity | Adam | Jie | Ours |
|---|---|---|---|
| Score time constant | `kinematics.default_score t_ref_s = 300`; `offline_env exp(-t/300)` (shared kinematics; the report states it as the competition formula) | `decision.py t_ref = 900` | `nj_fsm` "exp(-t/900)"; vendored Jie Policy 900 |
| Time budget | slides: "1,200 s budget" | `seconds = 600`, `actions = 150` | |
| Tolerances | report: "typical +/-4 um" | `decision_profiles` hard-codes track 0.6 um, gap-particle 0.45 um, pad-crack 1.5 um, particle-find 2 um, patch-etched 3 um | `lab/tasks.py` reads them from `answer_format.tolerance` (`data/challenges.json`, not in the repo) |
| track-crack magnification | search 750x+, verify 6000x | search 4500x, zoom 5000-8000x | |
| particle-find magnification | 100x screen, verify 2400x | search 1000x, zoom 1500-4000x | |
| RefFreeDetector thresholds | | `REF_FREE = (8, 12)` (consistent with ours) | `DECISION_SNR = {8, 12}` |

- **RefFreeDetector task lists differ.** `reffree_detector.TASKS` includes `hunt-patch-etched`; Jie deliberately leaves patch-etched untrusted. `RefFreeDetector` raises `ValueError` for `try-hunt-*` ids, so practice runs need `detector_for_task` or a mapping of ids.
- **Stale claim in our docs.** `docs/integration/README.md` on nj/integration-v1 still reports "RefFreeDetector 9/9 verified under strong astigmatism", with V2. Jie's V3.1 README says the true blur in those runs was 0.34-0.56 um and now returns them as `uncertain`. `docs/nano_jacket/REPORT_decision.md` section 6 already has the V3 update; the integration README does not.
- **v2.2 alignment magnification.** Our REPORT noted that v2.2 runs below 5000x under Jie's V3, which gives 0/9 on WireScene. V3.1 added `ALIGN_MAG` 5000x for PreparedCalibrator and CoarseToFineCalibrator. This is resolved in code but not re-benchmarked by us against 8c0be51.


## Update 16 Dec ~21:00: Adam's `feat/center-out-pipeline` at 31ab2d6

- 2e6d152: center-out search 2.3x faster: `center_out_search.py` adds `stage_delta_to_overview_pixel` and `_prioritize_and_prune_roi`; `center_out_agent.py`; `session_utils.py` `RetryingSession(settle_frames=2.0, settle_margin_s=0.35)` defaults (CenterOutAgent passes 1.5 / 0.25), controls returned by wait written back to `last_controls`; `scripts/benchmark_sandbox_search.py`, `scripts/make_search_strategy_report.py`; PDF `SEM_Search_Optimization_Report.pdf`; data under `docs/search_strategy/data/` (benchmark_rl_vs_fsm.json, live_practice_report.json, sandbox_optimization_results.json); 30 sandbox captures; more tests.
- 31ab2d6: merges main (dd09ebb) into his branch ("keeping Option B separation"); his `tests/test_scan_rotation.py` is now main's.
