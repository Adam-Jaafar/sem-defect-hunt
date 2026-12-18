# Decision optimisation (Prompt 3): what was built and how far it goes

Yilong, decision module · 16 December 2026 · branch `nj/integration-v1`

**Summary.** Every one of the 9 hunt types now has a complete decision flow that runs end to end in the sandbox, and four approaches to the decision problem (rule-based state machine, Bayesian optimisation, reinforcement learning, LLM) have each been tried or assessed. All evidence below comes from sandbox sessions, the public simulator in engine mode, or the offline proxy. **No scored challenge was started and nothing was submitted**, so the hit rate on real defects is still unknown.

Team status (everyone's branches, what was tested where, conflicts): `docs/nano_jacket/TEAM_STATUS.md`.

Overview page: `docs/nano_jacket/progress_and_replay.html` (one self-contained file, 14 MB; download and open it in a browser). One card per item (task, input and output, method, result with frames), then a frame-by-frame replay of four sandbox rehearsals.

Code: `lab/policies/` (one policy per hunt family), `lab/recog/` (detectors and estimators), `src/sem_defect_hunt/reffree_detector.py` (adapter for `agent.py`). Tests: `lab/tests/` (set `SEM_CHALLENGES` to a saved copy of `GET /v1/challenges`; it is not in git).

## 1. Complete flows for the 9 hunt types

Each decision (where to look, when to stop surveying, when and how far to zoom, when to refocus or stigmate, when a target counts as confirmed, when to change region) is a readable rule whose numbers come from sandbox frames. Each step is skipped when the remaining actions or seconds cannot finish it.

![Actions used per hunt type](figures/fig1_actions.png)

| Hunt | Sandbox seeds | Actions | Wall time (policy clock) | Highest false score vs threshold | Result |
|---|---|---|---|---|---|
| pad-crack | 7, 11, 731 | 27 | 54-62 s (35 s) | 5.7 vs 7 | 7 pads surveyed, no false hit |
| track-crack | 7, 11, 731 | 30 | 57-62 s (41 s) | 5.4, 5.7 vs 8 | Sharp survey of all 10 rows |
| track-short | 7, 11 | 30 | 51-64 s (38-41 s) | 6.0 vs 8 | Same |
| gap-particle | 7, 11, 731 | 67-83 | 168-216 s (89-111 s) | 6.0, 7.7 vs 8 | Both comb boxes found on every seed |
| particle-find | asic 7, mems 11 | 13-14 | 30-36 s (18-19 s) | | mems: sharp 116 px particle at 2002x |
| particle-size | soimems 11, mems 7 | 11-21 | 23-48 s (15-30 s) | | mems: 12.07 µm at 1226x |
| patch-etched | 11 | 6 | 11 s (7 s) | 4.7 vs 6.5 | Lens found (360 µm across) |
| patch-unetched | 7 | 8 | 17 s (8 s) | | 22.8 µm (the accepted practice answer was 22.77 µm) |
| cone-angle | 7, 11, 731, 23, 101, 202, 404 | 60-69 | 112-531 s (69-78 s) | | 24/24 frames at 30000x usable on every seed; readings 2.0-3.2° |

**Time.** The wall time runs from opening the sandbox to the last request. The policy clock in brackets is the simulated time the policy budgets with, and it understates the cost: every hunt took 1.4-3.4 times longer in wall time, mostly waiting for server requests (about 0.6-1.3 s each, and the same cone-angle seed took 138-243 s on different runs). The API guide says all 9 hunts are timed by wall clock, minus the time the server waits for the engine page, and calls the counted time only slightly less than real time. So the wall times are the better estimate of what the score charges. With t_ref = 900 s, the time factor is about 0.76-0.88 for cone-angle and 0.79-0.83 for gap-particle, and 0.93-0.99 for the other hunts. Only a scored run would show the exact value.

Server load changes the wall time a lot. Four cone-angle seeds run in the afternoon of 16 December (two sandboxes at once, on two operators) took 310-531 s against 112-243 s in the night, for the same 60-69 actions. The server took 4.2-4.7 s per frame wait instead of 0.8 s, and the client's own computation was only 16-20 s per run. Most of that wait is probably the engine wait that the score subtracts, but we cannot see how much. The policies used to check their remaining budget against the policy clock only, so they would not have noticed. They now use the larger of the policy clock and the wall clock (`FsmRun.time_left`). Cone-angle stops aligning with 90 s left of its 520 s limit and measures with the current settings, and it stops measuring with 20 s left. A unit test with 8 s per frame still answers a measured value inside the budget.

Two answers read from single sandbox frames:

![Measurements read from single frames](figures/fig2_frames_measure.png)

**Limits.**
- The sandbox seeds contain no hunt defect. These runs show that each flow finishes, fits the budget and raises no false alarm; they do not show that a real defect is found and confirmed.
- Confirm thresholds are set just above the largest false score on 3 defect-free seeds per specimen. They may be too high or too low for real defects.
- The sandbox seeds and the scored seeds differ; layouts can move between seeds.

## 2. Findings from the sandbox rehearsals, and what changed

All images in this section are sandbox frames from the rehearsals (no submission), contrast stretched for display only.

### 2.1 Charging on asic: refocus on fresh fields

**Finding.** At 5.5 kV and spot 5, every re-exposure charges the asic surface. A focus bracket taken on one field therefore measured the charging, not the focus: on track-crack seed 11 the sharpness fell from 0.28 to 0.08 over five frames, and the chosen focus was 120 µm off, which blurred the whole survey (fig. 3, left).

**Change.** Every bracket frame now lands on a fresh field of the neighbouring band, and a flat bracket keeps the prior focus. The bracket then peaks clearly (1.33 against 0.19-0.58) and the survey is sharp (fig. 3, right).

![Track-crack survey frames before and after the focus walk](figures/fig3_frames_track.png)

**Limits.** Measured at this one beam setting and on a few sandbox seeds.

### 2.2 Particles: answer from the zoom frame

**Finding.** On particle-find (mems seed 11), 15 focus and stigmator frames charged a dark box round a particle that was already sharp, and the run ended on a fallback guess after 40 actions (fig. 4, left).

**Change.** When the zoom frame already passes every gate, the policy answers from it. The same seed then took 13 actions and ended on a sharp 116 px particle at 2002x (fig. 4, right).

![Particle-find last frames before and after](figures/fig4_frames_particle.png)

**Limits.** One sandbox case.

### 2.3 Other findings

| Finding | Change in the policy | Limits |
|---|---|---|
| A border-cut layout edge outranked real round objects in a noisy survey | Whole objects ranked first, nearest the expected 5-10 µm size | One sandbox case (asic seed 7) |
| Comb finger ends score like gap anomalies (12.3) | Candidates within 8 µm of a comb box end are dropped | Seen on seed 731 only; a real grain within 8 µm of a box end would be missed |
| Charge drift moves the image 1.1-1.4 µm during a track hunt in the engine (tolerance 0.6 µm) | Locate answers corrected from the readouts: error 0.05-0.16 µm on 4 engine seeds | Engine only. In the sandbox the drift stayed below 0.05 µm, but on short exposures of fresh fields; Mengkun measured 110-137 nm/s on cpu under continuous imaging of one field, so the correction is untested where drift is large |
| The half-level particle diameter reads 2-12 % low | Outline diameter / 0.979 (backscattered) or / 0.989 (secondary): within 1 % on 36 engine frames (tolerance 4 %) | Engine frames only; no known answer in the sandbox |

### 2.4 Cone-angle: joint focus and stigmator under strong astigmatism

**Finding.** The sandbox column carries a hidden astigmatism of about 0.3 (stigmator units) on every metalens seed (|A| 0.23-0.42 over 7 seeds). When it is large enough, a focus sweep shows two peaks, the two focal lines, and frames there show stripes instead of pillars, so the angle estimator found nothing (fig. 5, left).

![Cone-angle frames before and after stigmation](figures/fig5_frames_cone.png)

**Change.** The flow (fig. 5, right):

1. Focus sweep at 5000x on the test area; focus at the midpoint of the two peaks; the peak spacing gives the size of the astigmatism (fig. 6a).
2. A 12-frame scan around a ring of that radius finds its direction (fig. 6b), then 1D scans refine StigX and StigY.
3. At 30000x, StigX, StigY and focus are each set to the narrowest pillar edge, since blur can only widen it (fig. 7).
4. The answer is the median of the frames with the narrowest edges; a frame whose narrowest edge is over 65 nm is treated as blurred and the prior (7°) is answered.

![Cone-angle focal lines and ring scan](figures/fig6_cone_astigmatism.png)

![Cone-angle fine stage](figures/fig7_cone_fine_stage.png)

Three estimator failures found on real sandbox frames were fixed: bright frame-border artefacts (border crop), background gradients (flattening along both axes), and wrong centres on wide pillars with a bright rim (point-symmetry centring). After each fix the engine calibration was rechecked: 7.4-7.7 % RMS error, 10 of 12 seeds within the 10 % tolerance.

**Limits.**
- Tested on 7 sandbox seeds of one specimen, no scored run. It relies on the periodic pillar lattice as the sharpness target; other specimens and tasks are untested.
- The sandbox pillars read 2.0-3.2° on all 7 seeds, as straight pillars do in the engine (1.9-2.3°; every tapered engine seed read 4.7° or more), so the final angle has not been checked on a tapered sandbox sample.
- The estimator error (7-8 %) is close to the 10 % tolerance, small angles read high (+18 % at 4.3°), and the calibration is from the public engine only.
- The estimator is calibrated at 5.5 kV and spot 5. A lower beam voltage would bias it.

### 2.5 One-frame stigmator estimate from the blur direction (suggested by Mengkun): not adopted

On cpu, Mengkun found that the blur direction at the lower focal line follows θ = 90° − φ/2 within 6°, which would replace the 12-frame ring scan. I checked it offline on the 5000x focus sweeps that the 7 cone-angle seeds already recorded, with no new sandbox time. The blur direction was measured from the lattice harmonics, comparing the frames at +z and −z, so that defocus and the fast-axis smear cancel. φ is the stigmator correction each run found.

| Seeds | Fit | Residual |
|---|---|---|
| 7 | θ = c − φ/2, c = 81° | RMS 32°; 4 seeds within 14°, 3 seeds off by 23-73° |
| 7 | θ = c + φ/2 | RMS 42° |
| 14 engine runs, known astigmatism (ENGINE) | θ = c − φ/2, c = 86° | RMS 19°, max 33° |
| 14 engine runs (ENGINE) | θ = c + φ/2 | RMS 42° |

The slope −1/2 and an offset near 90° agree with Mengkun's rule, but the scatter is too large to set the stigmator from one frame: a 15° error in θ is a 30° error in φ, one step of the 12-point ring. The ring scan stays.

The engine rows test the estimator where the answer is known: the metalens test lattice with |A| = 0.3 set at 14 known angles, same 5000x bracket, same estimator (§5, question 1). The rule holds there (c = 86°), but the estimator still scatters by 19° RMS. So most of the sandbox scatter is likely our estimator, not the rule.

**Limits.** Metalens only, 5000x, lattice harmonics as the direction estimator. On cpu, Mengkun measured directly in the image, which may well be more precise. A possible middle way, not tried: use the predicted φ to scan only 4-5 ring points around it, with the full ring as the fallback.

### 2.6 Recall on synthetic defects in real sandbox frames (suggested by Mengkun)

The sandbox seeds have no defects, so the detectors had never been shown a positive in a real frame. Defects were drawn into the saved sandbox survey frames and the detectors were called as the policies call them. Offline only: no server, sandbox or engine. f is the defect contrast as a fraction of the local structure contrast.

| Hunt | Frames | Recall at f 0.5 | Recall at f 1.0 | Survey hits on the clean frames |
|---|---|---|---|---|
| track-crack (break 0.5-2 µm) | 30 | 0.41-0.57, **0.54-0.86 after fix 1** | 0.96-1.00 | 0/30 |
| track-short (bridge 0.5-2 µm) | 20 | 0.31-0.46 | 0.56-0.76 | 0/20 |
| pad-crack (line 3-6 µm long) | 21 | 0.71-1.00 | 0.98-1.00 | 0/21 |
| gap-particle (grain 0.4-1 µm) | 48 | 0.29-0.70, **0.41-0.83 after fix 2** | 0.64-0.68, **0.81-0.83 after fix 2** | 1/48 (unchanged) |
| particle (disc 3 / 6 / 12-20 µm, 150x; f 0.6 and 1.0) | 36 | 0 / 0 / 0.89-0.97 | 0 / 0.75-0.88 / 0.93-1.00 | layout candidates on 25 of 36 frames |

Two fixes followed, both checked on the same synthetic set and on the unit tests:
1. **Wire breaks taken for scratches.** A break counted as part of a scratch when the neighbouring wires showed marks of only 0.3 times its score, so two noise peaks were enough. The supporting marks must now reach the detection threshold.
2. **Grains in the outermost gap of a comb, or near the frame edge, were always dropped.** The comb test counted gaps in a window centred on the grain. It now also looks to each side.

**Limits.** The defect appearance is our own model (uniform disc, line or box, 1 px blur, the frame's own noise), not the engine's or a real defect's, so these numbers are an upper bound and a sanity check. Bridges stay weak on seed 11, where the wire-to-gap contrast is half that of seed 7. Particles of 3 µm are below what the 150x survey resolves.

### 2.7 Cone-angle: fewer frames per hunt (in-episode search)

The cone flow of §2.4 scans fixed grids. Three options in `lab/policies/nj_cone.py`, all off by default:

- `adaptive_search`: refocus, the 1D stigmator scans and the 30000x fine stage climb from the centre instead of scanning the grid: frames at k = 0, −1, +1, one step past the best end while it improves, then a 3-point parabola. The first coarse focus scan stays a full grid, because it has to see both focal lines.
- `adaptive_fine=False` ("hybrid"): the climb at 5000x only; the 30000x fine stage keeps its full grid.
- `rescue`: when the area gives no answer (no usable frame, or still blurred) and at least 70 actions and 250 s are left, the area is measured once more on full grids instead of submitting the prior.

**Sandbox, 4 seeds, unscored, no submit** (full grid in the afternoon, adaptive in the evening, so wall times are not comparable):

| Seed | Full grid: actions / wall / readings | Adaptive: actions / wall / readings |
|---|---|---|
| 202 | 69 / 311 s / 2.3-2.5° | 46 / 234 s / 2.7-3.0° |
| 23 | 65 / 330 s / 3.1-3.3° | 42 / 179 s / blurred, prior 7° |
| 101 | 60 / 452 s / 2.1-2.4° | 42 / 314 s / 2.35-2.56° |
| 404 | 65 / 531 s / 2.1-2.3° | 39 / 175 s / 2.05-2.3° |

The sandbox has no known answer, so this only shows the frame saving and one failure: on seed 23 the 5000x stigY contrast is flat near its optimum and the climb stopped at 0.047, where the full grid went on to 0.2.

**Public simulator engine, 48 of our own seeds (9001-9048), true angle from the page (ENGINE, one GPU).** The survey step is replaced by the true area position, because the engine's metalens layout differs from the sandbox's; everything after it is the policy as it runs in the sandbox. Correct means within the 10 % tolerance. Score proxy = q · exp(−simulated time / 900 s), q = 1 − 0.5 · error / tolerance, 0 when wrong; the charge term is left out.

| Mode | Correct | Prior submitted | Median error | Actions (mean) | Simulated time (mean) | Residual astigmatism (median) | Score proxy |
|---|---|---|---|---|---|---|---|
| Full grid | 35 / 48 | 5 | 5.4 % | 66.1 | 107 s | 0.013 | 0.527 |
| Adaptive | 33 / 48 | 6 | 5.9 % | 46.8 | 72 s | 0.019 | 0.505 |
| Hybrid | 35 / 48 | 7 | 4.3 % | 56.0 | 89 s | 0.014 | 0.548 |
| Full grid + rescue | 36 / 48 | 2 | 5.4 % | 72.0 | 117 s | 0.013 | 0.538 |
| Hybrid + rescue | 37 / 48 | 3 | 4.3 % | 64.3 | 104 s | 0.013 | 0.570 |

Paired on the same seeds, hybrid minus full grid: score proxy +0.020 ± 0.046 (1 standard error), 10 actions and 18 s fewer. Adaptive minus full grid: −0.023 ± 0.052, 19 actions fewer. Hybrid with rescue minus full grid: +0.042 ± 0.041, right on 3 seeds where the full grid was wrong and wrong on 1 where it was right, 1.8 actions fewer on average. Within one standard error. On 48 further seeds (9049-9096, full grid against hybrid with rescue only): 33 against 32 correct, prior submitted 1 against 5 times, score proxy +0.034 ± 0.050, 6.5 actions fewer, rescue used on 3. Over all 96 seeds: 70 against 67 correct, +0.038 ± 0.032, right on 10 seeds where the full grid was wrong and wrong on 7 where it was right, 4 actions fewer on average, at most 113 actions and 189 s simulated time. Same direction in both halves, but about 1.2 standard errors: hybrid with rescue is at least as good as the full grid on the engine with fewer actions, not proven better. Not checked in the sandbox.

Takeaways:

- **Hybrid ties the full grid with fewer actions; the difference in score is within noise.** The full adaptive search also saves frames at 30000x, and that costs precision: seeds 9018, 9020 and 9022 were right with the full grid and read high with adaptive (more residual blur); hybrid gets all three back.
- **The 5000x stigmator climb can stop early where the contrast curve is flat** (engine 9023, 9024; sandbox seed 23): residual astigmatism 0.14-0.18 instead of about 0.01, then no usable 30000x frame. These runs end with more than half the budget left. Rescue measured the area again on 5 (full grid) and 7 (hybrid) of the 48 seeds and turned 1 and 2 of them into right answers (9002; 9023 and 9024), at up to 126 actions and 216 s simulated time per run. On 3 control seeds that answered the first time it changed nothing (same answer, same actions: the engine is deterministic). Caveat for the sandbox: rescue needs 250 s left by the larger of the policy and wall clocks, and with the afternoon's 4-5 s per frame a first pass may already have used more than that.
- **Most remaining errors come from the estimator, not from the search.** Of the full grid's 13 wrong answers, 8 had a measured value, all 10-24 % too high. Over all answered runs the reading is 5 % high on average, 14 % at 4-5° and 3 % above 9°, and the error grows with the residual blur (correlation 0.61 with the fall width in excess of what the true angle predicts). On the engine the narrowest fall width alone, θ ≈ 0.177 · w_min [nm] − 0.17°, is right on 38 of 48 seeds in leave-one-out against 35 of 48 for the current estimator, for both the full grid and hybrid. **Not adopted:** the slope depends on how the engine draws the pillar edge and the blur, and the sandbox readings so far are 2-3°, below the 4-10° clip of the answer, so whether it carries over is unknown.

**Limits.** One specimen (metalens) and one beam setting; the engine matches the sandbox on the laws we checked (§5, question 1), not on everything. 48 seeds give about ±6 % on a correct rate. No scored run. Scripts: `gpu_test/` on the shared server (engine harness, not in git).

### 2.7b Update of 16 December evening

- **Answer from the edge width** (`answer_w_coef`, off by default): fitted on 93 engine seeds, θ = 0.1785 · w_min [nm] − 0.28°; on 96 unseen seeds **82 right against 65** for the ring-model median.
- **Why the sandbox reads 2-3°:** our sandbox sessions request no flaw, so the pillars are drawn at 0°. The engine with the cone flaw off gives the same 15-17 nm edge floor and 2-3° readings (8 seeds). The sandbox cannot test the angle; the engine can, and its edge widths agree with the sandbox's.
- **Hybrid + rescue in the sandbox** (seeds 202, 101, 23; no submit): 56, 54 and 112 actions against 69, 60 and 65 with full scans. On seed 23 the first pass ended blurred (w 155 nm), rescue fired with 98 actions and 427 s left, and the second pass reached w 14.9 nm.
- Team-wide status and the merged branch: `TEAM_STATUS.md`.

### 2.8 Stigmator once per column (suggested by Mengkun)

Astigmatism is a property of the column, so it does not change between candidates of the same run. `stig_once` (`lab/policies/nj_fsm.py`, off by default) reuses the first stigmator scan for later candidates instead of scanning again; a unit test covers it. Not measured: on the offline proxy no run reached a second candidate, and the sandbox runs so far checked one.

## 3. Four approaches to the decision problem

| Approach | What was done | Result | Limits |
|---|---|---|---|
| Rule-based state machine | Used as the policy (section 1) | Runs every hunt type in 6-83 actions | Thresholds from few defect-free seeds; hit rate unknown |
| Bayesian optimisation (optuna, tree-structured Parzen estimator) | Tuned the policy's parameters on the offline proxy, training and validation seeds kept apart | 47-100 % of seeds solved per task on the proxy (fig. 8) | The proxy's layouts and image look differ from the competition; these numbers do not predict live scores; live parameters come from sandbox frames instead |
| In-episode search (a Bayesian-optimisation-like climb inside one hunt) | Cone-angle refocus and stigmator scans climb instead of scanning grids; checked in the sandbox (4 seeds) and on the engine (48 seeds) | Hybrid: same correct rate as the full grid with 10 fewer actions (§2.7) | Gain in score within noise; engine is not the competition |
| Reinforcement learning | Not tried | | A judgement, not an experimental result. The sandbox is too slow (one per operator, about 1.3 s per frame) and the proxy is not faithful. The engine on one GPU now runs a cone-angle episode in about 2.5 minutes, 6 at a time (§4), which is enough to compare policy variants on 48 seeds within an hour (§2.7) but still far from the thousands of episodes RL needs. The team's earlier RL baseline was not reproduced |
| LLM in the control loop | Not tried; used offline to review frames and logs | | Also a judgement: latency of seconds per step and non-deterministic choices. Not measured |

![Bayesian optimisation on the offline proxy](figures/fig8_bo_offline.png)

## 4. Expectations under the current conditions

- **Rule-based policy.** Expected to finish every hunt inside the budget with few false alarms. Whether it finds and confirms real defects is unknown until a scored run.
- **Bayesian optimisation.** The most likely route to further gains, because the policy is a few dozen parameters. Gains measured on the offline proxy may not carry over to the competition.
- **Reinforcement learning.** Unlikely to beat the rule policy reliably in the time left. The engine on a GPU is fast enough to compare a few variants (§2.7), not to train a policy from scratch.
- **LLM.** Best used offline (reviewing frames, logs and failures), not for real-time control.

The bottleneck for the last three is the environment, not the method:

| Environment | Faithful to the competition | Fast | Current use |
|---|---|---|---|
| Sandbox on the competition server | Yes | No (one per operator, about 1.3 s per frame) | Rehearsals and parameter checks |
| Public simulator, engine mode, run offline | Matches on the 6 laws checked (§5, question 1), not proven for the rest | On one GPU: 0.5-0.9 s per 1024x768 frame, about 100 times our CPU harness (76 s); a cone-angle episode in about 2.5 minutes, 6 at a time. Same picture as on the CPU (correlation 0.99 after a 3-pixel smoothing; the noise differs) | Detector and estimator tests; policy comparison on 48 seeds (§2.7) |
| Offline proxy | No | Yes | Bayesian optimisation and policy comparison |

## 5. Questions for the team

1. **Tune the policy on the public simulator engine?** It matches the sandbox on every law checked, and on one GPU it is now fast enough. Mengkun suggested comparing the two first; I ran the engine offline on our own seeds (no sandbox time, network requests refused and logged) and compared laws, not per-seed values:

   | Law | ENGINE | Sandbox | Verdict |
   |---|---|---|---|
   | Blur direction at the line foci vs stigmator angle φ | θ = 86° − φ/2, RMS 19° (14 runs, known astigmatism) | θ = 81° − φ/2, RMS 32° (7 seeds); Mengkun on cpu: 90° − φ/2 within 6° | Match |
   | Line-focus distance for \|A\| = 0.3 | 15-60 µm each side of focus, mean about 40 µm (15 µm steps; several at the end of the ±60 µm bracket) | 45 µm from Mengkun's 150 µm per unit | Roughly |
   | Drift under continuous imaging, 15 kV, spot 3 | cpu 10000x 99 nm/s, insect 2000x 250 nm/s, mems 0; one direction per seed | cpu 110-137, insect 282, mems about 1 nm/s; one direction per seed | Match (rate 10-20 % low) |
   | Best stigmator and focus are the same over the stage | stigmator optimum constant by construction; autoFocus varies 5-15 µm over ±200 µm | stigmator within ±0.003, focus within 11 µm | Match |
   | autoFocus result minus working distance | cpu −100 to −106 µm, mems −79 to −93, metalens −79 to −84, insect −372 to −417 | −83 to −105, insect −416 | Match |
   | Stage and beam shift | stage moves the specimen 1:1; beam shift Y has the opposite sign of stage Y | Same in our rehearsals | Match (from the engine's code; measuring the shift on the repeating mems pattern was unreliable) |

   Not compared: charging on asic, detector noise and the server's timing. Results: `lab_scratch/engine_fidelity/` on the shared server, not in git.

   So the engine is a fair place to compare policy variants. On our CPU harness it was too slow (about 76 s per frame, 80 minutes per cone-angle episode); on one GPU it takes 0.5-0.9 s per frame, so 48 seeds of one variant take about 20 minutes on 6 slots. The first use is §2.7. Open: is this use allowed by the organisers? Parameters tuned there may still not transfer, and the cone estimator reads differently there (§2.7).
2. **Test coating, low voltage and low vacuum in our flows?** In the challenge definitions coating is locked only in cone-angle, and voltage and vacuum are locked in none. This could reduce charging on asic. It has not been tested in our flows. For cone-angle a lower voltage would need a new estimator calibration.
3. **Scored run.** Which hunt to start first, and when. Nothing is started without an explicit go.
4. **Merge.** Pull request #7 (this branch into main) is open. It adds new files only and merged cleanly with main at dd09ebb in a local check, with all tests passing.

## 6. Integration with `agent.py` and Jie's DecisionAgent

`src/sem_defect_hunt/reffree_detector.py`: `RefFreeDetector(task_id)` has the interface of the team's `DefectDetector`, so `DefectHuntAgent` and `DecisionAgent` use the reference-free detectors without changes (6 unit tests; wiring in `docs/integration/README.md`). On Jie's WireScene (`scripts/bench_jie_reffree.py`, 24 runs per row, 6 without a target):

| Beam | Agent | Detector | Confirmed right | Confirmed wrong | Right place, not confirmed |
|---|---|---|---|---|---|
| strong astigmatism | V1 + ColumnCalibrator | DefectDetector | 0 | 0 | 8 |
| strong astigmatism | V1 + ColumnCalibrator | RefFreeDetector | 17 | 0 | 1 |
| strong astigmatism | V2.1 + ColumnCalibrator | RefFreeDetector | 0 | 0 | 18 |
| mild or none | V2.1 + ColumnCalibrator | either | 18 | 0 | 0 |

Two observations on V2.1 (cd3f92d), for Jie to judge: its final check calls a frame blurred when any side frame has 4 % more edge energy than the centre frame, even when the estimated blur (0.046 µm) is far below its own limit (0.18 µm); and the check exposes the target 7 times, which charges asic fields.

**Limits.** WireScene is a synthetic scene, not the sandbox. Jie's code was not changed.

**Update with DecisionAgent V3 and Mengkun's calibrators.** Same WireScene, Jie's V3 (`jie-hackathon3` at 56fccda) with main at dd09ebb (`CoarseToFineCalibrator` v2.1, `PreparedCalibrator` v2.2 with `coat="never", find_patch=False`). 12 runs per row, 3 of them without a target; the table counts the 9 runs with a target as confirmed right / found but not confirmed. No run confirmed a wrong place, and no run without a target confirmed anything. Script: `scripts/bench_team_v3.py` (needs `jie-hackathon3` merged in).

| Calibrator | No astigmatism | Mild, as in the sandbox | Strong, as in track-crack |
|---|---|---|---|
| perfect alignment | 9 / 0 | 9 / 0 | 9 / 0 |
| ColumnCalibrator | 9 / 0 | 9 / 0 | 0 / 9 with RefFreeDetector, 0 / 0 with DefectDetector |
| CoarseToFine v2.1 | 9 / 0 | 3 / 6 | 0 / 9 with RefFreeDetector, 0 / 1 with DefectDetector |
| Prepared v2.2 | 9 / 0 | 0 / 9 | 0 / 9 with RefFreeDetector, 0 / 0 with DefectDetector |

The detector choice matters only under strong astigmatism: there `RefFreeDetector` (either threshold) still finds the target in 9 of 9 runs, and `DefectDetector` in 0 or 1. With no or mild astigmatism both detectors give the same counts. V3 confirms nothing while it judges the beam still astigmatic, which is stricter than V1 and is a reasonable rule for a 1-attempt hunt. Takeaways, for Mengkun and Jie to judge:

- **v2.2 under mild astigmatism (0 / 9): an integration gap, plus a WireScene artefact.** Not the stigmator scale: with WireScene at v2.2's 150 µm per unit the table is unchanged. (1) V3 aligns each calibrator at its entry in `decision_profiles.ALIGN_MAG`, which lists only ColumnCalibrator and DirectionalSplitCalibrator, so v2.2 runs at the search magnification (4500x here). v2.2 skips its stigmator stage below `STIG_MIN_MAG = 5000` and still reports ready, so V3's 5000x check sees the astigmatism (median blur 0.26 µm against V3's 0.18 µm limit; ColumnCalibrator leaves 0.09 µm). This would happen in the sandbox too, for any hunt searched below 5000x through V3. (2) WireScene's astigmatic blur follows θ = +φ/2 at 400 µm per unit, the old offline simulator's law, while the sandbox and the engine follow θ = 90° − φ/2 at 150 µm per unit (§2.5, §5 question 1). v2.2 is built on the sandbox law, so its line-focus walk goes the wrong way in WireScene. Aligned at 5000x, v2.2 confirms 1 / 9; also given WireScene's own law, 6-7 / 9. Suggestions only: an `ALIGN_MAG` entry of at least 5000x for PreparedCalibrator (Jie); v2.2 answering "hold" rather than "ready" when the caller's magnification switches its stigmator stage off (Mengkun); WireScene on the sandbox law, so offline benchmarks of v2.2 mean something. Scripts and tables: `lab_scratch/v22_diag/` on the shared server. Jie's V3.1 (`jie-hackathon3` at 8c0be51, offline only) adds `ALIGN_MAG` entries of 5000x for PreparedCalibrator and CoarseToFineCalibrator.
- **Strong astigmatism.** No calibrator brings the beam close enough for V3 to confirm. In the sandbox our own flows run their own focus and stigmator scans before detecting (§1; for the strongest case, cone-angle, §2.4).
- **Time.** All rows take 13 to 23 s of simulated time and at most 68 actions, well inside the 600 s and 150 action budget.
