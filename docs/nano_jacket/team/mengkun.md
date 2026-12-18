# Mengkun Tian's work on origin/main (sem-defect-hunt)

Scope: commits by Mengkun Tian on origin/main (4d2d370, a314efe, c3df92c, 11283a9, 3844020 merge, 5613d48), plus 6eb0830 (author "Codex"; it adds v1 `image_control.py` and `docs/mengkun_alignment.md`, so it is his v1). origin/main tip is dd09ebb.

Branch check: `origin/mengkun-hackathon` (tip 3844020) and `origin/mengkun/v2.2-sandbox-validation` (tip 5613d48) are both ancestors of origin/main, and each is 0 commits ahead. `git diff <branch> origin/main` on his files shows only additions on main. Nothing is missing from main. The early `report/*.{md,py,csv}` files moved to `report/alignment/` in c3df92c; that is a rename, not a loss.

Subject: column alignment only (exposure, focus, stigmators, charging prep). He wrote no defect detector, no hunt policy and no cone-angle or particle metrology. Everything was run offline or in the sandbox. He ran nothing on practice or scored challenges.

## 1. What he built

| Module (src/sem_defect_hunt/) | Purpose | Method | Entry point |
|---|---|---|---|
| `image_control.py` (v1, 6eb0830) | Offline exposure, focus and stig controller | Percentile exposure, then a 5-point focus grid at 150 µm steps with a reciprocal-parabola vertex, then ±0.15 stig probes and a verify. Returns `hold_*` statuses | `optimize_sem(capture, initial)`; `quality()`, `Settings`, `Frame` (reused by v2.1 and v2.2) |
| `provider_baseline.py` | Frozen copy of the provider `ColumnCalibrator` (commit 9c8d839) | Golden-section search: focus ±400 µm, then ±60 µm; each stig ±0.8. Always 32 frames | `ColumnCalibrator.align_column`, `sharpness_objective` (Tenengrad × (1 + 5 × HF-FFT fraction)) |
| `directional_alignment.py` (v2) | Fewer-frame alignment | 3-point focus bracket at ±150 µm that walks outward. Both stig residuals come from the directional focus split (edges at 0/45/90/135° focus at different WD). Uses a 64×64 isotropic ROI | `DirectionalSplitCalibrator().align_column(session)`, `align_directional(...)` |
| `coarse_to_fine_alignment.py` (v2.1) | Live-robust version | Exposure loop first. Probes at ±0.6 W, with `curve_width_m(mag) = 50 µm·(10000/mag)^1.3`. Stage-WD prior at `prior_offset_m = -90 µm`. Coarse search at mag/5, then a fine search with a log-parabola and Brent fallback. Then a per-axis stig search in ±0.45, accepted only on a real gain. Clip tolerance 50 % | `CoarseToFineCalibrator(fast_res="256x192", fast_dwell_s=3e-6, max_frames=36).align_column(session)`; `adaptive_align(..., before_stig=hook, stig_revisit=)` |
| `prepared_alignment.py` (v2.2) | v2.1 plus specimen preparation and a line-focus astigmatism fix | Runs `charging_guard`, then the v2.1 focus search. If the best frame's structure-tensor direction ratio is below 0.65, it runs the line-focus **walk**: stig moves by -t·u while focus moves +150 µm·t, then a ladder (0.1 to 0.85) and a parabola. An alternative is the **probe**: find both line foci and jump to the midpoint. Next comes the v2.1 stig stage, with `stig_revisit`. Stig is skipped below 5000x. On a hold or a one-direction field it calls `find_structure`, re-aligns there, then returns to the start position | `PreparedCalibrator(coat="auto", remedy="coat"/"lowvac", lfa_method="walk", ...).align_column(live)`. It needs a `LiveAlignmentSession`, because it calls `.session.act`. Helpers: `blur_orientation`, `line_foci`, `stig_from_line_foci`, `LfaModel(k_um=150, offset_deg=90, sign=-1, srot_coupling=0)` |
| `specimen_prep.py` (v2.2) | Prep before alignment | `expose` is a B/C feedback loop of up to 4 frames. `charging_guard` uses one frame: if more than 20 % is clipped, it exposes, then coats with Au. If the coat is refused or locked, it falls back to low vacuum (60 Pa + lvd). It never lowers kV or spot, and it is skipped if already coated. `coat` runs vent → coat → pump → beamOn, waiting the known 3 s and 7 s in one request each. `find_structure` runs a 500x survey, scores 32×32 blocks by gradient energy × isotropy 2√r/(1+r), and moves the stage to the best block if it beats the centre by 3× | `charging_guard(live)`, `coat(live, "au")`, `low_vacuum(live)`, `find_structure(live)`, `texture_map`, `block_structure` |
| `live_adapter.py` | Live semtwin session → controller protocol | Block-means the always-1024×768 image down to the scan resolution. Waits `frameTime·(1+settle)+0.35 s` per acquire, with one extra frame after any write to a scan key (mag, res, dwell, hv, spot, detector, reduced, rsize). Merges confirmed controls into the read-outs, retries 429/503, and counts frames, writes, requests and sim/wall time | `LiveAlignmentSession(session)`, `.set/.acquire/.get/.wait/.cost`; `capture_from_session(live)` |
| `sandbox.py` | Guard against touching scored runs | Subclasses `semtwin.Client`. At the HTTP layer it blocks `/v1/challenges*`, `/v1/register`, submit/give-up, and writes to sessions it did not open. Credentials come from `SEMTWIN_URL`/`SEMTWIN_KEY` or the repo `.env` | `SandboxClient().session(specimen, seed)`, `sandbox_sessions()`, `scored_run_open()` |

Supporting scripts are all sandbox-only and check that no other session is open:
- `scripts/sandbox_validate_alignment.py` (the paired validation runner)
- `sandbox_specimen_atlas.py` (`--coated`)
- `sandbox_concerns_probe.py` (freshness, drift, shift, lens, stig, linefocus, lfa, and the queued `signal` probe)
- `sandbox_coat_timing.py`, `sandbox_focus_stack.py`, `sandbox_particle_survey.py`
- `sandbox_v22_guard.py`, `sandbox_smoke_test.py`

Offline: `benchmark_v22_offline.py`, `compare_directional_alignment.py`, `report/alignment/run_experiments.py`.

Docs:
- `docs/alignment/README.md` (index) and `v2_improvement_report.md`, `v2_1_improvement_report.md`, `v2_2_improvement_report.md`
- `report/alignment/README.md` (offline v2 vs provider)
- `report/alignment/sandbox/README.md` (live validation, atlas and probes)

Simulator documentation: `report/simulator/README.md` covers 45 controls, 22 actions and 29 read-outs, maps every UI function to its API key, and quotes the physics. It has 23 screenshots in `report/simulator/screenshots/`:
- 01_welcome
- 02_beam_control_1/2/3
- 03_navigation
- 04_detectors
- 05_alignments_1/2/3
- 06_hotkeys
- 07_reduced_area_spot_viewer
- 08_help_popup
- 09_defect_hunt, 10_defect_hunt_panel
- 11_guide, 12_sop, 13_about
- 14_tutorial, 14b_tutorial_step
- 15_chamber_sample_view
- 16_vented_coating
- 17_floating_windows
- 18_dark_theme

`ui_inventory.json` lists 132 UI elements. The screenshots were made by `scripts/simulator_ui_screenshots.py` (local Chrome over CDP, standalone page, no key). Versions: standalone v1.14.0, sandbox server 1.15.0.

Tests: `tests/test_{directional_alignment,coarse_to_fine_alignment,live_adapter,prepared_alignment,sandbox_guard}.py`. I ran them locally, offline: 35 of 36 pass. The remaining one, `test_sandbox_guard`, needs the `semtwin` package, which is not installed here.

## 2. What was tested where

**Offline only (his own `SimulatedField`, `scripts/benchmark_alignment.py`).** This simulator uses a two-line-focus model, 85 µm DOF, true focus 9.900 mm, 256×192 frames, four images (texture, cpu, mems, resist). Results in `report/alignment/README.md` and `data/summary_tables.md`:
- **Held-out seeds 501–830 (420 paired starts):**

  | | Frames | Median focus error | Median stig error |
  |---|---:|---:|---:|
  | Provider | 32 | 5.67 µm | 0.0440 |
  | v1 | 11 | 8.16 µm | 0.0439 |
  | v2 | 8 | 1.29 µm | 0.0207 |

- Development seeds were 101–130. Seeds 701–830 were never used in development.
- Robustness (seeds 101–115): v2 holds on noisy mems, and its stig p90 is worse at 130 µm DOF.
- Stress (seeds 801–815): v2 failed to move the stigmators in 21 of 60 starts at |s| = 0.5.
- He states that this simulator may favour v2.

**Offline mock for v2.1/v2.2:**
- v2.1: 70 of 70 runs within 20 µm.
- v2.2, `benchmark_v22_offline.py`, 36 starts on seeds 0–2: stig error < 0.06 in 34 of 36, against 27 of 36 for v2.1; mean 29.4 frames. He says the mock "checks the logic, not the live numbers".

**Live sandbox (sandbox-validated). Seed 11, stage centre, ETD, 15 kV, spot 3.** The reference is the simulator's autoCB/autoFocus/autoStig. Each trial uses the same seeded starts for every method in shuffled order, 2–6 trials per cell. Data: `report/alignment/sandbox/data/<run>/trials.csv`; tables in `data/summary_tables.md`.

- 10,000x far starts (100–300 µm defocus, stig 0.1–0.3), run `v21b_10k_far`:

  | Specimen | Method | Within 20 µm | Median focus error | Median stig error |
  |---|---|---:|---:|---:|
  | cpu | Provider | 2/6 | 161 µm | 0.295 |
  | cpu | v2.1 | 4/6 | 7.7 µm | 0.085 |
  | mems | Provider | 5/6 | 14.4 µm | |
  | mems | v2.1 | 4/6 | 6.2 µm | |
  | pic | Provider | 1/6 | 331 µm | |
  | pic | v2.1 | 0/6, all held | | |

  v1 and v2 held at once in all 24 of their runs (`hold_low_texture`).
- 10,000x near starts (20–80 µm), all runs pooled: provider 19/20 within 20 µm, v2.1 10/10, v2 3/10, v1 0/10. On mems the stig error was 0.093 for v2.1 against 0.043 for the provider.
- 2000x far starts (`v21c_2k_far`, 4 trials): cpu provider 4/4, v2.1 2/4; mems provider 1/4, v2.1 3/4. v2.1 used 18–19 frames against 32. Optical quality was about 1.0 even with the stig error left at 0.22.
- **v2.2 (line-focus probe variant) is interim live data, run `v22_10k_far`, in `data/v22/v22_tables.md`.** Without the degraded cpu trials 3–5:

  | | Success | Median focus error | Median stig error | Median frames | Median requests | Median wall time |
  |---|---:|---:|---:|---:|---:|---:|
  | Provider | 3/6 | 22.7 µm | 0.142 | 32 | 106 | 137 s |
  | v2.1 | 3/6 | 9.7 µm | 0.071 | 30 | 102 | 116 s |
  | v2.2 probe | 4/6 | 7.0 µm | 0.047 | 44 | 146 | 213 s |

  On cpu trial 1 (start stig 0.293), the provider and v2.1 ended on line foci at +40 and -43 µm. v2.2 ended at +1 µm with a stig error of 0.007.

  **The shipped v2.2 default (walk + revisit) has no live result.** Its column in the table is "-", and run `v22w_10k_far` is pending. pic and insect are listed as coated, but their trials are not in the table.
- Live probes (sandbox), in `data/concerns/*.md`, `data/atlas/*.md`: the 12-specimen atlas (uncoated and Au-coated), frame freshness, drift, beam-shift and stage calibration, final-lens alignment, stig optimum against position and magnification, line-focus sweeps, and line-focus calibration on cpu seeds 11 and 23, cpu with srot 0.5 rad, and dielectric (44 errors).

## 3. Key findings about the server and simulator (sandbox-measured unless marked)

**Astigmatism**
- **Line foci and scale.** Line foci sit at ±k·|A|. The peak-refined k is 133–136 µm/unit at |A| = 0.3, 113 at 0.15 and 148 at 0.45. The best fit is h = √((149|A|)² − (19 µm)²) with 3.1 µm rms; the linear fit gives k = 135 µm. Code keeps `K_UM_PER_UNIT = 150`.
- The midpoint of the line foci equals best focus within -6/+2 µm.
- The sharp-edge orientation at the lower line focus is θ = 90° − φ/2, with a median error of 1–4°.
- **Scan rotation does not rotate the astigmatism** (coupling 0). With srot 0.5 rad the specimen turned 28.6° in the image, but the line foci moved at most 8°.
- At a line focus the direction ratio is 0.24–0.46; at the midpoint it is 0.8–0.98. At |A| = 0.3 the true focus scores only 0.6–0.9 of a line-focus peak, so a sharpness metric is trapped there. A direction-balanced metric is trapped too.
- **The stig optimum is a column property.** autoStig gave the same (-0.226, -0.281) within ±0.003 at stage ±200 µm, at 2000/5000/10,000x, and on both cpu and mems (seed 11). Best focus moved ≤ 11 µm over ±200 µm.
- A ±0.3 stig detune lowers sharpness 76–86 % on isotropic fields but only 33 % on mems (single edge).

**Focus curve and WD prior**
- At 10,000x the FWHM is 20–80 µm and the capture range ±110–170 µm.
- At 2000x the FWHM is about 220 µm on mems; the code docstring says 400–490 µm on cpu.
- At 500x the curve is about 2.4 mm wide.
- autoFocus sits 83–105 µm below the stage WD read-out on 10 of 12 specimens. It is 416 µm below on insect (a tall specimen) and 21 µm on optics (featureless).

**Charging**
- 11 of 12 specimens report `charging` at 10,000x; only mems does not.
- insect, tpp and asic are 100 % white at 10,000x; photonic is 82 %. metalens went from 48 % to 100 % white during one sweep (dose-driven).
- Sharpness fell 25 % in 5 min at fixed settings.
- An uncoated cpu degraded over a session: by trial 3 its near-focus scores were 2.5–3× lower.

**Drift (charging-driven)**
- cpu 111–137 nm/s, insect 282 nm/s, always at +29° (seed 11). mems 1 nm/s.
- `clearHistory` (96 and 264 nm/s afterwards) and `home` (137 nm/s afterwards) do not stop it. Only a coat (or low vacuum) does.

**Coating**
- The sequence is vent, set coat, pump, beamOn: 10.5 s of simulated time in 4 writes. Vent takes about 3 s and pump about 7 s.
- It works only when vented **with the sample loaded**. The error messages are misleading.
- It removed charging on all 11 specimens and moved autoFocus ≤ 1 µm.
- After coating, cpu, insect, dielectric, pic, soimems and metalens are alignable (focus peak/floor 5.9–291, stig drop 46–99 %, no drift).
- tpp, asic, photonic and resist stay 65–68 % black with autoCB at its ceiling. They are already dark at 100x when uncoated (signal-limited). optics stays flat.

**Other charging remedies (insect)**
- 15 → 2 kV stops it; so does 5 kV with spot 2; so does low vacuum at 60 Pa.
- Each spot step multiplies the probe current by about 1.75 (spot 3 → 1: 4.6 → 1.5 pA).

**Frame freshness**
- After 12 kinds of write, the next frame is fresh after one frame time (±1.4 %). A detector change is the exception, leaving 2.6 % old rows.
- Earlier, the first frame after a mag change was mixed, with sharpness up to 76 % too high. The adapter now waits one extra frame after scan writes.

**Calibration**
- At 10,000x, 512×384, one pixel is 24.8 nm.
- Stage: +41.2 px/µm in x and +39.7 px/µm in y, i.e. 1 µm per µm. The image moves with the stage.
- Beam shift: bsX +36.6 px/µm and bsY −38.2 px/µm. **bsY has the opposite sign.**
- HFW = 127 mm / mag.

**Final lens**
- The image moves 210 nm per 50 µm of focus on mems, cpu and pic (140 on photonic, 99 on dielectric).
- Correcting it (his one-step solution or `autoLens`) gains only +0.8 % sharpness, so he dropped it.

**Scan timing and limits**
- Reduced-area frame time scales as rsize²; 10 % at 1024×768 takes 0.04 s. Photo is about 3.5 s.
- Each built-in auto procedure costs 1.5–2.0 s of simulated time.
- Limits: stigmators -1..1, beam shift ±25 µm, stage ±0.6 mm, WD 3–30 mm, dwell 0.1–10 µs, mag 100–500,000x.

**Timing cost**
- About 0.43 s per request on a healthy server. A frame with a setting change is 3 requests, about 1.3 s, about 0.4 % of the score under exp(-t/300 s).
- One alignment costs 11–14 % of the score in wall time, against 1–2 % in simulated time. This assumes wall time is charged, which is taken from our `lab/timing.py`.
- Live medians per alignment: v2.1 25–29 frames and 24–32 writes; provider 33 frames and 38 writes; v2.2 probe 34–44 frames and 35 writes.
- Wall time in the v22 run was 112–213 s per alignment, roughly 1–1.5 s per request (a slower server).

**Particles**
- Seed 11 has no isolated particle near the stage centre.
- From the page source: on challenge servers, incidental dust (`DUST`) defaults to 0.

## 4. Recommendations and strategies he states

1. **Coat first, then low vacuum, then a smaller spot, then lower kV** (the "team rule", repeated in the README and in specimen_prep). v2.2 implements a narrower rule: coat only when more than 20 % of a frame stays clipped after exposure correction. It does not coat on the `charging` read-out alone, because a coat costs about 8 requests, about 3.5 s of wall time, and 3.4–4.5 % of the score. Whether to coat on the read-out alone is left as an open team decision (time against image quality). If coating is locked or refused ("cone-angle"), use low vacuum at 60 Pa with lvd. The guard never changes kV or spot.
2. **Au coat, then higher kV or another detector: not a measured recommendation yet.** It is an open item: the `signal` probe in `sandbox_concerns_probe.py` was queued with Au/Pt/C at 10–30 kV on etd/inlens/bse for tpp, asic, photonic and resist, and on mems to check that the coat does not hurt. No results are on main. The plan is "if it helps: a signal check after the coat that raises kV or changes detector".
3. **Measure the astigmatism once, on any good isotropic patch, and carry it back** (C5). Stig and focus transfer across ±200 µm and across magnifications.
4. **Skip stigmation below about 5000x.** At 2000x an error of 0.22 does not limit the image.
5. **Use the line-focus walk to escape the trap.** The midpoint is the focus, and the direction comes from the orientation of one line focus.
6. **Use the stage WD only as a probe** (−90 µm), always verified, because insect is 416 µm off.
7. **Find a structure first** on optics, resist and soimems: a low-mag survey, then a stage move.
8. **Wait one extra frame after scan or detector writes.**
9. **Treat the live sandbox as the only accepted benchmark** (the offline mock is "too kind").
10. **Dropped after testing:** the 3×3 spike filter, the balanced metric and final-lens alignment.
11. **Hold statuses should drive a decision layer:** retry, change field, or fall back to the provider. He assigns this to Jie and Yilong. It is not done.

## 5. Strengths and known limits

**Strengths**
- The safe sandbox guard.
- Careful paired methodology: the same seeded starts, a shuffled order, validity rules for references, and failures reported.
- A large set of live measurements with raw JSON and CSV kept.
- v2.1 is the only controller of his that aligns from far starts live.
- v2.2 fixes the line-focus trap in the one live case.
- Holds instead of false "ready" on pic.
- The specimen atlas gives per-specimen coating and alignability verdicts.

**Limits (his own statements)**
- One seed (11), stage centre only, 4–6 trials per cell.
- The reference is autoFocus/autoStig.
- Charging changes the specimen during a session.
- The v2.2 shipped walk is not live-validated; only the probe variant has 9 interim trials.
- v2.2 costs more frames than v2.1 (38–44 against about 30) and the most wall time.
- mems stig is weak, because the field has a single orientation.
- `find_structure` uses srot = 0 kinematics (`stageX += -(u - W/2)·pixel`) and ignores srot and stage rot.
- Nothing is run in a hunt context. Alignment accuracy is not linked to the hunt score.
- `DefectHuntAgent` does not read `last_result.status`, and the default agent still uses `ColumnCalibrator`.
- `PreparedCalibrator` needs a `LiveAlignmentSession`, not the agent's raw session.

## 6. Integration points and overlap with origin/nj/integration-v1

**How other code should call it.** Wrap the session, then align:

```python
live = LiveAlignmentSession(session)
res = PreparedCalibrator(remedy="lowvac" if coating_locked else "coat").align_column(live)
```

Then check `cal.last_result.status` / `.prep` / `.line_foci`.

For a cheaper alignment use `CoarseToFineCalibrator`, which has the same `align_column(session)` interface as `ColumnCalibrator`, so it plugs into `DefectHuntAgent(calibrator=...)`.

Standalone pieces:
- `specimen_prep.charging_guard(live)` and `coat(live)`
- `prepared_alignment.line_foci` and `stig_from_line_foci` with `LfaModel`
- `blur_orientation(img)`

Every call costs about 25–45 frames, so in a 150-action budget it should run once per specimen. That follows from his C5 finding.

**Branch state.** The merge base of nj/integration-v1 and main is 7109997, so the nj branch lacks 5613d48. It does not contain `coarse_to_fine_alignment.py`, `live_adapter.py`, `prepared_alignment.py` or `specimen_prep.py`. There are no textual conflicts: nj changed none of his files; nj adds `reffree_detector.py`, `scripts/bench_*` and `lab/`. A merge of main into nj only adds files.

**Same problem solved twice, with different constants or approaches (not judged unless the data says so):**

| Topic | Mengkun (main) | nj/integration-v1 | Note |
|---|---|---|---|
| Stigmator line-focus scale | `K_UM_PER_UNIT = 150` (taken from nj_cone); measured k 133–136 at \|A\| = 0.3, fit √((149\|A\|)² − 19²) | `nj_cone.py` `stig_um_per_unit: 150.0` ("page model"); s731 \|A\| 0.29 gave lines at ±44 µm (about 152) | Same constant, but his sandbox data shows 150 overestimates by about 10 % at 0.3 and more at small \|A\|. He kept 150, arguing the follow-up search absorbs the difference |
| Astigmatism direction | One frame: structure-tensor orientation, θ = 90° − φ/2, srot coupling 0 | `nj_cone`: ring scan of 12 stig settings at radius \|A\|, then 1-D scans, scored by lattice contrast | Two methods for one job; his saves frames where the field is isotropic. The cone lattice at 30k–60kx is not something he tested |
| Where and when to stigmate | Once, at ≥ 5000x, on an isotropic patch; carries over (±0.003) | `nj_cone` does coarse stig at 5000x and fine stig at 30k–60kx per run; patch-etched uses `stig_points: 0` | His C5 data (seed 11, cpu and mems) supports measuring once; it was not tested on metalens or at 30k+ |
| WD prior | `prior_offset_m = -90 µm` (atlas: -83 to -105, insect -416) | `focus_offset_um: -91.5` (asic s7/s11/s731, -90 to -93 at 2350x); nj_cone "wd − 84" | Consistent |
| Charging remedy | Coat (Au) if the frame is clipped; else low vac; guard never changes kV or spot. Measured 5 kV + spot 2, 2 kV or 60 Pa each stop insect charging | Hunts run at `hunt_hv 5500`, `hunt_spot 5` without coating; notes asic still charges at 5.5 kV spot 5 on every re-exposure | Different strategy. The data points are on different specimens (insect against asic), so they do not decide it |
| Drift | Measured 111–282 nm/s at a fixed +29° (seed 11); remedy is to coat; no correction code | `lab/recog/drift.py`: parses "charge drift X µm" from `panel.stageMeta`, estimates the direction from two frames, corrects the answer position | Complementary: his rates and fixed direction match nj's "fixed direction per session" model. He does not use `stageMeta` |
| Sandbox safety client | `src/sem_defect_hunt/sandbox.py` `SandboxClient` (HTTP-path blocklist, repo `.env`) | `lab/live/safe_client.py` `SandboxClient` (no start/submit routes, 10 rps limit, `~/nano_jacket/.env`, JSONL request log, closes only its own sandbox) | Two classes with the same name and different credential sources |
| Live session wrapper | `LiveAlignmentSession`: one extra frame after scan writes, +0.35 s margin, counts writes, requests and sim/wall time | `lab/live/live_session.py` (LabSession-compatible, action budget, logs charging and probeCurrent) | Both wrap a sandbox session; policies use nj's and alignment uses his |
| Timing model | About 0.43 s/request, 3 requests per frame (he cites nj `lab/timing.py`) | `time_model_sandbox_2026-12-15.json`: set 0.35–0.43 s, image 0.38 s, frameTime = pixels × (dwell + 0.63 µs), frame time charged | Consistent; he relies on nj's model |
| Stage and beam kinematics | `find_structure`: srot = 0 formula only. Measured stage +41 px/µm (content moves with the stage); bsY has the opposite sign | `kinematics.pixel_to_stage_delta(..., srot_rad=srot+rot)` (b3897a4) | Same sign at srot = 0. `find_structure` would be wrong under scan or stage rotation; it should call `kinematics.pixel_to_stage_delta` |
| Magnifications | Alignment at 10,000x (validated) and 2000x; survey 500x; stig only ≥ 5000x; coarse at mag/5 | Survey 2350x (tracks), 1000x (pads), 1650/2500x (gap), 150x (particle, patch, cone overview), cone measure 30,000x, coarse 5000x | His controllers are validated only at 2000x and 10,000x; nj's working magnifications are mostly outside that |
| Coating locked in cone-angle | Assumed (`remedy="lowvac"` "coating locked, e.g. cone-angle") | `nj_cone` / live_params do not mention coating | Confirmed in his practice runs (d7938e4: practice item 8, handover §4.8) |
| Focus on a charging field | Score wanders ±4 % at fixed settings; added `stig_revisit` | Track rehearsal: a bracket on a blank charging corner "only measures the charge" (0.28 → 0.08 over 5 frames); brackets now on fresh fields | Same phenomenon, different mitigation |

`reffree_detector.py` and `lab/recog/*` (detectors) do not overlap with his work. The only shared seam is `DefectHuntAgent(detector=..., calibrator=...)`.


## Update 16 Dec ~21:00: d7938e4 on `mengkun/v2.2-sandbox-validation` (not yet in main)

- `docs/alignment/v2_2_improvement_report.md`: live sandbox validation of v2.2 as shipped (walk + revisit), 10000x, far starts (defocus 100-300 µm, stigmator error 0.1-0.3), seed 11, cpu and mems uncoated, pic and insect Au-coated: success 19/21 (provider 7/21, v2.1 7/20, v2.2 probe 12/20), median focus error 2.3 µm, median stigmator error 0.032, line-focus starts 7/8, median 39 frames and 128 requests. Misses: 2 on mems (one dominant edge direction).
- Offline mock (36 starts): stigmator error < 0.06 in 34/36 (v2.1 27/36).
- Practice problems that could be started (track-short, gap-particle, cone-angle), never submitted: gap-particle aligned, cone-angle still fails (`report/practice/README.md`). Handover summary `report/handover/README.md`.
- New: `align_gun` when gunTransmission < 0.95, retries on transport errors, stigmators skipped below 5000x, `charging_guard` (expose, then coat, then low vacuum when coating is locked), `src/sem_defect_hunt/practice.py`.
- Correction from d7938e4: low vacuum (60 Pa) stops the charging **drift** (insect, sandbox), but does **not** remove charging **stripes**: on cone-angle 19-29 % of rows stay striped. Coating is locked in cone-angle (confirmed in practice).
- Handover advice: keep aperture alignment off (`aperture=True` is unvalidated); larger spot or BSE ≥ 20 kV on coated dark specimens; refocus after > 50 µm on a tilted stage; 6 practice problems untested. Run rules: 2 session slots per operator (sandbox and runs share them), no sandbox during a scored run (requests 0.5 → 1.7 s). v2.2 can report "ready" on striped frames (open).
