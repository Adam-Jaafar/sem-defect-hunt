# Olivia (metrology) and Yichen (JEPA / U-Net, V8): what is on GitHub

Clone: Adam-Jaafar/sem-defect-hunt, fetched 2026-12-16. Everything here comes from `git show` / `git log` / `git merge-tree`. Nothing was run.

## Olivia Zhang: metrology

### Branches and how they relate
- `origin/claude/metrology-accuracy-2026-12-15` (8ed7c53) has 3 commits on top of main's merge-base 7109997. It adds the `metrology/` folder and changes no existing file.
- `origin/claude/metrology-report-2026-12-15` (4246829) is the accuracy branch plus 1 commit: `metrology/make_report.py` and `metrology/results/metrology_report.pdf`.
- `origin/olivia/metrology` (8ca8ed5) is the newest. It merges PR #4 (accuracy) and PR #5 (report), and its tree is identical to the report branch (tree 7366109). **Use `olivia/metrology`. The other two are subsets.** None of them is merged into origin/main yet.

### 1) What was built (metrology/, 38 files)
- `metrology/metrology.py` (340 lines; numpy, cv2, scipy, optional skimage) is the core. It needs no network or key. Units are SI; the pixel size comes from `pixel_size(mag, hfw)` = hfw/width, with hfw = 0.127 m/mag.
  - `edge_fit`: erf edge fit. The edge is the 50 % point.
  - `particle_diameter(im, p)`: 72 radial erf edges plus a least-squares circle refit. Returns diameter, u, Feret min/max, roundness and centre.
  - `square_side(im, p)`: row and column erf profiles with 3·MAD rejection. Returns side_x, side_y and their u.
  - `gap_width`.
  - `shape_descriptors(im, p, tilt=…)`: sub-pixel area, equivalent-circle diameter, Feret, ellipse, circularity.
  - `defect_dimensions(im, p, polarity, tilt, psf_sigma)`: crack length (skeleton) and width (blurred-box fit with σ fixed).
  - `line_angle` / `angle_between` with tilt correction.
  - Sidewall functions: `sidewall_angle(w, h)` = atan(w/h); `ring_radii` → `sidewall_angle_topdown(r_top, r_bottom, h)`; `sidewall_angle_tilted(w_near, w_far, t)`; `sidewall_angle_near_wall(w_near, h, t)`; `height_from_tilt`.
  - `synth` / `synth_shape` and `evaluate` / `evaluate_extended`: Monte Carlo on synthetic frames.
- Live pipeline: raw REST client `metrology/sem.py`.
  - Reads `SEM_KEY` at import (KeyError if unset) and opens `log.jsonl` in the cwd.
  - Calls `/v1/challenges/{id}/start` and `/submit` directly. It is not sandbox-guarded.
- Other live modules:
  - `align.py`: gun tilt/shift from the transmission meter, aperture and stigmator by a 3-point solve.
  - `agent.py`: DoG focus metric `s2` with a parabola sweep, then `setup`, `zoom_on` and `solve(cid, submit)`.
  - `nav.py`: px → stage, ΔX = −(u−512)·p.
  - `blobs.py`, `big.py`, `findround.py`, `tiles.py`: classical blob detection and serpentine tiling.
  - `meas.py`, `un_meas.py`: runners.
- `metrology/unet.py`: a 3-class U-Net. It is written but **never trained**.
- Entry points:
  - Offline: `python metrology/eval_accuracy.py --n 5 --seed 0` and `python metrology/make_report.py`.
  - Live: `python metrology/agent.py run <challenge-id> [--submit]`.
- Docs: `metrology/README.md`, `metrology/METHODS.md`, `metrology/results/accuracy_eval.md`, `metrology/results/unetched_film.md`.

### 2) Tested where, numbers
- **Offline (synthetic only)**: Gaussian PSF σ = 2.5 px, noise 0.08, 300 scan dashes, 5 seeds per case (`results/accuracy_eval.md`):
  - Disk diameter: −1.11 % / 1.23 % (bias / sd) at 30 px; −0.28 % / 0.24 % at 60 px; −0.09 % / 0.03 % at 120 px.
  - Square side: ≤ 0.23 % / 0.93 %.
  - Gap width: ≤ 0.03 % at 60 px.
  - Crack width: unusable below about 12 px (+21 % / −7 % bias, sd up to 85 % at 4 px); −0.7 % / 2.6 % at 12 px.
  - Top-down sidewall ring: −1.28 % / 1.28 %.
  - Tilted-sidewall formulas were only checked as an analytic round trip (0 %).
  - No simulator frames and no ground truth were used: METHODS.md says so explicitly.
- **Live server, practice challenges (score 0)**, from the 4 submits in `metrology/logs/actions.jsonl`:
  - try-hunt-particle-find: solved on the 2nd try at (518.64, −382.27) µm. The 1st try was rejected as "target not sharp" (focus metric).
  - try-hunt-patch-unetched: solved on the 1st try, side 22.77 µm. It used fast-axis profiles only; the slow axis scattered from 7 to 25.6 µm from charging.
  - try-hunt-particle-size: rejected, "value out of tolerance" with 2.93 µm. A debris chunk was measured, not the target.
  - Other tasks were not attempted. One unetched run died on the 600 s budget during server outages.

### 3) Strengths and limits
- Strengths:
  - Clean, documented, pure-function measurement library with uncertainties.
  - Rule: make the target ≥ 60 px across, measure at tilt 0, read hfw from the same frame.
  - 2 accepted live answers.
  - Good charging lesson: measure on the first frame of a fresh area, along the fast axis.
- Limits:
  - Edges are the 50 % erf point, validated only on Gaussian-blurred synthetic disks. Our `lab/recog/particle.py` finds the half-level diameter reads 2–12 % low on the simulator's icosahedral particles, and `particle_diameter` has no such correction.
  - The sidewall formulas assume real 3D geometry. Our `lab/recog/cone.py` notes the simulator draws pillars as a height map, so the tilted outline formulas have nothing to fit, and the top-down ring model is uncalibrated against the simulator.
  - Detection is weak (simple blobs) and the agent is not budget-aware.
  - Not sandbox-guarded: it submits.

### 4) Integration (decision agent → measurement)
- Call `metrology.<fn>(crop: float image 0..1, p: m/px, …) -> dict`.
  - Example: `particle_diameter(crop, p)` returns `{diameter, u, feret_min, feret_max, area_eq, roundness, n, centre}`.
  - `square_side` returns `{side_x, side_y, u_x, u_y, side}`.
  - `defect_dimensions` returns `{length, width, u_width, area, orientation}`.
- Inputs are a pre-centred crop and the pixel size. There is no ok/abstain flag. The caller must check u and n.
- Do not import `sem.py`, `agent.py` or `align.py` in our runtime: they have key and network side effects at import.

## Yichen Yang (yyang3025-max): `origin/yyang3025/jepa-unet`

### Branch
- 19 commits, 2026-12-15 16:38 → 2026-12-16 03:09 UTC. 206 files, +33,238 lines.
- Based on **9c8d839 (the initial commit)**, older than main's PR #3/#6 merges. Not merged.
- Contents:
  - `benchmarks/nine_tasks/`: V3 benchmark plus the JEPA / U-Net studies.
  - `benchmarks/nine_tasks/V8/`: a vendored full copy of the package as `V8/src/sem_defect_hunt/{v5,v6,v7,v8}`, 37 test modules, docs, `SEM_Agent_V8_Report.pdf` and `SEM_Agent_V8_Source.zip`.
  - Changes to the root `README.md`, `src/sem_defect_hunt/agent.py` and `tests/test_alignment_and_detector.py`: submit removed, sandbox-only guard added.

### 1) What was built: four generations
- **V3, `benchmarks/nine_tasks/` (offline benchmark on generated 96×96 tiles)**
  - `model.py`: a tiny U-Net (encoder widths 8/16/32/48, 3 downsamplings, 8 task heads, focal + Dice loss).
  - A masked JEPA with an EMA teacher, on the same encoder. It is pretrained on 2,048 unlabeled pairs over 1,200 updates, then gets a ranking head over 500 updates.
  - 3,584 supervised fields; seeds 17/29/43.
  - Training data come from the `scenes.py` renderer (8 tile families) and are synthetic.
  - The "Intent + SADL" revision (`REVISION.md`) adds a task-conditioned 4-tile choice.
  - V3 fixed: the JEPA guide ranks 4 previews, then the pretrained U-Net localizes, then geometry checks run.
- **V5, `V8/src/sem_defect_hunt/v5/`**
  - Detectors: `vision.py` TinyUNet (2-channel 4×4 mean/max pooled input) and `jepa.py` (dilated context encoder plus heatmap readout, joint masked-latent loss).
  - Trained (`train_unet.py`, `train_jepa.py`) on the "500-target Reveal archive": 350/75/75 targets, crops of earlier detector frames.
  - Weights and metrics are **not in git** (excluded).
  - `experts.py`: task heuristics. `instrument.py`: live client.
- **V6**: `optics.py`, a context model, Q-learning (`rl.py`, `train_rl.py`) and `refined.py`.
- **V7 and V8 are classical**: V8 README says "runs without trained weights".
  - V7: per-task `detect(gray, pixel_um, task) -> {accepted, x, y, value?, unit?, reason}` in `v7/particles.py`, `wires.py`, `arrays.py`, `soi.py`, and `v8/gap.py`, `track.py`, `patches.py`.
  - V8 controller: `v8/controller.py` `Agent(v7.Agent)`. It aligns the source from log-transmission peaks (`v8/adjust.py` autocontrast and focus/stig probes) and requires a repeat-exposure agreement check.
  - Entry point: `python -m sem_defect_hunt.v8 --practice --tasks N --out DIR`. It prompts for a key; the default operator is "SEM_JEPA_Yichen", team "Nano_jacket".
- Data and acquisition tools:
  - `V8/benchmarks/sandbox_data/`: 42 sandbox frames, 457 crops, 11 particle masks, 1,034 pillar-top patches. `particle_pilot.py` is a U-Net trained on **3** close-ups and validated on 8.
  - `V8/benchmarks/widefield/`: an offline engine (hack.html in Chromium) collector, 300 seeds × 9 tasks, with reference labels.

### 2) Tested where, numbers
- **V3, offline synthetic, 900 positives / 900 controls** (`V3.md`):

  | Method | Passes | False alarms |
  | --- | --- | --- |
  | U-Net | 829 | 68 |
  | JEPA V2 | 835 | 56 |
  | V3 fixed | 894 | 2 |

  - V3 fixed on the confirmation set: 897/900.
  - Inserted-target transfer onto 32 archived sandbox fields: 158/160. These are synthetic targets pasted into real frames.
  - Live paired acquisition failed: HTTP 503, timeout.
- **V8, offline engine, 1 fresh specimen per task**: 9/9 within local tolerance (report p.5).
  - Example errors: particle 0.059 µm, diameter 0.9 %, film 0.003 %, taper 4.07 %.
  - Extra taper runs: 5/6 within 10 % (max error 13.1 %). Gap: 10/12 archived views.
- **V8, live practice (9 zero-point runs, 251 scans, 0 answers submitted, all given up)**:
  - 7/9 produced candidates. Film and taper were withheld.
  - Client time: 50–186 s per task, 998.7 s total. Scans: 12–54 per task.
  - Tasks 1, 4, 5, 6, 8 and 9 were modified mid-run.
  - Accuracy on the server is unknown. This matches his chat remark ("offline good, sandbox bad").
- **Cross-check against Olivia's graded answers (same practice tasks)**:
  - V8 particle-find candidate (519.59, −381.63) µm is 1.15 µm from Olivia's accepted (518.64, −382.27). It would very likely pass.
  - V8 film consensus 21.18 µm (21.16 / 21.18 / 21.28) vs Olivia's accepted 22.77 µm: **−7.0 %**, so it would very likely fail the 3 % tolerance. This shows a systematic edge-definition offset in `v8/patches.py` / V7 square fit.
  - V8 particle diameter 4.39 µm vs Olivia's rejected 2.93 µm. Different objects; the truth is unknown.

### 3) Strengths and limits
- Strengths:
  - Very complete live controller (source alignment, autocontrast, focus/stig probes, repeat-agreement checks, abstention).
  - Detailed timing per step.
  - Large reusable datasets: the widefield set has labels from the offline engine.
  - Honest documentation.
- Limits:
  - The learned models (JEPA/U-Net) were validated only on synthetic tiles or 11 Reveal labels. No sandbox accuracy.
  - V8 drops them entirely.
  - The taper uses a twin-specific empirical factor:
    - α = atan(3.54·w₈₀₋₂₀/0.60 µm), with a 6.15 nm span bias (`v7/edge_taper.py`, `v7/taper_calibrated.py`);
    - only valid at 5.5 kV ETD, a 5.6 µm field and focus offset 82.32 µm;
    - it failed live (no resolved lattice).
  - The film fit reads about 7 % small on the live practice specimen.
  - 33 k lines and a duplicate package make it heavy to adopt.

### 4) Integration
- The cleanest reusable unit is the V7/V8 per-task `detect(gray: uint8 HxW, pixel_um: float, task: str) -> dict(accepted, x, y, [value, unit], reason, [refine])`.
  - Task names: particle, particle_diameter, open_track, short_circuit, …
  - x and y are pixels.
  - Convert to stage with `v7/controller.centered()`, which uses the focus-corrected pitch `calibrate()`: pixel·(1 + (wd − focus)/0.04 m).
- V3/V5 models need weights that are not in the repo.

## 5) Overlaps and conflicts

### Same problem solved twice (or three times)
- **Sidewall / cone angle**: all three use the same model, tan θ = run/h with h = 0.6 µm, but with different calibrations.
  - Ours, `lab/recog/cone.py` on nj/integration-v1:
    - `ring_width` is a top-down "plateau + annulus, blurred" fit. It is the same idea as Olivia's `ring_radii` → `sidewall_angle_topdown`.
    - The live estimator `cone_angle` uses `CONE_CAL` (w1090 slope 2.1812, rim_band 1.3885), calibrated on 12 engine seeds, BSE, 5.5 kV, about 30000× (pixel 3.5–4.8 nm). LOO RMS 10.4 %.
  - Yichen: ETD, 80–20 width × 3.54 − 6.15 nm, 5.6 µm field (pixel about 5.5 nm).
  - Olivia: uncalibrated 50 % / ring geometry plus tilted formulas. The simulator's height-map pillars make the tilted formulas unusable.
  - Pick one (ours). The others give at most a cross-check on detector choice: BSE vs ETD.
- **Particle sizing**:
  - Olivia: 50 % erf mean diameter, no correction.
  - Ours, `lab/recog/particle.py`: edge diameter / `EDGE_TO_TRUE` = 0.979 (BSE) or 0.989 (ETD). We note the half-level reads 2–12 % low.
  - Yichen V3: synthetic median correction ratio 0.9421. V7: equal-area diameter of the rim.
  - Different constants. Only ours is calibrated against the simulator's particle_d.
- **Film side (patch-unetched)**:
  - Olivia's `square_side` gave 22.77 µm (graded correct).
  - Yichen's V8 square gave 21.18 µm (≈ −7 %).
  - Ours: `lab/recog/square.py` (texture vs level edge).
  - Olivia's accepted value is the only ground truth we have: regress `square.py` against it.
- **Pixel scale**:
  - Olivia and ours: hfw = 0.127/mag, centre (512, 384).
  - Yichen: adds a focus-offset factor 1 + (wd − focus)/40 mm (about 0.2 % at an 82–88 µm offset) and a half-pixel centre, (x + 0.5 − w/2).
  - Small, but it is a different constant.
- **Column alignment / focus**: all overlap with main's v2.2 `prepared_alignment.py`.
  - Olivia: `align.py` and the DoG focus metric.
  - Yichen: `v8/adjust.py` and log-transmission peak fits.
- **Detection**: our `reffree_detector.py` / `lab/recog/*` cover the same tasks as Yichen's V7/V8 `detect()` functions.
  - Overlapping tasks: track-crack, track-short, gap-particle, pad-crack, patch-etched, particle-find.
  - Both are classical. His have repeat-agreement logic; ours have sandbox-measured snr thresholds.
- **Sandbox guard**: Yichen's `agent.py` refuses any session whose `.challenge` is not None, or that has no such attribute. Main already has `src/sem_defect_hunt/sandbox.py` (SandboxClient). The two guard designs are redundant, and Yichen's would reject wrapper sessions without a `.challenge` attribute.

### Textual conflicts (`git merge-tree --write-tree`)
- `olivia/metrology` (and both claude/metrology-* branches) into nj/integration-v1: **clean** (exit 0). It is a new `metrology/` folder only.
- `yyang3025/jepa-unet` into nj/integration-v1: **1 conflict**, `src/sem_defect_hunt/agent.py` (exit 1).
  - The same conflict appears against origin/main and against olivia/metrology.
  - Cause: his branch is based on the initial commit. He removed submit, added `PracticeSession`, and changed `HuntResult`. Main added `_image_rotation` and srot+rot in the same hunks.
  - `README.md` and `tests/test_alignment_and_detector.py` auto-merge.
- Packaging hazard: `V8/pyproject.toml` declares the same distribution name `sem-defect-hunt` with its own `src/sem_defect_hunt`.
  - It diverges from main's package: 81 files, +15,360 / −2,466.
  - `pip install -e` of both in one environment shadows one with the other.
