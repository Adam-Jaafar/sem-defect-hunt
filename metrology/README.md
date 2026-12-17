# Measurement & metrology (Olivia) — Virtual SEM defect hunt

This branch adds only the new folder `metrology/`. It does not change any existing file.

## What this covers
1. **Metrology core** (`metrology.py`): sub-pixel edge metrology with uncertainty.
   - `edge_fit`: fits an error function to an edge profile and returns the edge position, edge blur σ and the fit uncertainty.
   - `particle_diameter`: radial erf edges at 72 angles plus a least-squares circle refit of the centre. Returns the mean diameter, Feret min/max, the equivalent-area diameter, roundness and u(d) = 2·sd(r)/√n.
   - `square_side`: many row and column profiles across a square or patch (for example the unetched film), with robust 3·MAD outlier rejection. Returns side x/y with standard errors.
   - `gap_width`: the distance between two facing edges (electrode gap or finger gap).
   - `sidewall_angle`: α = atan(w_proj / h), using the projected sidewall width at 0° tilt (the pillar height h = 0.6 µm is given in the brief).
   - Calibration: pixel = hfw / width, with hfw = 0.127 m / mag (API docs). Measure at stage tilt 0, or divide by cos(tilt) along the tilt axis.
   - Preprocessing: a 3×3 median filter (to remove scan-line dashes) and row-offset removal.
2. **Accuracy evaluation**: `evaluate()` runs a Monte Carlo on synthetic SEM images with known truth (4× supersampled geometry, Gaussian blur σ = 2.5 px, noise 0.08, 300 dash artifacts, 5 seeds per size).

| object | 30 px | 60 px | 120 px | 240 px |
|---|---|---|---|---|
| disk diameter, bias / sd | −1.11 % / 1.23 % | −0.28 % / 0.24 % | −0.09 % / 0.03 % | −0.01 % / 0.04 % |
| square side | +0.23 % / 0.93 % | +0.04 % / 0.40 % | −0.05 % / 0.11 % | −0.03 % / 0.06 % |
| gap width | −0.01 % / 0.15 % | −0.03 % / 0.04 % | +0.02 % / 0.01 % | +0.01 % / 0.01 % |

   **Rule:** image the target at ≥ 60 px across before measuring. The method error is then < 0.3 %, well inside the 3–4 % tolerances of the challenges.
   This test does not include the scale error from focus, tilt or drift.
3. **Instrument pipeline that was used to produce real measurements**
   - `sem.py`: REST client (X-API-Key, retries on 429 and 503) and an action log in log.jsonl.
   - `align.py`: column alignment from the panel meters.
     - Gun tilt: one step, gt ← gt − xover vector.
     - Gun shift: parabola on log(transmission).
     - Aperture and stigmator centre: the wobble and modulation meters behave like k·|p − p*|, so a 3-point solve on f² gives the optimum.
   - Focus: band-pass (DoG σ 1.5/5 on a half-resolution, median-filtered image) sweep with a parabola fit. The plain Laplacian metric locks onto shot noise; this is how the first answer was rejected as "not sharp".
   - `nav.py`: pixel → stage moves, ΔX = −(u − 512)·p, ΔY = −(v − 384)·p.
   - Detection: `blobs.py`, `big.py` and `findround.py` (round, compact, non-repeating blobs; a uniqueness filter removes periodic etch holes). `tiles.py` does a serpentine tile scan that waits a full frame time per tile.
   - `agent.py`, `start.py`, `go.py`, `look.py` and `meas.py`: run drivers.
   - `unet.py`: a small U-Net (background / feature / defect). It is written but not trained.

## Results so far (practice challenges, 0 points)
| challenge | result |
|---|---|
| try-hunt-particle-find | **solved**. Round particle on the ASIC chip at stage (5.19e-4, −3.81e-4) m. Diameter ≈ 5.6 µm (113 px at 49.6 nm/px). The first try was rejected as "not sharp"; the second was accepted after the focus metric was fixed. |
| try-hunt-particle-size | not solved. MEMS die, 5×5 tile scan at 400×. The best candidate was an irregular 4.3 × 2.3 µm chunk (eq. d 2.93 µm), which the judge rejected as "value out of tolerance": it was debris, not the target. |
| try-hunt-patch-unetched | the first run ended with "time budget spent" while waiting on the server (worker outages). It has been restarted. |
| short circuit, electrode-gap particle | not started |

## Known issues / lessons
- The server worker kept going offline (`workers_online: 0`). Single calls stalled for minutes and ended a run through the wall-clock budget.
- After any change, wait at least one full frame time before reading the image, or the lower rows show the old position.
- Measure with the target ≥ 60 px across, at tilt 0, after a focus sweep at that magnification.
- The API key is read from the environment (`SEM_KEY`). It is never stored in the code.

Simulator: Virtual SEM by Diogo Aguiam and Joana Santos (INL).

## Extension: methods and accuracy evaluation (branch claude/metrology-accuracy-2026-12-15)
- New measurement functions in `metrology.py` (the original ones are unchanged):
  - `shape_descriptors`: particle size and shape;
  - `defect_dimensions` with `box_width_fit`: crack and defect length, width and area;
  - `line_angle` and `angle_between`: in-plane angles with tilt correction;
  - `sidewall_angle_topdown`, `sidewall_angle_tilted`, `sidewall_angle_near_wall`, `height_from_tilt` and `ring_radii`: sidewall angle and height;
  - `tilt_scale` and `pixel_size`: calibration;
  - `synth_shape` and `evaluate_extended`: synthetic truth images and the extended accuracy evaluation.
- Reproducible accuracy evaluation: `python metrology/eval_accuracy.py --n 5 --seed 0` → `results/accuracy_eval.md` and `.json`.
- Full documentation, minimum pixel spans and limits: `METHODS.md`.
