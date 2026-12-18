# Metrology methods: particle size, defect dimensions, angles, accuracy

Module: `metrology/metrology.py`. The original functions are unchanged (`edge_fit`, `particle_diameter`, `square_side`, `gap_width`, `sidewall_angle`, `synth`, `evaluate`); everything below was added after them.
The runners `meas.py` and `un_meas.py` are unchanged.
Evaluation: `python metrology/eval_accuracy.py --n 5 --seed 0` writes `results/accuracy_eval.{md,json}`. It is offline and seeded; two runs give byte-identical markdown.

## Units, calibration, assumptions
- **Units:** SI throughout. Lengths are in m and angles in rad; functions take the pixel size `p` in m/px. Pass `p=1` to work in pixels.
- **Pixel size:** `pixel_size(mag, hfw)` = hfw / width.
  - Prefer the server read-out `hfw`; otherwise use hfw = 0.127 m / mag (API docs).
  - Read `hfw` from the same frame you measure: a magnification change between the image and the read-out is a direct scale error.
- **Image axes:** scan rotation is assumed 0 (`srot = 0`), so image x and y are the scan axes.
- **Stage tilt (foreshortening):** a flat object on a stage tilted by t appears shortened by cos t along the tilt axis.
  - `tilt_scale(t, axis)` gives the factors that undo this.
  - `shape_descriptors`, `defect_dimensions` and `line_angle` accept `tilt` and `tilt_axis`.
  - The correction is valid for features lying in the surface plane. It does not apply to heights, which need the sidewall formulas.
- **Edge definition:** the 50 % point of an erf fit, and the half-way threshold for masks. Both are consistent with each other and with the evaluation truth (the geometric edge).
- **Preprocessing:** `denoise` applies a 3×3 median filter (removes scan-line dashes) and subtracts row offsets.

## Particle size and shape
- **`particle_diameter(im, p)`** (original): radial erf edges at 72 angles, with a least-squares circle refit of the centre.
  - Returns the mean diameter with u = 2·sd(r)/√n, Feret min/max and roundness.
  - Best for round particles.
- **`shape_descriptors(im, p, tilt=…)`** (new): for any compact particle or defect, measured on the half-way mask.
  - Area is sub-pixel: the object fraction of each boundary-band pixel comes from intensity.
  - Returns equivalent-circle diameter, Feret max/min (180 caliper directions) and the Feret angle.
  - Also returns ellipse major/minor axes and angle, perimeter, circularity 4πA/P², solidity and aspect ratio.

## Defect dimensions (non-circular)
- **`defect_dimensions(im, p, polarity, tilt, psf_sigma)`**: for cracks, scratches, line breaks and bridges.
  - Length: skeleton path length (follows curves) and the extent along the principal axis.
  - Width: profiles perpendicular to the principal axis at 40 positions.
    - Each profile is fitted with a blurred box (`box_width_fit`) whose blur σ is fixed.
    - σ is measured on the defect's end edges, or can be given as `psf_sigma`, for example from `edge_fit` on a large reference edge in the same frame.
    - Fixing σ avoids the width–blur degeneracy that makes the 50 %-edge distance overestimate narrow lines.
  - Also returns area and orientation, and the robust (3·MAD) mean width with u = sd/√n.
- **`square_side`** (patch side) and **`gap_width`** (electrode gap): original methods, unchanged.

## Angles
- **`line_angle(im, tilt)`**: dominant in-plane edge orientation (0..π).
  - Peak of a gradient-magnitude-weighted orientation histogram, refined within ±5°.
  - Foreshortening is corrected per pixel: tan θ_true = tan θ_img · (s_y/s_x).
- **`angle_between(v1, v2, tilt)`**: true angle between two in-plane image vectors.
- **Sidewall angle (measured from the vertical):**
  - **Top-down (tilt 0):** `ring_radii` → `sidewall_angle_topdown(r_top, r_bottom, h)`, α = atan((r_bottom − r_top)/h). This is the same as the original `sidewall_angle(w, h)`.
  - **Tilted, both walls visible (α > t):** `sidewall_angle_tilted(w_near, w_far, t)`, tan α = tan t·(w_near + w_far)/(w_near − w_far); the height cancels. `height_from_tilt` gives h = (w_near − w_far)/(2 sin t).
  - **Tilted, far wall hidden (near-vertical walls, α < t, the usual case for pillars):** `sidewall_angle_near_wall(w_near, h, t)`, α = atan((w_near/h − sin t)/cos t). This needs the height, for example 0.6 µm from the cone-angle brief.

## Accuracy evaluation (results/accuracy_eval.md)
Default synthetic frame: 1024×768, blur σ = 2.5 px, noise 0.08 against 0.4 contrast, 300 scan dashes, 4× supersampled truth, 5 seeds per case.

| measurement | minimum useful span | bias / sd at that span | at 2× span |
|---|---|---|---|
| particle diameter (round) | 60 px | −0.28 % / 0.24 % | −0.09 % / 0.03 % |
| square side, gap width | 30 px | ≤ 0.23 % / ≤ 0.93 % | ≤ 0.04 % / ≤ 0.40 % |
| Feret max / area (ellipse) | 120 × 60 px | −0.15 % / 0.47 %, −0.32 % / 0.38 % | ≤ 0.11 % / ≤ 0.20 % |
| Feret min | 60 px | +1.2 % (pixel-centre contour) | +0.7 % |
| crack width | 12 px (≈ 5σ) | −0.7 % / 2.6 % (σ self-estimated), +0.9 % / 1.4 % (σ known) | ≤ 0.3 % / ≤ 0.9 % |
| crack length | 300 px | +0.25 % / 0.22 % | — |
| in-plane angle, tilt 0–0.7 rad | strong edges | ≤ +0.93 % / ≤ 1.9 % | — |
| eq. diameter under tilt 0–0.7 rad | 120 px | ≤ −0.14 % / ≤ 0.08 % | — |
| sidewall angle, top-down ring | ring 20 px wide, h known | −1.3 % / 1.3 % | — |
| tilted-sidewall formulas | analytic round trip | 0.00 % | — |

**Below the minimum span:** at 4–8 px, crack widths are biased by +5 % to +21 % or vary by 15–85 %. A 30 px particle is biased by −1.1 % (sd 1.2 %). Image quality matters as well: at blur σ = 6 px and noise 0.25, a 120 px diameter is biased by −1.3 %. Raise the magnification so that the feature spans at least these values, and focus first.

**Rule of thumb:** make the feature ≥ 60 px across and a line ≥ 5σ wide, measure at tilt 0 (or pass the tilt), and read `hfw` from the same frame.

## Limits of the evaluation (not included in the numbers above)
- **Scale (calibration) error:** errors in `hfw`, magnification changes, the scan rotation axis, and nonlinearity of the stage or scan. These are 1:1 relative errors in every length.
- **Physical edge contrast:** real SEM edges are not ideal steps. SE edge brightening, charging (which distorts the slow-scan axis; see results/unetched_film.md) and shadowing can move the 50 % point.
  Prefer fast-axis (horizontal) profiles on charging samples.
- **Simplified synthetic images:** Gaussian PSF and Gaussian noise. There is no drift, no astigmatism and no 3D topography; sidewall rings are idealised.
- **Ground truth:** the truth here is synthetic only. No hidden SEM ground truth or challenge data was used.
  The one real-instrument check is the accepted unetched-film answer: 22.77 µm, within the 3 % tolerance (results/unetched_film.md).
