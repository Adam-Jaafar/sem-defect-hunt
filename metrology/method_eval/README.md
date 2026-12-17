# Method evaluation: particle sizing, per-case method choice, geometry-based selection

These scripts produce two reports:
- `../results/method_per_case_report.pdf`: the best of 8 sizing/centring methods for each Virtual SEM practice case.
- `../results/method_performance_report.pdf`: how good each method is across the cases, compared with the automatic geometry-based selection.

## Methods (`../metrology.py`)
- `particle_size(im, p)`: outer-edge (rim to background) erf points on 180 rays, then a robust circle or ellipse fit.
  On the real practice particle it gave 9.971 um against the accepted 9.976 um, with 0.02 % repeatability.
- `CASE_METHOD` and `measure_target(case, im, p, polarity, auto=True)`: the per-case method table, and a dispatcher that measures a case with it.
- `classify_shape`, `target_mask`, `rect_sides` and `auto_measure`: the geometry-based selection. It uses OpenCV features (findContours circularity, minAreaRect aspect, convexHull solidity, approxPolyDP corners with ~90 deg angles, matchShapes, fitLine) and then dispatches:
  - circle -> outer-edge circle fit;
  - ellipse -> outer-edge ellipse fit;
  - square/rectangle -> rotated-rectangle erf side profiles;
  - line -> fitLine axis and blurred-box width;
  - irregular -> half-way mask area and Feret widths.
- `AUTO_RESULTS`: the scores of the geometry-based selection on the practice frames.

## Scripts
| script | purpose |
|---|---|
| psize_benchmark.py | 8 sizing algorithms; synthetic SEM particle generator (rim, shading, shadow, blur, noise, dashes) |
| real_psize.py | the 8 algorithms on the 3 real frames of the particle-size practice case |
| all9.py | the 8 methods on the saved frames of every practice case; score = error / tolerance against the accepted result -> all9.json |
| auto_eval.py | the geometry-based auto_measure on the same frames -> auto_eval.json |
| mpc_report.py | builds method_per_case_report.pdf |
| perf_report.py | builds method_performance_report.pdf |

## Data and paths
The scripts read the run frames from `/tmp/p/` (the local SEM run folder) and the metrology module from `/tmp/sdh/metrology`.
The practice frames are not committed. Adjust these paths to rerun.
No challenge ground truth was used: references are the accepted practice answers (positions are known only within the tolerance).

## Headline results (score < 1 = within tolerance)
- AUTO (geometry): 8/8, median 0.07.
- halfmax_area: 6/8. feret_mean: 6/8. otsu_area: 4/8. outer_ellipse: 4/8. outer_circle: 4/8 (most accurate on round particles). radial_erf: 3/8. ransac_ellipse: 3/8. hough: 2/8.

Caveats: one frame per case (three for particle-size); 6 of 8 scores test centre-finding only; the second rectangle side was unreliable on charging/cropped frames.
