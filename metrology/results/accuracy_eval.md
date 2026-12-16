# Offline accuracy evaluation (synthetic, seeded)

Command: `python metrology/eval_accuracy.py --n 5 --seed 0`. 5 seeds per case; truth in pixels (p = 1).
Default image: 1024x768, blur sigma 2.5 px, Gaussian noise 0.08 (contrast 0.4), 300 scan dashes, 4x supersampled truth, unless stated.

## Original methods (metrology.evaluate)

| kind | true px | mean | bias % | sd % |
|---|---|---|---|---|
| disk | 30 | 29.67 | -1.11 | 1.23 |
| disk | 60 | 59.83 | -0.28 | 0.24 |
| disk | 120 | 119.89 | -0.09 | 0.03 |
| disk | 240 | 239.99 | -0.01 | 0.04 |
| square | 30 | 30.07 | +0.23 | 0.93 |
| square | 60 | 60.03 | +0.04 | 0.40 |
| square | 120 | 119.95 | -0.05 | 0.11 |
| square | 240 | 239.94 | -0.03 | 0.06 |
| gap | 30 | 30.00 | -0.01 | 0.15 |
| gap | 60 | 59.98 | -0.03 | 0.04 |
| gap | 120 | 120.03 | +0.02 | 0.01 |
| gap | 240 | 240.04 | +0.01 | 0.01 |

## Extended methods (metrology.evaluate_extended)

| method | quantity | case | true | mean | bias % | sd % |
|---|---|---|---|---|---|---|
| shape_descriptors | feret_max (ellipse major) | a=60, b=30 | 60 | 59.58 | -0.71 | 0.77 |
| shape_descriptors | feret_min (ellipse minor) | a=60, b=30 | 30 | 30.34 | +1.13 | 1.34 |
| shape_descriptors | area (ellipse) | a=60, b=30 | 1414 | 1399 | -1.07 | 0.88 |
| shape_descriptors | feret_max (ellipse major) | a=120, b=60 | 120 | 119.8 | -0.15 | 0.47 |
| shape_descriptors | feret_min (ellipse minor) | a=120, b=60 | 60 | 60.71 | +1.19 | 0.39 |
| shape_descriptors | area (ellipse) | a=120, b=60 | 5655 | 5637 | -0.32 | 0.38 |
| shape_descriptors | feret_max (ellipse major) | a=240, b=120 | 240 | 240.1 | +0.06 | 0.20 |
| shape_descriptors | feret_min (ellipse minor) | a=240, b=120 | 120 | 120.8 | +0.69 | 0.19 |
| shape_descriptors | area (ellipse) | a=240, b=120 | 2.262e+04 | 2.259e+04 | -0.11 | 0.09 |
| defect_dimensions (sigma self-estimated) | crack width | length=300, width=4 | 4 | 3.706 | -7.34 | 85.25 |
| defect_dimensions (sigma known = 2.5 px) | crack width | length=300, width=4 | 4 | 4.837 | +20.91 | 15.36 |
| defect_dimensions (sigma self-estimated) | crack width | length=300, width=8 | 8 | 7.574 | -5.33 | 15.25 |
| defect_dimensions (sigma known = 2.5 px) | crack width | length=300, width=8 | 8 | 8.39 | +4.87 | 2.76 |
| defect_dimensions (sigma self-estimated) | crack width | length=300, width=12 | 12 | 11.91 | -0.72 | 2.60 |
| defect_dimensions (sigma known = 2.5 px) | crack width | length=300, width=12 | 12 | 12.11 | +0.94 | 1.40 |
| defect_dimensions (sigma self-estimated) | crack width | length=300, width=16 | 16 | 15.95 | -0.31 | 0.89 |
| defect_dimensions (sigma known = 2.5 px) | crack width | length=300, width=16 | 16 | 16.02 | +0.14 | 0.70 |
| defect_dimensions (sigma self-estimated) | crack width | length=300, width=32 | 32 | 32.03 | +0.08 | 0.22 |
| defect_dimensions (sigma known = 2.5 px) | crack width | length=300, width=32 | 32 | 32.03 | +0.08 | 0.19 |
| defect_dimensions | crack length | length=300, width=8 | 300 | 300.7 | +0.25 | 0.22 |
| shape_descriptors (tilt-corrected) | eq_diameter (disk, tilt) | a=120, b=120, tilt=0.0 | 120 | 119.9 | -0.11 | 0.05 |
| line_angle (tilt-corrected) | in-plane angle [rad] | a=500, b=200, tilt=0.0 | 0.6 | 0.6052 | +0.87 | 1.15 |
| shape_descriptors (tilt-corrected) | eq_diameter (disk, tilt) | a=120, b=120, tilt=0.35 | 120 | 119.9 | -0.12 | 0.08 |
| line_angle (tilt-corrected) | in-plane angle [rad] | a=500, b=200, tilt=0.35 | 0.6 | 0.6026 | +0.43 | 1.90 |
| shape_descriptors (tilt-corrected) | eq_diameter (disk, tilt) | a=120, b=120, tilt=0.7 | 120 | 119.8 | -0.14 | 0.08 |
| line_angle (tilt-corrected) | in-plane angle [rad] | a=500, b=200, tilt=0.7 | 0.6 | 0.6056 | +0.93 | 1.31 |
| ring_radii -> sidewall_angle_topdown | sidewall angle [rad], h=60px | a=200, b=160 | 0.3218 | 0.3176 | -1.28 | 1.28 |
| particle_diameter (quality sweep) | diameter, 120 px disk | a=120, b=120, blur=1.5, noise=0.04 | 120 | 120 | -0.04 | 0.02 |
| particle_diameter (quality sweep) | diameter, 120 px disk | a=120, b=120, blur=2.5, noise=0.08 | 120 | 119.9 | -0.09 | 0.03 |
| particle_diameter (quality sweep) | diameter, 120 px disk | a=120, b=120, blur=4.0, noise=0.15 | 120 | 119.9 | -0.10 | 0.47 |
| particle_diameter (quality sweep) | diameter, 120 px disk | a=120, b=120, blur=6.0, noise=0.25 | 120 | 118.4 | -1.33 | 0.36 |
| sidewall_angle_tilted + height_from_tilt (analytic) | alpha [rad] | tilt=0.35 | 0.6 | 0.6 | -0.00 | 0.00 |
| sidewall_angle_tilted + height_from_tilt (analytic) | alpha [rad] | tilt=0.52 | 0.8 | 0.8 | -0.00 | 0.00 |
| sidewall_angle_near_wall (analytic, far wall hidden) | alpha [rad] | tilt=0.35 | 0.1 | 0.1 | -0.00 | 0.00 |
| sidewall_angle_near_wall (analytic, far wall hidden) | alpha [rad] | tilt=0.7 | 0.05 | 0.05 | +0.00 | 0.00 |
