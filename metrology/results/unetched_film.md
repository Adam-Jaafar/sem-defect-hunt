# Unetched film side length (try-hunt-patch-unetched): SOLVED (first attempt)

**Answer:** side = **22.77 µm** (2.277e-5 m). Tolerance 3 %. The server marked it correct.

## Procedure
1. Restarted the practice run; setup (`go.py`) undid the start offsets and aligned the column from the panel meters (gun transmission 99 %).
2. At 100× the metalens chip was offset. I centred it using the corner marks (stage +1.64e-4, +2.78e-4 m) and adjusted brightness and contrast (`ov2.py`) → `images/unetched_ov2.png`.
3. The flat film square without pillars appears as a bright square inside the lens at pixel (490, 320); the larger square outside the lens is the test area. I moved to it at 800× → `images/unetched_un_a.png` (first exposure, pixel 155.0 nm, square ≈ 147 px across).
4. Measurement with `metrology.square_side` on 3 crops: side_x = 22.77 µm on all three crops, statistical u = 0.01 µm (≈ 50 row profiles, erf edge fits, 3·MAD rejection).
   A cross-check with a column-averaged profile gave 22.75 µm.

## Accuracy evaluation
- Method bias at ~147 px is < 0.1 % (synthetic Monte Carlo, see README).
- Scale: pixel = 0.127 m / 800 / 1024, with tilt 0 and scan rotation 0.
- side_y (vertical profiles) was rejected. Every vertical profile crosses the horizontal charging stripes, and charging drifts the beam along the slow scan axis, so the values scattered between 7 and 25.6 µm.
- The horizontal axis (fast scan) is immune to row-to-row offsets, so the fast-axis measurement was used.

## Lessons (charging on a glass/TiO2 metalens)
- Every rescan of an area increases charging. A second frame at 1500× was saturated, and the dosed field later showed as a dark rectangle.
- **Measure on the first frame of a fresh area.**
- Coating is refused in a challenge ("vent the chamber and take the sample out"). Low vacuum (50 Pa) + LVD and lowering HV to 2 kV reduced the saturation but did not recover the square's contrast once the area had charged.
