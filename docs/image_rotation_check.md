# Image rotation: scan rotation (srot) and stage rotation (rot)

Sandbox measurements on the `mems` specimen, 2026-12-15, at tilt 0. Shifts were measured by
template matching on 1024 x 768 frames.

## Result

A stage step D moves the image content by R(srot + rot) D / pixel, where R(a) = [[cos a, -sin a],
[sin a, cos a]] in pixel axes (u to the right, v down). To centre a feature at pixel offset
(du, dv), use D = R(-(srot + rot)) (-du, -dv) pixel.

| Check | Predicted by the model | Measured |
|---|---|---|
| srot 0.8, rot 0, mag 2000: +Y step of 60 px | (-44, 43) px | (-43.2, 41.9) px |
| srot 0, rot 0.612, mag 1000: +X step of 60 px | (49.1, 34.5) px | (49, 34) px |
| srot 0, rot 0.612, mag 1000: +Y step of 60 px | (-34.5, 49.1) px | (-34, 49) px |
| srot -0.665, rot 0.612: centring step of the previous formula | (-159.9, 60.2) px | (-160, 54) and (-159, 73) px (v is ambiguous along the edges) |

## Closed loop: centring a feature at (712, 444) px, srot -0.665, rot 0, mag 1000

| Rule | Image shift measured | Feature lands at | Distance from centre |
|---|---|---|---|
| previous `pixel_to_stage_delta` with the true srot | (-106, 180) px | (606, 624) | 258 px = 32.0 um |
| previous code on the server (srot read from readouts, which has no srot, so 0) | (-196, 74) px | (518, 520) | 136 px = 16.9 um |
| corrected rotation | (-200, -60) px | (512, 384) | 0 px |

The opposite sign R(-(srot + rot)) disagrees with every measurement by 74 to 257 px.

## Why it matters

* `readouts()` on the server has no `srot` key, so `ro.get("srot", 0.0)` is always 0 and the
  agent centred without any rotation. `srot` is readable with `session.get()`, and `rot` is in
  `readouts()["stage"]["rot"]`.
* Every scored challenge starts rotated. srot + rot at the start, wrapped to +-180 degrees, is
  between 48 and 180 degrees in absolute value. It is above 90 degrees in 7 of the 9 hunts, so
  centring without the rotation moves the stage away from the target.
