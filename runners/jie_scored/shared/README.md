# Nano_jacket share: cone angle network C and MEMS reference frames (17 Dec 2026)

Shared on request of the team. The same loader is `lab/recog/cone_net.py`; the policy reads the weights path from
`angle_net` in `lab/data/live_params.json` (set to the team-server copy; this file is identical).

## angle_net/ (angle_net_C_best.pt, cone_net.py)

A small ResNet (1-channel input, 4 stages of 64-512 channels, two outputs: angle in degrees and log sigma) that reads
the cone sidewall angle from 30000x frames of the metalens test area.

- Trained on frames from the public simulator, run offline with our own seeds (1239 seeds, 12 frames each). The
  validation seeds were never trained on.
- Engine check: on 96 hunts of our cone policy, using their saved frames, it was within 10 % on 85, against 74 for our
  ring-model formula. Paired score difference +0.173 +- 0.036.
- Live practice: it agreed with all three correct answers (5.10, 9.55, 6.90 deg). Two later practice runs answered
  with it were both judged correct.

How to call it (CPU is fine, a few seconds for 12 frames):

```python
from shared.angle_net.cone_net import estimate   # or lab.recog.cone_net; needs torch and numpy
angle_rad, mean_log_sigma, n = estimate("shared/angle_net/angle_net_C_best.pt", frames)
```

`frames` is a list of 768 x 1024 uint8 images (16-bit frames: divide by 257) at about 30000x on the pillars, in
focus. We pass the last 12 frames of the fine-focus and measure phases. The answer comes from the 8 frames the network
is surest about. We use it only when `mean_log_sigma <= -1.0`, and otherwise keep the formula. On sandbox frames with
0 deg pillars it reads about 0 deg with low sigma; on one unclear field it read 4.4 deg with a high sigma, so the gate
fell back to the formula.

Caution: the network judges the angle, not focus or "sharpness". A run that fails the sharpness check needs the
focus/stigmator steps fixed first.

## mems_s7_reference/

Sandbox frames (MEMS specimen, sandbox seed 7) at the particle hunt's start settings: an overview at 100x, then a 3 x 4
grid at 300x (stage x -400/0/+400 um, y -450/-150/+150/+450 um), each with ETD and with BSE (files 001-026); plus a 3 x 3
grid without the hunt settings and a 150x BSE frame (027-038). The file names give the detector, magnification and stage
position.

Our particle policy (`lab/policies/nj_particle.py`, `mask_atlas` / `specimen_masks`, spec
`<dir>/mems_s7::hunt_{det}_m300`) uses the hunt_* frames as a layout reference. A bright blob found at the same place
in the reference is a layout feature, not a loose particle. It is used only when the survey frame is identified as
MEMS.
