# particle_find_4016e56 — scored runner build 4016e56

Produced the team's best particle-find score: **959.92** (operator Olivia_Zhang, 17 December 21:40 EST, t 21.6 s, 21 actions).

Built from the scored runner e312037 (`jie_scored/`). Changes:
- particle-find: solver order `nj` first, then `spot`; up to 20 candidates (`max_candidates`).
- track hunts: aperture centring and a fast two-axis stigmator calibration with a final polish.
- cone-angle: 5000x adaptive search.
- stage moves are refused unless the target coordinates are finite; frame times are reused only when resolution, dwell and
  magnification are unchanged.

Run exactly as in the top-level README (`run_scored.py --practice`, `rehearse <hunt>`, or the scored menu).
