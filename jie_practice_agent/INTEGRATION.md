# What is new in version 2 (build bb22c08)

Version 1 (6b37015) finished one nine-task practice round with eight correct answers. The only failure was cone-angle. Version 2 was right in two separate cone-angle runs and in two full rounds of all nine tasks (18 of 18), all with the same build. No scored run was made.

## Integrated files

The [shared directory from Yilong](https://github.com/Adam-Jaafar/sem-defect-hunt/tree/239d18ad5ca0fd06dd315684bca46487aa1662b7/shared) supplied Network C and 38 images. All 41 originals were verified against Git blob identities. The main package includes a 16-bit ONNX conversion, the OpenCV loader and the upstream README. The upstream README describes the source PyTorch version. No torch dependency is required here. The maximum difference between the two network implementations on the four archived sequences was 0.000474 degrees.

The runner accepts zero-point practice only. It submits at most one distinct answer per run. The old option for sending extra diameter guesses was removed. The particle-size code is unchanged from build 742d344, which was right and sure in both of its particle-size runs.

## Cone validation

| Saved run | Previous behavior | Network on eligible frames | New answer on archived frames |
|---|---|---|---|
| 02:41 | 5.28° accepted | 4.95° | 4.95° supported in range |
| 10:15 | No answer, 79.7 nm | 10.53° | 14.63° uncertain |
| 10:35 | No answer, 66.9 nm | 10.52° | 11.96° uncertain |
| 12:58 | 12.06° clipped to 10° and rejected | 10.25° | 11.58° uncertain |
| 14:00 | 6.97° accepted | 6.97° | 6.97° supported in range |
| 14:07 | 4.88° rejected | 4.14° | 4.14° uncertain |

These are offline replays of saved frames. Four runs were then made live with this build:

| Run | Formula | Width law | Network | Sent | Server |
|---|---|---|---|---|---|
| 14:20 | 11.06° | 10.09° | 10.33° | 10.57°, uncertain | accepted |
| 14:23 | 9.63° | | 9.55° | 9.55°, sure | accepted |
| 14:53 | 5.05° | | 4.56° | 4.56°, uncertain | accepted |
| 15:34 | 15.04° | 13.95° | 10.56° | 14.49°, uncertain | accepted |

14.49° accepted means a true angle between 13.2° and 16.1°, so angles above 10° do occur. The 15:34 pictures gave the same readings as
the 10:15 run, which had no answer then: it is the same practice sample. A single rejected 10° with 10% tolerance also permits a true angle below 9.09°. The large-angle rule was made from the ring geometry, before the server confirmed it at 15:34. Blur can also widen a measured edge.

The angle is never clamped to the network's training range, including in logs. Network C uses eligible 30000× BSE frames at 5.5 kV and spot 5 with charging off. It needs at least 30 seconds remaining to start inference. There is no extra focus sweep. For formulas from 4° to 10°, use a steady network estimate from 3.6° through 10° without clipping. A steady reading uses at least six frames with mean log sigma ≤ −1.5 and relative spread ≤ 0.10. When the formula differs from this reading by more than 10% relative to the network, send the network angle once as uncertain. Missing or unstable network readings retain the previous formula fallback. The network alone cannot verify the angle.

When the raw formula exceeds 10°, at least two near-minimum width readings must be above 10°, within 10% of the median and form a majority. The median and the width law (0.1785 × minimum width in nm − 0.2752 degrees) must agree within 15% relative to the width law. The width estimate and the resulting mean may fall below 10°. Network C is logged for diagnosis when available and has no vote on these estimates.

Both the arithmetic mean of the two angle estimates and the in-range disagreement fallback produce an uncertain answer. The runner sends that answer once and skips strict. A fixed prior is never sent. A correct uncertain run does not count toward READY.

### Offline checks at the training boundary

| Raw formula | Edge width | Network | Answer | Confidence |
|---|---|---|---|---|
| 10.2° | 55 nm | 9.6° | 9.87° | Uncertain |
| 10.5° | 57 nm | 9.8° | 10.20° | Uncertain |
| 11.0° | 57.4 nm | 10.0° | 10.49° | Uncertain |
| 4.88° | 28 nm | 4.14° | 4.14° | Uncertain |
| 8.0° | 46 nm | 7.1° | 7.10° | Uncertain |
| 4.6° | 28 nm | 3.9° | 3.90° | Uncertain |

These simulated inputs test submission and confidence. The server has not evaluated them.

## Particle confidence

The first rim and second BSE rim must each have less than 5% clipped directions. The second measurement must pass the existing checks, including more than 85% edge rays and spread below 3%. The magnifications must differ by at least 5% and the diameters agree within 1.5%. An alignment flag alone cannot mark the diameter as sure. The saved size pairs pass in two of four cases, including 5.911 vs 5.908 µm at 12:41. The other two fail on the second edge. Both live runs with the new rule (14:03: 10.15 and 10.20 µm, 14:10: 10.48 and 10.50 µm) were right. See [pair checks](report/size_check.csv). These checks use stored summaries, which can refer to the last solver that wrote size.json. They do not estimate live accuracy.

## Optional MEMS pack

The 38 reference pictures (57 MB) are not in this folder, because they showed no gain so far. To enable them, put the pictures of `nj/integration-v1`, `shared/mems_s7_reference`, and a grid manifest (`meta.json`) into this folder before a new practice series. The expected folder is shared/mems_s7_reference. Run python -m unittest test_bundle test_integration to verify the files. With the atlas installed the runner fingerprint changes to c89fb72 to prevent pooling unlike results. Keep a single configuration for both rounds. The cone-angle check does not need the pack.

## MEMS registration and ranking

The original capture manifest is absent. The local manifest derives stage positions and detector from filenames, assumes a level scan and uses 0.127 / (300 × 1024) m per pixel. It makes no claim about actual hardware angle readings. Against independent 100× overviews all 24 hunt tiles had maximum normalized correlation at their predicted integer-pixel positions, with correlations between 0.767 and 0.962. The 150× BSE centre also agrees with the 100× BSE overview (0.842). Tests use 12 BSE and 12 ETD tiles separately.

Enable only for MEMS confidence ≥ 0.5, the matching detector and a validated 12-tile grid. The live centre must correlate with the corresponding reference by at least 0.50 within two pixels. Any mismatch falls back to ordinary search. All six earlier V14 survey frames skipped the atlas. No previous hit is attributed to these new assets.

Hard exclusion reduced the reference candidates from 15 to 6 on frame 038, but lost all 27 detectable injected discs inside bright structures. This build keeps the 15 candidates before normal deduplication, lowers priority for six likely layout features and protects nearly saturated cores. Of 56 discs injected inside bright structures, the original finder located 27 and the new ranking retained all 27 before the four-slot limit. For 60 border discs it retained all 37 originally detected. These are synthetic perturbations of a real background. No evidence of improved live recall is available.

A separate test placed one 10-pixel synthetic disc per image at 36 fixed locations on frame 038, with the survey restricted to this one centre view. Both the original and new orders included the disc among the first four candidates in 26 of 36 cases (12/12 background, 7/12 border, 7/12 interior). This test shows no top-four improvement.

## Recommended practice checks

Keep one build for a series. Inspect the cone decision in nj/rehearsal.json and the diameter checks in size.json. Test the atlas separately on a confirmed MEMS survey. Log the detector, specimen confidence, reference alignment, number of candidates moved down, final solver, actions and server verdict. No scored runs.
