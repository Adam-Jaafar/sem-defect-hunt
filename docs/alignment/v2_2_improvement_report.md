# SEM 3.2 alignment: v2.2 improvement report

**Version:** v2.2 `PreparedCalibrator` in
[prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py), with the preparation steps in
[specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) and a `before_stig` hook added to v2.1's
`adaptive_align` ([coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py);
v2.1 behaviour unchanged when the hook is not set)

**Previous version:** v2.1 `CoarseToFineCalibrator` ([v2.1 report](v2_1_improvement_report.md))

**Reference:** provider baseline `ColumnCalibrator.align_column`

**Owner:** Mengkun Tian (SEM image optimization). **Date:** 16 Dec 2026.

**Status:** offline tested; live sandbox validation in progress (interim results in section 3). Not run on practice
or scored challenges.

## 1. Why a new version

The live sandbox runs and the follow-up probes ([sandbox report](../../report/alignment/sandbox/README.md),
sections 6 and 7) showed four failure modes that no tuning of v2.1's focus search can fix:

| Failure | Live evidence | Specimens |
|---|---|---|
| **Charging** | 11 of 12 specimens report charging at 10,000x. The fast scan is fully white on insect, tpp and asic; pic whitens and drifts. Drift at fixed settings is 110 nm/s (cpu) to 280 nm/s (insect), always in the same direction. A non-charging specimen (mems) does not drift. Neither `clearHistory` nor `home` stops it | insect, pic, tpp, asic, photonic, metalens |
| **Astigmatic line-focus trap** | With a start stigmator error of 0.24 to 0.29, v2.1 ended at a line focus (cpu: +43.7 and -40.6 µm, the line foci of a 0.29 error sit at ±0.29 x 150 µm) and its stigmator search there found no gain. On cpu with an error of 0.3 the sharpness peaks at the two line foci, and the true focus between them scores only 0.6 to 0.9 of a peak | cpu (any isotropic field) |
| **Single edge direction** | On mems a stigmator error of 0.3 changes the sharpness by 8 to 35 % (80 to 87 % on cpu), and the focus peak moves by up to 42 µm, toward the line focus that sharpens the edge | mems |
| **Nothing to align on** | The stage centre is featureless on optics, resist and soimems | optics, resist, soimems |

Three facts measured live make a fix possible:

1. **The stigmator optimum and the best focus are properties of the column.** autoStig gave the same
   values (±0.003) at stage offsets of ±200 µm and at 2000x, 5000x and 10,000x, and identical values on
   cpu and mems. Best focus moved by ≤ 11 µm over ±200 µm. An alignment done on a good patch transfers
   back to the field of interest.
2. **The line foci are readable.** At a line focus the blur runs along one direction: the
   structure-tensor direction ratio drops to 0.24 to 0.46, against 0.8 to 0.98 at the midpoint. The two
   line foci have perpendicular orientations. Their midpoint is the focus, and half their distance over
   150 µm per unit is the size of the error. This model comes from a colleague's cone-angle procedure; on
   cpu, errors of 0.3 in three directions all put the line foci at ±45 µm. The orientation of the lower
   line focus gives the direction of the error: on cpu theta = 90° - phi / 2.
3. **Coating fixes charging.** An Au coat (vent, coat, pump, beam on: 10.5 s of simulated time) removed
   the charging on all 11 specimens and moved autoFocus by ≤ 1 µm. After the coat, insect, pic and
   metalens became good alignment targets (focus peak / floor 26, 13 and 291; stigmator drop 92, 72 and
   99 %).

## 2. What changed from v2.1 to v2.2

| Step | v2.1 | v2.2 | Why |
|---|---|---|---|
| Charging | none | `charging_guard`: one frame decides. Only if more than 20 % of it is clipped: expose (brightness / contrast feedback), then coat if it stays clipped. If coating is locked (cone-angle) or refused: low vacuum (60 Pa, low-vacuum detector). Never lower kV or spot. Skipped when already coated. A drift check (two frames) is available but off by default | A coat costs 10.5 s of simulated time plus its requests. With the known vent and pump durations waited in one request each, that is about 8 requests (about 3.5 s of wall time), so 3.4 to 4.5 % of the score. Not worth it on a mere `charging` read-out (10 of the 11 charging specimens). Every extra frame costs about 1.3 s of wall time (about 0.4 % of the score, section 3), so the check uses the frame the alignment needs anyway |
| Alignment field | the field as given | on demand only, when the first pass holds or finds a line focus without a perpendicular one (structure in one direction, no stigmator signal): `find_structure`, a 500x survey (focus curve about 2.4 mm wide, so texture shows even far from focus); the nearest 32 x 32 block with texture in all directions (energy x 2 sqrt(r) / (1 + r)) is centred with the stage if it beats the centre by 3x, and the alignment runs again there. Back to the start position at the end | Stigmator errors are invisible along a single edge; facts 1 and 2 above. A survey costs 2 to 6 frames, so it is not spent on fields that align |
| Line focus | stigmator search at whatever focus the search found | `before_stig` hook, if the best frame has a direction ratio below 0.65 (and the field is not directional at every focus). Default, the **walk**: the frame is the lower line focus of an error A u (u from its orientation) or the upper line focus of -A u; moving the stigmators by -t u and the focus by +150 µm x t keeps the image on the line focus of the remaining error, so the sharpness along t peaks at the correction, t = +A or -A. One frame picks the sign, an expanding ladder (0.1, 0.2, 0.35, 0.55, 0.85) brackets the peak, a parabola refines it (4 to 6 frames). Alternative, the **probe** (`lfa_method="probe"`, used in the first live run): find the perpendicular line focus (15 µm steps), jump focus to the midpoint and the stigmators by the estimated error, keep it only if the midpoint sharpness rises 1.3x (else try the opposite sign), then a short 1-D search of the size | The line-focus trap above. The walk needs no second line focus, so it does not spend probe frames when the line foci have merged (errors below about 0.13, section 3) |
| Stigmator stage | one search per axis; a second round only after a correction at the window edge | the axis that was not corrected is searched again after the other one was corrected (`stig_revisit`) | Live cpu: an early frame scored high (the score of a charging specimen wanders by ±4 % within seconds at fixed settings) and blocked a stigX correction of 0.09; stigX stayed at its start in two of three trials. The revisit compares against the frame just taken. Offline, 36 starts: error < 0.06 in 34 against 31, median 0.023 against 0.030, +3.2 frames. A fresh reference frame per axis (`stig_fresh`) cost 2 frames for no offline gain and is off |
| Stigmators at low magnification | searched | skipped below 5000x | At 2000x the optical quality was 1.0 with an error of 0.22 left (v21c run) |
| Rest | v2.1 | unchanged: coarse-to-fine focus with the WD prior, per-axis stigmator search, focus touch-up | v2.1 is reliable once the field is usable and the error small (start errors ≤ 0.16 ended at 0.01 to 0.06) |

Tested and **not** adopted:

- a direction-balanced focus metric (it also peaks at a line focus: cpu +40 / -38 µm);
- a 3 x 3 spike filter (no gain on the provider metric);
- final-lens alignment (+0.8 % sharpness at best focus).

## 3. Measured effect

### Offline (mock instrument, 36 starts)

[benchmark_v22_offline.py](../../scripts/benchmark_v22_offline.py): stigmator errors 0.08 to 0.40 in random
directions, focus 60 to 150 µm off, 10,000x, 12 starts for each of seeds 0, 1, 2. The mock has its own
line-focus scale (`SYNTH`) and no charging drift, so it checks the logic, not the live numbers.

| | v2.1 | v2.2 probe, v2.1 stigmator stage | v2.2 walk, v2.1 stigmator stage | **v2.2** (walk + revisit) |
|---|---:|---:|---:|---:|
| Stigmator error < 0.06 | 27 / 36 | 29 / 36 | 31 / 36 | **34 / 36** |
| Stigmator error < 0.03 | 18 / 36 | 19 / 36 | 17 / 36 | 20 / 36 |
| Line-focus starts (\|A\| ≥ 0.24) < 0.06 | 9 / 14 | 11 / 14 | 13 / 14 | **14 / 14** |
| Median stigmator error | 0.029 | 0.024 | 0.030 | 0.023 |
| Median focus error | 1.3 µm | 0.9 µm | 0.9 µm | 0.9 µm |
| Mean frames | 24.2 | 26.4 | 26.2 | 29.4 |

The walk beats the probe at the same cost. The revisit adds 3.2 frames and corrects the axis that the first
search left behind. Starts without a line focus are unchanged by the walk (the hook returns at once). Unit
tests: `tests/test_prepared_alignment.py`.

### Live sandbox (interim, run in progress)

Run `v22_10k_far` ([sandbox_validate_alignment.py](../../scripts/sandbox_validate_alignment.py)): provider,
v2.1 and v2.2 **with the line-focus probe** (the version at the start of the run) on the same starts, in
shuffled order; 10,000x, start defocus 100 to 300 µm, stigmator error 0.1 to 0.3, seed 11; cpu and mems
uncoated, pic and insect Au-coated before the reference. Success = focus within 20 µm and stigmator error
within 0.05 of the simulator's autoFocus / autoStig. Tables:
[v22_tables.md](../../report/alignment/sandbox/data/v22/v22_tables.md).

Interim (cpu trials 0 to 2, mems trial 0):

| | Provider | v2.1 | v2.2 (probe) |
|---|---:|---:|---:|
| Success | 2 / 4 | 2 / 4 | **3 / 4** |
| Median focus error | 22.7 µm | 8.8 µm | **4.8 µm** |
| Median stigmator error | 0.171 | 0.070 | **0.036** |
| Median frames | 32 | 30 | 38 |
| Median requests | 106 | 102 | 128 |

- **Line-focus trap (cpu trial 1, start error 0.29):** the provider ended at +39.6 µm with 0.305 and v2.1 at
  -43.1 µm with 0.280, each at one of the two line foci. v2.2 found both line foci, jumped (sharpness x3.8)
  and ended at +1.0 µm with 0.007.
- **Cost:** the probe spent 6 to 7 frames looking for a second line focus where there was none (mems: one
  edge direction; cpu trial 0: error 0.117, line foci merged). This is what the walk removes.
- **Stale comparison (cpu trial 2):** stigX stayed 0.09 off in v2.1 and v2.2 because an early frame scored
  high; this is what the stigmator revisit removes.
- **Degraded field (cpu trials 3 to 5):** the uncoated cpu charges. By trial 3 the near-focus scores were 2.5
  to 3x lower than in trial 1 at a similar stigmator error, and all three methods failed or held. Reported
  apart.

Still to come: mems trials 1 to 5, pic and insect (coated); then run `v22w_10k_far`, v2.2 as shipped (walk +
revisit), on the same starts (`--methods v22_walk --draw-as 3`).

## References

- Ong, K. H., Phang, J. C. H., & Thong, J. T. L. (1997). A robust focusing and astigmatism correction
  method for the scanning electron microscope. *Scanning*, 19(8), 553-563.
  https://doi.org/10.1002/sca.4950190805. The same family of method: astigmatism read from the anisotropy
  of under- and over-focused images (there in the Fourier domain; here with the structure tensor).
- Line-focus midpoint rule and 150 µm per unit: a colleague's cone-angle procedure (branch
  nj/integration-v1, `lab/policies/nj_cone.py`), confirmed live on cpu.
- Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall. (The v2.1 search.)
