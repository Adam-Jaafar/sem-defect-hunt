# SEM 3.2 alignment: v2.1 improvement report

**Version:** v2.1 `CoarseToFineCalibrator` / `adaptive_align` in
[coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py), plus the live adapter
fix in [live_adapter.py](../../src/sem_defect_hunt/live_adapter.py)

**Previous version:** v2 `DirectionalSplitCalibrator` ([v2 report](v2_improvement_report.md))

**Reference:** provider baseline `ColumnCalibrator.align_column` (frozen copy in
[provider_baseline.py](../../src/sem_defect_hunt/provider_baseline.py))

**Owner:** Mengkun Tian (SEM image optimization). **Date:** 16 Dec 2026.

**Status:** live sandbox validated (seed 11). Not run on practice or scored challenges.

## 1. Why a new version

v2 won offline, but it did not survive the live sandbox. At 10,000x with the start 100 to 300 µm out of
focus, all 12 v2 runs (cpu, mems) stopped at once with `hold_low_texture`. Live focus stacks showed why:

- **Narrow curve.** At 10,000x the sharpness curve is a narrow peak (FWHM 20 to 80 µm). It rises above a
  flat floor only within about ±110 to 170 µm of focus. From further out there is no slope to follow, and
  the first frame looks featureless.
- **Clipping.** autoCB settings from a slow scan saturate the fast scan on several specimens, so a texture
  gate reads them as "no signal".
- **Stale frames.** The first frame after a magnification change still holds rows of the previous image
  (the simulator's "stale rows").

## 2. What changed from v2 to v2.1

| Area | v2 | v2.1 |
|---|---|---|
| First decision | Texture gate on the first frame (hold below 1.1) | Exposure loop first (up to 4 steps); hold only if the frame is still uniform afterwards |
| Focus capture | 3-point bracket at the target magnification | Probes at ±0.6 W (W = expected curve width), then a probe at the stage WD minus 90 µm, then a coarse search at mag / 5 with its own exposure, then a fine search at the target magnification |
| Bracket | Best point inside the three probes | Plateau-aware: a bracket counts only when frames on both sides are clearly below the best; otherwise it walks or widens |
| Refinement | Reciprocal-parabola vertex | Parabola in log(sharpness), with golden-section fallback (Brent 1973) |
| Verification | None | "ready" only if the peak is clearly above some target-magnification frame; otherwise `hold_focus_unverified` |
| Stigmators | Directional focus split, 0 extra frames | Per-axis search in a ±0.45 window, accepted only on a real gain, then a focus touch-up; a second round only after a window-edge correction |
| Metric | Gradient energy | Provider `sharpness_objective` (highest peak-to-floor ratio and lowest repeat noise on the live stacks) |
| Clipping tolerance | 10 % | 50 % (near-focus frames are often partly clipped) |
| Live adapter | No wait after a write | One extra frame after any magnification, resolution, dwell or reduced-area write (`scan_settle_frames`) |

## 3. Measured effect

### Offline (mock instrument, 140 runs; 14 start offsets from -1300 to +1300 µm x 5 seeds x prior on / off)

| | v2.1 with WD prior | v2.1 without WD prior |
|---|---:|---:|
| Runs within 20 µm | 70 / 70 | 70 / 70 |
| Median focus error | 1.8 µm | 2.0 µm |
| Median stig error, start to end | 0.222 to 0.006 | 0.222 to 0.006 |
| Median (max) frames | 26 (35) | 32 (35) |

The offline mock is kinder than the live instrument, so these numbers are not evidence of live
performance.

### Live sandbox (same seeded starts for every method)

| Regime, specimen | Metric | Provider | v2 | **v2.1** |
|---|---|---:|---:|---:|
| 10,000x far, cpu | Within 20 µm | 2 / 6 | 0 / 6 (all held) | **4 / 6** |
| | Median focus error | 161 µm | 195 µm | **7.7 µm** |
| | Median stig error | 0.295 | 0.201 | **0.085** |
| 10,000x far, mems | Within 20 µm | **5 / 6** | 0 / 6 (all held) | 4 / 6 |
| | Median focus error | 14.4 µm | 172 µm | **6.2 µm** |
| | Median stig error | 0.081 | 0.212 | **0.064** |
| 10,000x near, cpu | Within 20 µm | 4 / 5 | 1 / 5 | **5 / 5** |
| | Median stig error | 0.044 | 0.082 | **0.015** |
| | Median frames | 33 | 2 | 25 |
| 10,000x near, mems | Within 20 µm | 5 / 5 | 2 / 5 | 5 / 5 |
| | Median stig error | **0.043** | 0.130 | 0.093 |
| | Median frames | 33 | 9 | **22** |
| 10,000x far, pic | Within 20 µm | 1 / 6 | - | 0 / 6 (all held) |
| 2000x far, cpu | Within 20 µm | **4 / 4** | 2 / 4 | 2 / 4 |
| | Median frames | 32 | 12 | **19** |
| 2000x far, mems | Within 20 µm | 1 / 4 | 0 / 4 (all held) | **3 / 4** |
| | Median frames | 32 | 2 | **18** |

v2 numbers come from the earlier runs with the same regime parameters, not from identical starts. Full
tables are in [report/alignment/sandbox/README.md](../../report/alignment/sandbox/README.md).

**The adapter fix.** Before the extra frame after a zoom, v2.1 runs were biased towards the WD prior. The
inflated first frame after zooming back in won the comparison.

## 4. Where v2.1 is still worse

- **mems stigmators from near starts** (0.093 vs 0.043). The 10,000x field has one dominant line
  direction, so one stigmator axis is barely constrained.
- **Line-focus trap.** Under strong astigmatism, the gradient metric can prefer a focus where only one
  direction is sharp.
- **The photonic IC and the charging insect.** No method aligns them. v2.1 holds on pic instead of
  reporting a wrong result.
- **cpu at 2000x** (2 of 4 vs 4 of 4 within 20 µm).
- **Cost.** About 25 % fewer frames than the provider from near starts at 10,000x and 40 % fewer at 2000x,
  but about the same from far starts at 10,000x.

## 5. Next version (v2.2)

In this order:
1. Charging guard (coat first, then low vacuum, smaller spot, lower kV).
2. 3 x 3 median spike filter.
3. Direction-balanced sharpness metric.
4. Reduced-area stigmation on a nearby isotropic patch or particle, with closed-loop beam shift.
5. Wobble alignment of the final lens (`apX` / `apY`).
6. No stigmation below about 5000x.

The reasons are in section 4 of the sandbox report.

## References

- Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*, ch. 5. Prentice-Hall (book; no
  DOI). Used for the parabolic interpolation with golden-section fallback in the fine focus search.
