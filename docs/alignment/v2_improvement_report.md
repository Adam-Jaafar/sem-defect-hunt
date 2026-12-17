# SEM 3.2 alignment — v2 improvement report

**Version:** v2 `DirectionalSplitCalibrator` / `align_directional` in [directional_alignment.py](../../src/sem_defect_hunt/directional_alignment.py)
**Previous version:** v1 `optimize_sem` in [image_control.py](../../src/sem_defect_hunt/image_control.py), reported in [SEM32_Methods_and_Results.pdf](SEM32_Methods_and_Results.pdf)
**Reference:** provider baseline `ColumnCalibrator.align_column` (unchanged, commit 9c8d839; frozen copy in [provider_baseline.py](../../src/sem_defect_hunt/provider_baseline.py))
**Owner:** Mengkun Tian (SEM image optimization) · **Date:** 15 Dec 2026 · **Status:** offline simulation only

## 1. Summary

v1 used 65% fewer frames than the provider baseline, but its focus error was larger. v2 improves on both. It uses fewer frames than v1, and it has lower focus and stigmator errors than both v1 and the provider.

On 120 fresh paired starts (seeds 801–830, never used during development):

| Median | Provider | v1 (PDF) | **v2** |
| --- | ---: | ---: | ---: |
| Frames (max) | 32 (32) | 11 (13) | **8 (10)** |
| Absolute focus error, µm | 6.10 | 6.15 | **1.25** |
| Focus error, 90th percentile, µm | 30.4 | 28.5 | **6.4** |
| Starts with focus error > 20 µm | 26 | 20 | **2** |
| Stigmator error, control units | 0.0406 | 0.0482 | **0.0208** |

Paired against the provider, v2 used fewer frames in 120 of 120 starts. Its focus error was lower in 103 starts and its stigmator error was lower in 96.

These are simulated acquisitions. They do not establish a time saving or a score change on the live server.

## 2. What changed from v1 to v2

| Area | v1 `optimize_sem` | v2 `align_directional` |
| --- | --- | --- |
| Astigmatism measurement | Probes X and Y separately at ±0.15 (4 frames), then verifies | Reads both stigmator residuals from the **directional focus split** in the focus sweep it already acquires (0 extra frames) |
| Stigmator gain | Not needed (direct probing) | Prior of 400 µm per control unit for the first step. A **secant gain** measured in each run is used for the second step |
| Focus | 5-point grid at 150 µm, one reciprocal-parabola vertex | 3-point coarse bracket (walks outward if needed), then a **±50 µm refinement** after stigmator correction |
| Fields with one edge direction | Skips stigmators (`focus_only`) | Picks a **64 × 64 ROI** with edges in all directions when the full-field direction ratio is below 0.12 |
| Exposure gating during sweeps | A frame with more than 2.5% clipped pixels scores 0 | Scoring tolerates up to 10% clipping. If the final frame is not usable, it gets one gain correction |
| Frames per run | Median 11, max 13 | Median 8, max 10 (budget 12) |
| Interface | `capture(Settings) -> Frame` | Same function interface, plus a `ColumnCalibrator`-compatible class for `DefectHuntAgent` |

### Why the directional split works

With astigmatism, edges whose gradient points along angle φ come into sharpest focus at a different working distance:

f*(φ) = f₀ − k (s_x cos 2φ + s_y sin 2φ)

- The mean of the 0°, 45°, 90° and 135° peaks is the focus of least confusion.
- f*(90°) − f*(0°) is proportional to the stigX residual.
- f*(135°) − f*(45°) is proportional to the stigY residual.

The provider's `05_align_column.py` example uses the same physics. It runs dedicated sweeps of about 200 reduced-area frames. v2 estimates the peaks from frames that the focus search acquires anyway.

## 3. Step-by-step change log

Development used seeds 101–130 (4 fields × 30). Numbers are medians over 120 runs on those development seeds unless noted.

| # | Change | Frames | Focus µm | Stig | Outcome |
| --- | --- | ---: | ---: | ---: | --- |
| 0 | v1 `optimize_sem` (PDF version) | 11 | 6.97 | 0.0582 | Starting point. Resist field 24.6 µm |
| 1 | Add a ±50 µm focus refinement after stigmator correction | 14 | 1.34 | 0.0582 | Focus precision improved 5×. Resist still failed |
| 2 | Add automatic ROI for direction-poor fields (step 1 + 2 = "A+C") | 15 | 1.08 | 0.0445 | Resist 24.6 → 3.7 µm. Seeds 501–515: 1.16 µm vs provider 5.15 µm, but 15 frames |
| 3 | Replace the 4 stigmator probes with the directional split (first v2) | 11 | 1.38 | 0.0428 | 4 fewer frames, same accuracy. The first stigmator step removed only about half the error |
| 4 | Calibrate the split gain → it varies **140–630 µm/unit** by specimen and axis (r = 0.87–0.99). Add a secant gain for the second step | 11 | 1.56 | **0.0161** | A fixed gain cannot work. The in-run secant removed the problem without extra frames |
| 5 | Drop the dense local sweep and estimate peaks from the coarse bracket | **8** | 1.20 | 0.0208 | 3 fewer frames with no loss of accuracy |
| 6 | Make scoring tolerant of clipping (10%) and add a final exposure fix | 8 | 1.20 | 0.0208 | Fixed silent failures where the sharpest frame was discarded. Seeds 701–730: max error 48.4 → 15.1 µm |
| 7 | Raise the ROI trigger from 0.075 to 0.12 | 8 | 1.20 | 0.0208 | Removed 2 resist failures at a direction ratio of 0.078 (development max 60.4 → 15.7 µm) |

The v1 issue fixed in step 6 also caused v1's worst cases, for example 124.6 µm on MEMS seed 614. As focus improves, edges brighten and clip, so v1 scored its sharpest frames as zero.

### Tried and rejected

- **Log-parabola (Gaussian) vertex** instead of a reciprocal parabola. It gave no consistent gain.
- **A 100 µm coarse step.** It helped v1 (6.97 → 5.47 µm) but was superseded by the refinement, and it narrows the capture range.
- **Rejecting clipped windows during ROI selection.** It raised failures above 20 µm from 2 to 8 on seeds 801–830. ROI selection runs before exposure correction, so filtering removes representative windows.
- **A larger stigmator prior gain (600–650 µm).** Errors rose (0.0322 vs 0.0208). An overestimated gain under-corrects but never reverses the sign. An underestimated prior (250 µm) caused many reversions.

## 4. Held-out results

| Seeds | n | Provider frames / focus / stig | v1 | **v2** | v2 > 20 µm |
| --- | ---: | --- | --- | --- | ---: |
| 501–515 (PDF set) | 60 | 31.5 / 5.15 µm / 0.0483 | 11 / 12.52 µm / 0.0378 | **8 / 1.62 µm / 0.0170** | 1 |
| 601–630 | 120 | 32 / 6.30 µm / 0.0514 | 11 / 7.49 µm / 0.0386 | **8 / 1.25 µm / 0.0234** | 0 |
| 701–730 | 120 | 32 / 5.41 µm / 0.0427 | 11 / 8.66 µm / 0.0466 | **8 / 1.26 µm / 0.0192** | 0 |
| 801–830 | 120 | 32 / 6.10 µm / 0.0406 | 11 / 6.15 µm / 0.0482 | **8 / 1.25 µm / 0.0208** | 2 |

**Protocol note.** Seeds 501–515 and 601–630 were inspected before steps 6 and 7. Those two steps were motivated by failures seen there, and were then validated on development seeds and on fresh seeds 701–730 and 801–830. Seeds 801–830 are the cleanest held-out set.

### By field (seeds 801–830, median focus error / stigmator error)

| Field | Provider | v1 | v2 |
| --- | --- | --- | --- |
| Synthetic texture | 1.85 µm / 0.036 | 3.94 µm / 0.038 | 0.15 µm / 0.002 |
| CPU | 6.18 µm / 0.038 | 6.67 µm / 0.040 | 0.99 µm / 0.023 |
| MEMS | 7.01 µm / 0.042 | 5.02 µm / 0.034 | 2.87 µm / 0.032 |
| Resist | 21.28 µm / 0.077 | 26.08 µm / 0.130 | 2.95 µm / 0.031 |

### Robustness to the simulator (seeds 101–115, 60 runs per cell)

Frames / focus error / stigmator error:

| Depth of field | Noise | Provider | v1 | v2 |
| --- | --- | --- | --- | --- |
| 60 µm | ×1 | 32 / 4.11 µm / 0.042 | 11 / 5.47 µm / 0.062 | 8 / 0.95 µm / 0.037 |
| 60 µm | ×2 | 32 / 5.44 µm / 0.043 | 11 / 5.60 µm / 0.068 | 8 / 1.54 µm / 0.038 |
| 85 µm (default) | ×1 | 32 / 5.58 µm / 0.043 | 12 / 5.64 µm / 0.065 | 8 / 1.17 µm / 0.025 |
| 85 µm (default) | ×2 | 32 / 9.16 µm / 0.044 | 12 / 5.47 µm / 0.068 | 8 / 1.50 µm / 0.024 |
| 130 µm | ×1 | 32 / 9.70 µm / 0.043 | 11 / 5.81 µm / 0.058 | 9 / 3.71 µm / 0.028 |
| 130 µm | ×2 | 32 / 11.97 µm / 0.043 | 12 / 7.45 µm / 0.071 | 9 / 4.76 µm / 0.032 |

With a wide depth of field (130 µm), the fixed 150 µm and 50 µm steps are too small. v2's median focus error rises from 1.2 µm to 3.7–4.8 µm, although it is still the lowest of the three methods. Its stigmator tail becomes worse than the provider's: the 90th percentile is 0.171, against 0.129 for the provider (see [report/alignment/README.md](../../report/alignment/README.md)).

*Correction (15 Dec 2026):* an earlier version of this paragraph said that v1 focuses better than v2 at 130 µm. The table above shows that this is wrong: v1's median focus error is 5.81 and 7.45 µm, against 3.71 and 4.76 µm for v2.

## 5. Limitations and next steps

1. **Simulation only.** The offline simulator implements the two-line-focus astigmatism model that v2 relies on. The provider's example relies on the same physics, but v2 must be checked against readbacks in the unscored sandbox before use in a scored run.
2. **Step sizes need calibration.** The 150 µm coarse step and 50 µm refinement step are tuned to an 85 µm simulated depth of field. Calibrate them per magnification in the sandbox, or scale them from the measured width of the coarse focus curve.
3. **MEMS remains the weakest field** (2.9–4.0 µm median).
4. **Frames are not the true cost.** The challenge clock and dose grow with pixels × dwell. The selected 64 × 64 ROI could be acquired as a reduced-area scan, which would cut time further. This is not implemented.
5. **The agent ignores hold statuses.** `DefectHuntAgent` does not check `calibrator.last_result.status`. With the unit-test session in `test_alignment_and_detector.py`, which does not model brightness or contrast, v2 returns `hold_exposure` after 3 frames without changing focus. The agent still found the target. A decision layer should re-run, change field or fall back to the provider calibrator on any `hold_*` status.
6. **ROI selection uses the first frame**, before exposure correction.
7. **One silent failure mode remains.** If the coarse bracket locks onto a false peak more than about 50 µm away, the refinement cannot escape it and the status can still be `ready`. Two starts out of 120 on seeds 801–830 ended with an error above 20 µm.

## 6. How to use and reproduce

```python
from sem_defect_hunt.agent import DefectHuntAgent
from sem_defect_hunt.directional_alignment import DirectionalSplitCalibrator

calibrator = DirectionalSplitCalibrator()          # same align_column(session) interface
agent = DefectHuntAgent(calibrator=calibrator)     # default agent still uses ColumnCalibrator
# after alignment: calibrator.last_result.status, .stigmation, .trace
```

Function interface, identical in contract to `optimize_sem`:

```python
from sem_defect_hunt.directional_alignment import align_directional
result = align_directional(capture, start_settings, max_frames=12)
```

Reproduce (PowerShell, repository root, offline):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python scripts\compare_directional_alignment.py --first-seed 801 --count 30
python scripts\compare_directional_alignment.py --first-seed 501 --count 15
```

Each run writes `outputs/alignment/directional_comparison_<first>_<last>.csv`. Files in this version:

- `src/sem_defect_hunt/directional_alignment.py`: `directional_energy`, `select_alignment_roi`, `align_directional` and `DirectionalSplitCalibrator`.
- `src/sem_defect_hunt/provider_baseline.py`: frozen copy of the provider's `alignment.py` at 9c8d839, used as the benchmark reference.
- `tests/test_directional_alignment.py`: 9 offline tests covering recovery, split sign, the session adapter, ROI, stripes, holds, freshness and readback, budget, and a wrong gain prior.
- `scripts/compare_directional_alignment.py`: paired benchmark of provider, v1 and v2.

## 7. Code layout change (no behaviour change)

v2 was first committed inside the shared `alignment.py` and exported from `__init__.py`. To avoid merge conflicts with other branches, it now lives in its own module, and the shared files are identical to `main`:

- `align_directional`, `DirectionalSplitCalibrator` and helpers moved verbatim to `directional_alignment.py`. Import from `sem_defect_hunt.directional_alignment`; they are no longer exported from the package root.
- Benchmarks and tests import the provider baseline from `provider_baseline.py`, a verbatim copy of `alignment.py` at 9c8d839. If the shared `ColumnCalibrator` changes later, the reference in these numbers stays the same.
- The comparison report moved from `report/` to `report/alignment/`.

Effect: none on results. The moved code is byte-identical to the previous commit. Rerunning the paired benchmark on seeds 501–515 and 801–830 reproduced the earlier CSV files exactly.
