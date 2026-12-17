# SEM column alignment: v2 compared with the provider baseline

| | |
| --- | --- |
| **Compared** | Provider baseline `ColumnCalibrator.align_column` (commit 9c8d839, unchanged; frozen copy in [provider_baseline.py](../../src/sem_defect_hunt/provider_baseline.py)) · v1 `optimize_sem` (our earlier version, [SEM32_Methods_and_Results.pdf](../../docs/alignment/SEM32_Methods_and_Results.pdf)) · **v2 `DirectionalSplitCalibrator`** (this work, [directional_alignment.py](../../src/sem_defect_hunt/directional_alignment.py)) |
| **Task** | Automatic brightness/contrast, autofocus and astigmatism correction (SEM image optimization) |
| **Owner** | Mengkun Tian |
| **Date** | 15 December 2026 |
| **Evidence** | Offline simulation only: 1,200 paired starts per method (540 standard benchmark, 360 robustness, 300 stress). No live-server or sandbox runs. |

## 1. Answer: does v2 beat the provider baseline on everything?

**No, but it beats the baseline on every summary metric of the standard benchmark.** On the 420 held-out starts, v2 uses 4× fewer frames and has 4.4× lower median focus error and 2.1× lower median stigmator error. It beats the baseline on all five seed sets and all four specimens. It does not win every individual start, and it loses ground or fails outright under some conditions outside the benchmark range. Those are listed in rows 5 to 10 below.

| # | Question | Provider | v2 | Does v2 beat it? |
| ---: | --- | --- | --- | --- |
| 1 | Frames per alignment (median, held-out) | 32 | **8** | **Yes.** Fewer frames in 420 of 420 paired starts |
| 2 | Median focus error (held-out) | 5.67 µm | **1.29 µm** | **Yes.** On every seed set and every specimen |
| 3 | Focus error tail: 90th percentile / starts > 20 µm / worst | 37.9 µm / 101 of 420 / 69.7 µm | **5.7 µm / 3 of 420 / 30.6 µm** | **Yes** |
| 4 | Median stigmator error (held-out) | 0.0440 | **0.0207** | **Yes.** On every seed set and every specimen |
| 5 | Every individual start | | Focus better in 368 of 420 (88%), stigmators in 329 of 420 (78%) | **No.** It loses 52 focus and 91 stigmator pairs, by a median of 2.1 µm and 0.018 |
| 6 | Noisy MEMS images (noise ×2) | Aligns, error 1–61 µm | Holds after 2 frames (`hold_low_texture`) in 2–3 of 60 starts and leaves the start focus, up to 202 µm off | **No** for these starts. The texture gate is too strict |
| 7 | Wide depth of field (130 µm): stigmator tail | 90th percentile 0.129 | 90th percentile 0.171 | **No.** The median is still better (0.028 vs 0.043) |
| 8 | Large start errors (stress test) | Cannot reach focus beyond its fixed ±400 µm window: median error 37 µm at 450 µm, 206 µm at 600 µm | Median 1.0 µm at 450 µm and 4.2 µm at 600 µm, using 11 frames. Lowest median in all 5 stress conditions | **Mostly yes.** It is worse on two things. With large start astigmatism its stigmator tail is worse, and at \|s\| = 0.50 it leaves the stigmators unchanged in 21 of 60 starts. It also had one large miss where the provider succeeded (215 µm vs 16.5 µm) |
| 9 | Beam time and dose on the live server | Not measured | Not measured | **Not tested.** Frames are a proxy; see section 3 |
| 10 | Simplicity and assumptions | ~130 lines, model-free golden-section search, 5 parameters | ~320 lines, relies on the two-line-focus astigmatism model, 8 tuned parameters | **No.** v2 is more complex and makes a stronger physical assumption |

## 2. The three algorithms

| | Provider `ColumnCalibrator` | v1 `optimize_sem` | v2 `DirectionalSplitCalibrator` |
| --- | --- | --- | --- |
| Sequence | Brightness/contrast → focus → stigX → stigY → fine focus | Exposure → focus grid → stigX/stigY probes → verify | Exposure → focus bracket → both stigmators from the bracket → joint step → focus refinement and second stigmator step → verify |
| Brightness and contrast | Up to 3 frames: nudge until p1–p99 spans ≥ 40% with < 2% saturation | Up to 2 gain/offset updates from percentiles | Same as v1, plus one final correction if the last frame is not usable |
| Focus | Golden-section search over ±400 µm (9 frames), then ±60 µm (6 frames). Returns the middle of the last interval | 5-point grid at 150 µm steps, reciprocal-parabola vertex | 3-point bracket at ±150 µm that walks outward if the peak is on an edge, then a ±50 µm refinement |
| Astigmatism | Golden-section search on each stigmator over ±0.8 (7 frames each) | Probes each stigmator at ±0.15 (4 frames), then verifies | Reads both residuals from the **directional focus split**: edges at 0°, 45°, 90° and 135° come into focus at different working distances. Costs no extra frames. The second step uses a gain measured within the run |
| Fields with edges in one direction only | No special handling | Skips the stigmators | Picks a 64 × 64 region with edges in all directions |
| Sharpness measure | Tenengrad × (1 + 5 × high-frequency FFT fraction), full frame | Smoothed Tenengrad or direction-balanced energy | Same as v1, scored on the region if one was picked. Up to 10% clipped pixels allowed |
| Checks | None. Always returns a result | Readback checks, `hold_*` statuses, reverts if worse | Same as v1, plus a frame budget (12) |
| Frames (median, max) | 32, 32 | 11, 13 | **8, 10** |

**Why the provider is less accurate.** Its error comes mostly from the resolution of its fixed search, not from noise. After 4 iterations the fine-focus interval is still 17.5 µm wide (120 µm × 0.618⁴), and the provider returns its midpoint. After 5 iterations each stigmator interval is still 0.144 wide. A median error of 5.7 µm and 0.044 is what that resolution predicts. More iterations would make it more accurate but would cost more frames. We ran the provider with its default parameters and did not tune it (see Limitations).

**Why v2 needs fewer frames.** A focus sweep through astigmatic focus already contains the astigmatism. v2 measures it from the frames it must acquire anyway, so it needs no separate stigmator sweeps. The provider's own `05_align_column.py` example uses the same physics, with about 200 dedicated frames.

## 3. How the comparison was run

- **Simulator.** `SimulatedField` in [benchmark_alignment.py](../../scripts/benchmark_alignment.py). It models blur with two line foci for astigmatism (default depth of field 85 µm), shot and read noise, and a brightness/contrast transfer. It runs on four specimen images: synthetic texture, CPU, MEMS and resist bridge. True focus is 9.900 mm and true stigmators are (0, 0).
- **Starts.** Focus within ±220 µm of true focus, brightness −35, 0 or +35, contrast 30–80, stigmators ±0.18 per axis, noise 0.010–0.035.
- **Pairing.** For each start, all three methods get the same field, start controls, noise level and noise random seed.
- **Metrics.**
  - Frames: the number of acquisitions. In the simulation every frame from every method has the same size (256 × 192), so frames are proportional to beam time and dose. On the live server, the provider and v2 both request 256 × 192 at 1 µs dwell.
  - Focus error: |final focus − 9.900 mm|.
  - Stigmator error: √(stigX² + stigY²).
- **Seed sets.**
  - 101–130 were used to develop v2.
  - 501–515 and 601–630 were inspected during development; two v2 changes were motivated by failures there.
  - 701–730 and 801–830 were never used during development.
  - "Held-out" below means 501–830 pooled: 420 starts.
- **Additional tests.**
  - Robustness: depth of field 60, 85 or 130 µm, with normal or doubled noise.
  - Stress: start errors beyond the benchmark range.
  - Both were run for this report with [run_experiments.py](run_experiments.py).

## 4. Results

### 4.1 Standard benchmark, by seed set

![Median frames, focus error and stigmator error by seed set](figures/fig1_headline_by_seed_set.png)

| Seeds | Method | Frames median (max) | Focus median, µm | Focus p90, µm | Focus worst, µm | Starts > 20 µm | Stig median | Stig p90 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 101–130 (development) | Provider | 32 (32) | 5.72 | 33.9 | 70.1 | 24 / 120 | 0.0433 | 0.124 |
| | v1 | 11 (13) | 6.97 | 31.3 | 58.2 | 22 / 120 | 0.0582 | 0.169 |
| | **v2** | **8 (10)** | **1.20** | **5.6** | **15.7** | **0 / 120** | **0.0208** | **0.061** |
| 501–515 (PDF set) | Provider | 32 (32) | 5.15 | 41.5 | 69.7 | 17 / 60 | 0.0483 | 0.149 |
| | v1 | 11 (13) | 12.52 | 49.4 | 68.8 | 18 / 60 | 0.0378 | 0.193 |
| | **v2** | **8 (9)** | **1.62** | **6.1** | **30.6** | **1 / 60** | **0.0170** | **0.069** |
| 601–630 | Provider | 32 (32) | 6.30 | 41.9 | 62.4 | 32 / 120 | 0.0514 | 0.129 |
| | v1 | 11 (13) | 7.49 | 36.6 | 124.6 | 21 / 120 | 0.0386 | 0.158 |
| | **v2** | **8 (10)** | **1.25** | **5.7** | **10.9** | **0 / 120** | **0.0234** | **0.056** |
| 701–730 (fresh) | Provider | 32 (32) | 5.41 | 36.9 | 53.9 | 26 / 120 | 0.0427 | 0.124 |
| | v1 | 11 (13) | 8.66 | 33.0 | 64.8 | 23 / 120 | 0.0466 | 0.159 |
| | **v2** | **8 (10)** | **1.26** | **5.1** | **15.1** | **0 / 120** | **0.0192** | **0.057** |
| 801–830 (fresh) | Provider | 32 (32) | 6.10 | 30.4 | 47.7 | 26 / 120 | 0.0406 | 0.111 |
| | v1 | 11 (13) | 6.15 | 28.5 | 59.8 | 20 / 120 | 0.0482 | 0.148 |
| | **v2** | **8 (10)** | **1.25** | **6.4** | **24.5** | **2 / 120** | **0.0208** | **0.056** |
| **Held-out 501–830** | Provider | 32 (32) | 5.67 | 37.9 | 69.7 | 101 / 420 | 0.0440 | 0.128 |
| | v1 | 11 (13) | 8.16 | 34.3 | 124.6 | 82 / 420 | 0.0439 | 0.159 |
| | **v2** | **8 (10)** | **1.29** | **5.7** | **30.6** | **3 / 420** | **0.0207** | **0.059** |

v2 has the best value in every cell of this table.

### 4.2 Distribution of focus error

![Cumulative distribution of focus error on held-out seeds](figures/fig2_focus_error_ecdf.png)

The v2 curve lies to the left of both other curves over its whole range: at every rank, v2's sorted error is at or below the other methods'. About 90% of v2 starts end within 5.7 µm of true focus; the provider needs 37.9 µm to cover the same share.

### 4.3 Start-by-start comparison

Each cell counts held-out starts where v2 is better / tied / worse.

| v2 compared with | n | Frames | Focus error | Stigmator error |
| --- | ---: | --- | --- | --- |
| Provider | 420 | 420 / 0 / 0 | 368 / 0 / 52 | 329 / 0 / 91 |
| v1 | 420 | 313 / 27 / 80 | 379 / 0 / 41 | 328 / 2 / 90 |

When v2 loses, it loses by a small margin:

- In the 52 focus losses, v2's median error is 4.7 µm against the provider's 1.8 µm. The median margin is 2.1 µm and the largest is 12.8 µm.
- In the 91 stigmator losses, the median margin is 0.018 and the largest is 0.059.

In the starts the provider wins, its own error is unusually small: a median of 1.8 µm, against 5.67 µm over all starts.

### 4.4 By specimen

![Median focus and stigmator error by specimen](figures/fig3_by_field.png)

| Specimen (105 held-out starts each) | Provider focus / stig | v1 focus / stig | **v2 focus / stig** | v2 better than provider: focus, stig |
| --- | --- | --- | --- | --- |
| Synthetic texture | 2.63 µm / 0.034 | 4.72 µm / 0.035 | **0.15 µm / 0.002** | 102, 100 of 105 |
| CPU | 5.41 µm / 0.040 | 9.35 µm / 0.035 | **1.24 µm / 0.023** | 88, 72 of 105 |
| MEMS | 9.86 µm / 0.056 | 6.06 µm / 0.033 | **3.25 µm / 0.032** | 82, 75 of 105 |
| Resist bridge | 25.19 µm / 0.085 | 28.09 µm / 0.141 | **2.30 µm / 0.039** | 96, 82 of 105 |

- **MEMS is v2's weakest specimen:** median 3.25 µm, and it loses 23 of 105 focus pairs.
- **CPU is its weakest specimen for stigmators:** it loses 33 of 105 pairs.
- **Resist frames vs v1.** On the resist bridge v1 usually skips the stigmators, so it uses fewer frames than v2 in 78 of 105 starts. Its median focus error there is 28 µm, though.
- **All 3 starts where v2's focus error exceeds 20 µm are on the resist bridge** (21.0, 24.5 and 30.6 µm). The provider was worse on the same starts: 35.8, 46.6 and 52.2 µm. v2 reported `ready` in all three, so the failure was silent.

### 4.5 Robustness: depth of field and noise

![Robustness to depth of field and noise](figures/fig4_robustness.png)

Seeds 101–115, 60 starts per cell. Each cell shows median frames / median focus error / median stigmator error, with the focus 90th percentile and the number of starts above 20 µm in brackets.

| Depth of field, noise | Provider | v1 | **v2** | v2 holds |
| --- | --- | --- | --- | ---: |
| 60 µm, ×1 | 32 / 4.11 µm / 0.042 (p90 23.7, 7) | 11 / 5.47 / 0.062 (17.2, 5) | **8 / 0.95 / 0.037 (3.5, 0)** | 0 |
| 60 µm, ×2 | 32 / 5.44 / 0.043 (25.2, 8) | 11 / 5.60 / 0.068 (45.6, 11) | **8 / 1.54 / 0.038 (4.7, 2)** | 3 |
| 85 µm, ×1 | 32 / 5.58 / 0.043 (34.0, 10) | 12 / 5.64 / 0.065 (31.2, 10) | **8 / 1.17 / 0.025 (6.0, 0)** | 0 |
| 85 µm, ×2 | 32 / 9.16 / 0.044 (34.7, 12) | 12 / 5.47 / 0.068 (45.6, 13) | **8 / 1.50 / 0.024 (9.5, 3)** | 2 |
| 130 µm, ×1 | 32 / 9.70 / 0.043 (51.7, 18) | 11 / 5.81 / 0.058 (52.2, 15) | **9 / 3.71 / 0.028 (20.8, 7)** | 0 |
| 130 µm, ×2 | 32 / 11.97 / 0.043 (51.7, 18) | 12 / 7.45 / 0.071 (66.6, 20) | **9 / 4.76 / 0.032 (28.8, 9)** | 3 |

v2 has the lowest median frames, focus error and stigmator error in every cell, but two results go against it:

- **Holds on noisy MEMS images.** With doubled noise, v2 stops after 2 frames with `hold_low_texture` on MEMS seeds 104, 106 and 110 and leaves focus where it started: 5.5, 84.5 or 202.2 µm off. The provider still aligned those starts to between 1.0 and 61.4 µm. v1 holds on the same starts.
- **Wide depth of field.** At 130 µm the 150 µm and 50 µm steps are too small. v2's median focus error triples, from 1.2 to 3.7 µm. Its stigmator 90th percentile (0.171 to 0.179) is worse than the provider's (0.129). At 60 µm depth of field with normal noise, v2 beats the provider on stigmators in only 32 of 60 starts.

### 4.6 Stress: start errors beyond the benchmark range

Seeds 801–815, 60 starts per condition. Focus conditions start 300, 450 or 600 µm (±50 µm) from true focus, in a random direction. Stigmator conditions keep the standard focus start but set a stigmator magnitude of 0.30 or 0.50 at a random angle. The standard benchmark draws at most about 0.25.

![Stress test with large start errors](figures/fig5_stress.png)

Each cell shows median frames / median focus error / starts > 20 µm / median stigmator error / stigmator 90th percentile. The last column shows the starts where v2 beat the provider, for focus and for stigmators.

| Start error | Provider | v1 | **v2** | v2 better: focus, stig |
| --- | --- | --- | --- | --- |
| Defocus 300 µm | 32 / 6.47 µm / 16 / 0.042 / 0.122 | 9 / 10.58 / 14 / 0.116 / 0.199 | **10 / 1.30 / 0 / 0.022 / 0.060** | 54, 51 of 60 |
| Defocus 450 µm | 32 / 37.27 / 41 / 0.120 / 0.265 | 8 / 20.70 / 32 / 0.131 / 0.202 ¹ | **11 / 1.02 / 3 / 0.024 / 0.067** | 56, 52 of 60 |
| Defocus 600 µm | 32 / 205.87 / 60 / 0.624 / 0.711 | 8 / 161.69 / 60 / 0.131 / 0.202 ¹ | **11 / 4.15 / 5 / 0.102 / 0.199** | 58, 60 of 60 |
| Stigmators 0.30 | 32 / 21.90 / 31 / 0.091 / **0.275** | 11 / 22.08 / 32 / 0.146 / 0.300 | **8 / 3.29 / 5 / 0.048** / 0.288 | 55, 42 of 60 |
| Stigmators 0.50 | 32 / 97.29 / 58 / 0.331 / **0.454** | 11 / 67.08 / 46 / 0.354 / 0.500 | **8 / 20.21 / 31 / 0.219** / 0.500 | 54, 38 of 60 |

¹ v1 returns `hold_focus_at_limit` in every start. Its focus search does not extend past its grid.

**Where v2 does better.**

- **Capture range.** The provider searches a fixed ±400 µm around the start, so it cannot find a focus 450–600 µm away. At 600 µm it also searches the stigmators while badly defocused, and ends with a stigmator error of 0.62. v2's bracket walks outward and ended within 20 µm in 55 of 60 starts at 600 µm.
- **Frame cost.** v2 pays for this with 10–11 frames instead of 8, which is still a third of the provider's 32.

**Where v2 does worse.**

- **Large misses.** Two resist-bridge starts ended badly with status `ready`: seed 808 at 450 µm, where v2 ended 214.9 µm off and the provider 16.5 µm, and seed 803 at 600 µm, where v2 ended 324.8 µm off. The likely cause is that the bracket followed a false peak. We have not diagnosed this in detail.
- **Large astigmatism.** v2 still has the lowest median, but its stigmator tail is worse than the provider's: the 90th percentile is 0.288 vs 0.275 at 0.30, and 0.500 vs 0.454 at 0.50. At 0.50 v2 leaves the stigmators unchanged in 21 of 60 starts. In 15 of them its joint step made the image worse and it reverted. In the other 6 it found too few edge directions (`focus_only`). The provider moves them every time, although in 5 of 60 starts it makes them worse than the start.
  - The likely cause: at a magnitude of 0.50 the two line foci lie about 170 µm either side of best focus, beyond the ±150 µm bracket that v2 uses to locate them.
  - Neither method aligns reliably at 0.50. v2 ends more than 20 µm from focus in 31 of 60 starts, and the provider in 58 of 60.

## 5. Where v2 does not beat the baseline

1. **Individual starts.** v2 loses 12% of focus pairs and 22% of stigmator pairs. The margins are small (section 4.3).
2. **Noisy, low-texture images.** v2 holds instead of trying (section 4.5). The provider always tries and usually improves focus.
3. **Stigmator tail at wide depth of field** (section 4.5).
4. **Large start astigmatism (0.30 or more), and occasional large misses at large defocus** (section 4.6). v2 leaves the stigmators unchanged in 21 of 60 starts at 0.50. At 450 µm start defocus, one start ended 215 µm off where the provider reached 16.5 µm.
5. **Simplicity.** The provider makes no physical assumption beyond "the image is sharpest at the optimum". v2 assumes the two-line-focus astigmatism model and has 8 tuned parameters: coarse step, refinement step, gain prior, ROI size, ROI trigger, score clip, frame budget and exposure targets.
6. **Frames compared with v1 on the resist bridge.** v1 skips the stigmators there and so uses fewer frames, although its focus error is about 12× larger.

## 6. Limitations

1. **Simulation only.** Nothing here has been run on the sandbox or the live server. Control ranges (`schema()`), readback behaviour, per-frame timing and the real astigmatism response are unverified.
2. **The simulator may favour v2.** Our team wrote `SimulatedField` (commit 6eb0830), and it implements the same two-line-focus model that v2 measures. The provider's own example relies on the same physics, which reduces this risk but does not remove it. If real astigmatism does not split the directional foci as modelled, v2's stigmator step may be wrong. The secant gain and the "revert if worse" check limit the damage, but they do not prevent it.
3. **Narrow test material.** There are four specimen images at one magnification, one frame size (256 × 192) and one blur model. Higher magnifications have a smaller depth of field, and v2's step sizes would need rescaling (section 4.5).
4. **The provider ran with default parameters.** We did not tune the baseline or test a version with the same frame count as v2. A provider with more golden-section iterations would be more accurate, at a higher frame cost.
5. **Frames are only a proxy for cost.** The competition score depends on simulated time and dose, which scale with pixels × dwell, and on detection and metrology quality, which we did not run. Alignment accuracy has not yet been linked to the score. v2's 64 × 64 region could be scanned as a reduced area to save more time; this is not implemented.
6. **Silent failures remain.** Three held-out starts ended more than 20 µm from focus while reporting `ready`. In each, the coarse bracket locked onto a false peak, and the ±50 µm refinement cannot escape that.
7. **Hold statuses are not used yet.** `DefectHuntAgent` does not read `calibrator.last_result.status`. A decision layer (Jie and Yilong) should retry, change field or fall back to the provider calibrator after any `hold_*` status. Until that exists, v2's holds leave focus unchanged.
8. **No refocus after zoom.** The agent aligns once at low magnification. It does not re-run alignment after zooming in.
9. **Development leakage.** Seeds 501–630 were inspected while v2 was being developed. Seeds 701–830 are clean, and the results there match the other sets.
10. **v2 is not the default yet.** The agent still uses `ColumnCalibrator` unless `calibrator=DirectionalSplitCalibrator()` (from `sem_defect_hunt.directional_alignment`) is passed.

## 7. Reproduce

All commands run from the repository root and work offline.

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests                                   # all offline tests
python scripts\compare_directional_alignment.py --first-seed 801 --count 30   # paired benchmark, one seed set
python report\alignment\run_experiments.py                             # robustness.csv and stress.csv
python report\alignment\make_figures.py                                # figures/ and data/summary_tables.md
```

The paired benchmark writes to `outputs/alignment/`, which git ignores. The CSV files used in this report were copied to `report/alignment/data/` as `paired_<first>_<last>.csv`.

## 8. Files in this folder

| File | Content |
| --- | --- |
| `README.md` | This report |
| `run_experiments.py` | Robustness and stress experiments |
| `make_figures.py` | Figures and summary tables |
| `data/paired_*.csv` | One row per paired start: frames, focus error, stigmator error and status for each method |
| `data/robustness.csv`, `data/stress.csv` | One row per method per start |
| `data/summary_tables.md` | All summary tables generated from the CSV files |
| `figures/*.png` | Figures 1–5 |

Related: [docs/alignment/v2_improvement_report.md](../../docs/alignment/v2_improvement_report.md) is the version report. It covers what changed from v1 to v2 and the effect of each step.
