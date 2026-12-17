# Live sandbox validation of the alignment controllers

**Controllers:**
- Provider baseline `ColumnCalibrator`
- v1 `optimize_sem`
- v2 `DirectionalSplitCalibrator`
- v2.1 `CoarseToFineCalibrator`

**Where:** the Virtual SEM sandbox only (server 1.15.0) through `SandboxClient`, whose guard blocks every
challenge endpoint. No test case, practice run or scored challenge was started, read or submitted.

**Owner:** Mengkun Tian (SEM image optimization). **Status:** live sandbox, seed 11, 2 to 6 trials per
specimen and regime.

## 1. Summary

Offline, v2 and v2.1 beat the provider on every metric. Live, the picture is mixed, and the live result
is the one that counts:

- **v1 and v2 do not work live from far starts.** At 10,000x with the start 100 to 300 µm out of focus,
  all 24 v1 / v2 runs stopped at once with `hold_low_texture`: the defocused first frame looked
  featureless. They are safe, but they do not align. From near starts (20 to 80 µm), v2 reached focus in
  3 of 10 runs and never brought the stigmators within 0.05.
- **v2.1 is the first of our controllers that works live from far starts.** It was rebuilt for the live
  instrument: exposure first, coarse search at lower magnification, stage-WD prior, plateau bracketing,
  and verification. On cpu at 10,000x from far starts, from the same starts as the provider:

  | cpu, 10,000x, far starts | Provider | v2.1 |
  |---|---:|---:|
  | Runs within 20 µm of focus | 2 of 6 | 4 of 6 |
  | Median focus error | 161 µm | 7.7 µm |
  | Median stig error | 0.295 | 0.085 |
  | Optical quality | 0.27 | 0.53 |

- **v2.1 is not uniformly better.**
  - mems, far starts: it ties on focus (4 of 6 vs 5 of 6 within 20 µm; median 6.2 vs 14.4 µm).
  - mems, near starts: it is worse on stigmators (0.093 vs 0.043).
  - It uses about 25 % fewer frames from near starts at 10,000x and about 40 % fewer at 2000x, but about
    as many from far starts at 10,000x. At 2000x it is better on mems focus (3 of 4 vs 1 of 4 within
    20 µm) and worse on cpu (2 of 4 vs 4 of 4).
- **No controller handles the photonic IC (pic) or the charging insect.** On pic, v2.1 holds in all 6 runs
  instead of claiming a false result. The provider "finishes" with a median focus error of 331 µm.
- **Most live failures are instrument effects that offline tests never had:**
  - stale frames after a change;
  - exposure clipping;
  - dose-driven charging;
  - single-orientation fields;
  - final-lens misalignment;
  - detector noise spikes.

  Section 4 lists every problem we met and its fix, and section 6 shows each specimen and what makes it
  hard to align.
- **The specimen atlas (section 6) points to two steps before any alignment:**
  - **Coat first.** 11 of 12 specimens charge at 10,000x, and six fields are unusable there as they are.
    Au coating (10.5 s) removed the charging on all 11 and moved autoFocus by at most 1 µm. On six of
    them the coated field is well exposed (0 to 3 % white, no black pixels). On tpp, asic, photonic,
    resist and optics, autoCB stays at its ceiling and 40 to 70 % of the coated field is black. These
    five are dark everywhere, even uncoated at 100x where they do not charge. Coating removes the
    charging glare but not the shortage of signal (section 7).
  - **Then find a structure.** On optics, resist and soimems the stage centre has nothing to focus on.

## 2. Setup

| Item | Value |
|---|---|
| Instrument | Virtual SEM sandbox, server 1.15.0, seed 11, stage centre, ETD, 15 kV, spot 3 |
| Reference per specimen and run | autoCB, autoFocus, autoStig, autoFocus (the simulator's own procedures) at 1024 x 768, 1 µs |
| Start | Reference plus a random focus offset (random sign), stigmator offset of random magnitude and angle, brightness ±15 %, contrast ±12 %. The same seeded starts for every method in a trial; method order shuffled |
| Regimes | `10k_far`: 10,000x, 100 to 300 µm, stig 0.1 to 0.3. `10k_near`: 10,000x, 20 to 80 µm, stig 0.05 to 0.15. `2k_far`: 2,000x, 100 to 300 µm, stig 0.1 to 0.3 |
| Metrics | Absolute focus error to the reference (µm); stigmator error (Euclidean, control units); optical quality = sharpness at the end settings (with reference exposure, 256 x 192 at 4 µs) divided by the sharpness at the reference; frames, writes, wall time |
| Success | Focus within 20 µm; "converged" also needs stig within 0.05 |
| Valid reference | autoCB contrast below its 99 % ceiling; reference frame not fully saturated; dense focus sweep agrees with autoFocus within 50 µm where a sweep was taken |

Specimens with a valid reference: cpu and mems in every regime, plus pic at 10,000x.

Excluded:

| Specimen | Reason |
|---|---|
| asic, resist, photonic | autoCB at its ceiling |
| soimems | Focus curve so flat that the dense sweep disagreed with autoFocus by 322 µm |
| insect | Charging saturates the reference frame (sharpness 0) |

Data: `data/<run>/trials.csv` and `reference_*.json`. Tables: `data/summary_tables.md`. Figures:
`summarize.py`, `stack_figure.py`.

## 3. Results

### 3.1 10,000x, far starts (100 to 300 µm)

Same starts for all methods (run `v21b_10k_far`; v1 and v2 from runs `main_10k` and `main_10k_b`):

| Specimen | Method | Within 20 µm | + stig within 0.05 | Held | Median frames | Median focus error (µm) | Median stig error | Optical quality |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| cpu | Provider | 2 / 6 | 2 | 0 | 33 | 161.2 | 0.295 | 0.27 |
| cpu | **v2.1** | **4 / 6** | **3** | 0 | 30 | **7.7** | **0.085** | **0.53** |
| cpu | v2.1, no WD prior | 2 / 6 | 1 | 3 | 24 | 72.8 | 0.196 | 0.31 |
| mems | Provider | 5 / 6 | 2 | 0 | 33 | 14.4 | 0.081 | 1.03 |
| mems | **v2.1** | 4 / 6 | **3** | 0 | 36 | **6.2** | **0.064** | 1.03 |
| mems | v2.1, no WD prior | 4 / 6 | 3 | 0 | 32 | 7.0 | 0.064 | 1.03 |
| pic | Provider | 1 / 6 | 0 | 0 | 33 | 331.0 | 0.626 | 0.10 |
| pic | v2.1 | 0 / 6 | 0 | 6 | 23 | 217.2 | 0.212 | 0.12 |
| cpu + mems | v1, v2 | 0 / 12 each | 0 | 12 each | 2 to 3 | 171.9 | 0.212 | 0.12 |

The WD prior matters on cpu (4 of 6 with it, 2 of 6 without). There the 10,000x focus curve is narrow
(FWHM 20 to 80 µm) and the far start is outside its capture range. On mems the curve is wider and the
prior makes no difference.

![End focus error vs start defocus](figures/fig_s1_focus_error_vs_start.png)

*Figure S1. End focus error against start defocus at 10,000x, valid references, all runs. Points
below the dotted 20 µm line are successes; hollow markers are runs the method held. v1 and v2 sit on the
"end = start" line because they hold at once.*

### 3.2 10,000x, near starts (20 to 80 µm)

Same starts for all methods (run `v21b_10k_near`):

| Specimen | Method | Within 20 µm | + stig within 0.05 | Median frames | Median focus error (µm) | Median stig error | Optical quality |
|---|---|---:|---:|---:|---:|---:|---:|
| cpu | Provider | 4 / 5 | 4 | 33 | 1.7 | 0.044 | 0.75 |
| cpu | **v2.1** | **5 / 5** | 4 | **25** | 2.4 | **0.015** | 0.71 |
| mems | Provider | 5 / 5 | **3** | 33 | 7.1 | **0.043** | 1.03 |
| mems | v2.1 | 5 / 5 | 1 | **22** | 7.0 | 0.093 | 1.02 |

Over all near-start runs (`near_10k`, `near_10k_b`, `v21b_10k_near`):

| Method | Runs within 20 µm | Stig converged |
|---|---:|---:|
| Provider | 19 / 20 | 15 |
| v2.1 | 10 / 10 | 5 |
| v2 | 3 / 10 | 0 |
| v1 | 0 / 10 | 0 |

v2.1's weakness is the stigmators on mems: the field is dominated by one line orientation (section 4,
problem 10).

### 3.3 2,000x, far starts

Same starts for all methods (run `v21c_2k_far`, 4 trials per specimen; a rerun of the
network-interrupted `v21b_2k_far` with identical seeded starts):

| Specimen | Method | Within 20 µm | Median frames | Median focus error (µm) | Median stig error | Optical quality |
|---|---|---:|---:|---:|---:|---:|
| cpu | Provider | **4 / 4** | 32 | **11.8** | **0.194** | 1.04 |
| cpu | v2.1 | 2 / 4 | **19** | 28.7 | 0.216 | 0.96 |
| cpu | v2.1, no WD prior | 2 / 4 | 19 | 21.5 | 0.216 | 1.01 |
| mems | Provider | 1 / 4 | 32 | 37.6 | **0.134** | 1.02 |
| mems | **v2.1** | 3 / 4 | **18** | **13.6** | 0.223 | 1.02 |
| mems | v2.1, no WD prior | **4 / 4** | 18 | 13.8 | 0.223 | 1.03 |

Earlier runs (`low_2k`, other starts):

| Method | Runs within 20 µm |
|---|---:|
| v1 | 1 / 8 |
| v2 | 2 / 8 |

**Cost and focus.** At 2000x v2.1 uses about 40 % fewer frames than the provider (18 to 19 vs 32). On
focus it is better on mems and worse on cpu.

**Stigmators.** Neither method brings them within 0.05. v2.1 leaves them where they started (it accepts
no stigmator move without a real gain), and the provider moves them part of the way. Yet the optical
quality is about 1.0 for every method. **At 2000x the remaining stigmator error does not visibly limit
the image.** Stigmation belongs at high magnification (problem 13).

### 3.4 Cost against result

![Cost vs quality](figures/fig_s2_cost_vs_quality.png)

*Figure S2. Frames used against optical quality, every valid run in all regimes; hollow = held. v1 and v2
are cheap because they stop early. The provider always spends 31 to 33 frames. v2.1 spends 17 to 36,
and when it does not hold it reaches the provider's quality band.*

**Frames are cheap in simulated time but not in wall time.** The scored runs probably charge wall time
since the start, not the simulator clock: network round trips and our own compute count. This reading
of the rules comes from a teammate's timing model (branch nj/integration-v1, `lab/timing.py`). It is not
yet confirmed whether frame time and `wait` count as engine time and are subtracted. Median per run, all
v2.1-era runs:

| Method | Frames | Requests | Simulated time | Wall time | exp(-t / 300 s), wall | exp(-t / 300 s), simulated |
|---|---:|---:|---:|---:|---:|---:|
| provider | 33 | 107 | 5.0 s | 45.9 s | 0.858 | 0.984 |
| v2.1 | 25 | 81 | 4.0 s | 35.5 s | 0.888 | 0.987 |

At about 0.43 s per request (a frame with a setting change takes three requests: set, wait, image), one
alignment costs 11 to 14 % of the score in wall time, against 1 to 2 % in simulated time. Every frame
saved is worth about 0.4 %.

### 3.5 Diagnostics

**Stale frame after a magnification change.** The first v2.1 live runs (`v21_*`) zoomed out for the
coarse search and back. The first frame after each zoom was a mix of old and new rows. The guide
describes this: "after a change, the old image stays below the scan line until the beam scans it again."
It scored up to 76 % too high, so the controller often settled on the stage-WD prior.

The fix lives in the live adapter: after a write to magnification, resolution, dwell or reduced area,
`LiveAlignmentSession` waits one extra frame (`scan_settle_frames = 1.0`, unit-tested). Focus writes do
not need it. All `v21b` runs include the fix.

**Scan dwell for v2 (`near_10k_dwell`).** A 3 µs dwell raised v2's first-frame texture ratio from 1.22 to
1.59, and fewer runs held (1 vs 4 of 10). Its focus success stayed at 4 of 10. Dwell was not v2's main
problem: the 10,000x capture range was.

**Live focus curves.** Figure S3 is a dense focus stack on three specimens at both magnifications. At
10,000x the provider's sharpness metric has a peak-to-floor ratio of 3.7 to 13 and a frame-to-frame
spread (CV) of 1 to 3 %. The curve's FWHM is 20 to 80 µm and its capture range ±110 to 170 µm. At 2000x
the FWHM is about 220 µm on mems; cpu and pic saturate when the 10,000x exposure is reused. The
best-focus WD lies 81 to 103 µm below the stage WD read-out for cpu, mems and pic, but 415 µm below it
for insect. That is why v2.1 uses the stage WD only as a probe and never trusts it unverified.

![Focus stack curves](figures/fig_s3_focus_stack_curves.png)

*Figure S3. Live focus curves, provider metric (blue) and edge score (grey, dashed), cpu / mems / pic at
10,000x and 2000x. Saturation percentages in the titles. The 2000x point at df = 0 is a mixed frame
(see the stale-frame diagnostic).*

## 4. Problems met in the sandbox and what we did about them

| # | Problem | Evidence | Effect on alignment | Fix and status |
|---:|---|---|---|---|
| 1 | Stale / mixed frame after a magnification or scan change | Median about 10 % off, sharpness up to 76 % high in the first frame (`mag_freshness.json`) | Coarse-to-fine search settles on the wrong focus | Adapter waits one extra frame after scan writes. **Done**, unit-tested |
| 2 | autoCB at slow scan saturates the fast scan | insect, tpp, metalens 100 % white at 256 x 192, 3 µs | Sharpness 0, looks like "no signal" | v2.1 runs its own exposure loop (up to 4 steps) before any decision. **Done** |
| 3 | Clipped near-focus frames scored 0 | Pilot trial 0 | The peak is thrown away | Clip tolerance raised from 10 % to 50 %. **Done** |
| 4 | Narrow capture range at 10,000x | FWHM 20 to 80 µm, capture ±110 to 170 µm (Figure S3) | v1 / v2 hold at once from far starts | v2.1 coarse search at mag / 5, then fine search. **Done** |
| 5 | Stage WD is a biased focus prior | Best focus 81 to 103 µm below the stage WD (cpu, mems, pic), but 415 µm for insect | A trusted prior would be wrong on insect | Used as one probe only; result must be verified. **Done** |
| 6 | Charging | 11 of 12 specimens report `charging` at 10,000x (only mems does not); insect, tpp and asic are 100 % white there; sharpness at fixed settings fell 25 % in 5 min (section 6) | Saturated or drifting frames; the reference itself fails | Rule: coat first (vent, Au, pump, beam on = 10.5 s, 4 writes), then low vacuum, then a smaller spot, then lower kV. Au coating removed charging on all 11 and moved autoFocus by at most 1 µm; **charging guard planned for v2.2** |
| 7 | Coating refused with a misleading message | "Vent the chamber and take the sample out to coat it" when pumped; "Load a sample first" after unloading | Coating seemed impossible | It works vented **with the sample loaded**: vent, set coat, pump, beam on. **Done** (`sandbox_coat_timing.py`) |
| 8 | Detector noise spikes | Short horizontal bright dashes that do not repeat between frames | Spurious edges inflate gradient metrics | 3 x 3 median before scoring. **Planned v2.2** |
| 9 | Line-focus trap under strong astigmatism | cpu near trial 1 (screenshots) | The gradient metric rewards one-directional sharpness at the wrong focus | Direction-balanced metric (geometric mean over 4 directions). **Planned v2.2** |
| 10 | Single-orientation field | mems at 10,000x: one dominant line direction | One stigmator axis is unconstrained (mems near: stig 0.093 vs 0.043) | Reduced-area stig on an isotropic texture patch or particle near the field, with closed-loop beam shift (the operator's technique). **Planned v2.2** |
| 11 | Image moves with focus | pic: features shift when focus changes; also featureless under 2.2 µm cladding | Final-lens / aperture misalignment; focus metric unreliable | Wobble / voltage-centre alignment: modulate focus, measure the shift by phase correlation, correct `apX` / `apY` with a 2 x 2 Jacobian (the simulator has `autoLens` as a reference). **Planned v2.2** |
| 12 | Invalid references | autoCB contrast at 100 % (asic, resist, photonic); soimems sweep vs autoFocus 322 µm; insect reference sharpness 0 | A wrong reference makes every method look wrong | Validity rules in `summarize.py`; invalid specimens reported separately. **Done** |
| 13 | Stigmation at 2000x is barely measurable | `v21c_2k_far`: optical quality about 1.0 even with the start stigmator error (0.22) left uncorrected | Wasted frames, random stig moves | Skip or freeze stigmators below about 5000x. **Planned v2.2** |
| 14 | Network outage mid-run | httpx ReadTimeout, getaddrinfo failed | `v21b_10k_near` and `v21b_2k_far` incomplete | Rerun under a new tag with the same seeded starts. Resumable runner **planned** |
| 15 | Offline mock is too kind | Offline 70 / 70 within 20 µm and stig 0.213 to 0.011; live far worse | Offline tuning does not transfer | Live sandbox is the only accepted benchmark. **Policy** |
| 16 | No isolated particle near the stage centre (seed 11) | Particle survey: textured patches only (cpu grains; a mems rough strip about 28 µm left at 2000x) | The particle technique needs a texture-patch fallback | Texture-patch selection by isotropy score. The page source suggests that challenge servers set incidental dust to 0 (`DUST`: "a server challenge sets it, default 0 there"), so a texture patch is the primary target, not a particle. **Planned v2.2** |

## 5. Screenshots of the cases where v2.1 did worse than the provider

[screenshots/index.md](screenshots/index.md) has every case (cpu, mems, pic, insect; 10,000x far and
near, 2000x). Each panel shows four columns:
- start;
- provider end;
- v2.1 end;
- autoFocus / autoStig reference.

It has three rows:
- full frame;
- 2x crop of the most structured region;
- log power spectrum of the crop (an elongated spectrum means astigmatism).

Typical cases:

![cpu near, line-focus trap](screenshots/cpu_10000x_v21b_10k_near_t1.png)

*cpu, 10,000x, near start, trial 1: line-focus trap. v2.1 ends sharp along one direction only (problem
9).*

![mems near, one orientation](screenshots/mems_10000x_v21b_10k_near_t2.png)

*mems, 10,000x, near start, trial 2: one dominant line direction leaves a stigmator axis unconstrained
(problem 10).*

![pic far](screenshots/pic_10000x_v21b_10k_far_t1.png)

*pic, 10,000x, far start, trial 1: nearly featureless field under the cladding; the image shifts with
focus (problem 11).*

## 6. Specimen atlas: every specimen and its alignment problem

Every specimen was imaged in a fresh sandbox session (seed 11, stage centre) with
`scripts/sandbox_specimen_atlas.py`.

At 100x, 2000x and 10,000x the simulator's own autoCB / autoFocus ran first (plus autoStig at 10,000x),
then one 1024 x 768 frame was taken.

At 10,000x, a fast-scan (256 x 192, 3 µs) measurement followed:
- a 9-point focus sweep around autoFocus;
- ±0.3 stigmator probes on each axis;
- the image shift between -25 and +25 µm defocus (phase correlation, Hann window, 1 px = 50 nm).

If the specimen reported charging at 10,000x, it was then vented, coated with Au, pumped down and
re-imaged. Figures and table: `atlas_figure.py`.

### 6.1 What the atlas shows

1. **Charging is the rule, not the exception.**
   - 11 of 12 specimens report `charging` at 10,000x; only mems does not.
   - On insect, tpp and asic the 10,000x frame is 100 % white, and on photonic (SiN) 82 %. On metalens the
     fast-scan frames went from 48 % to 100 % white during the sweep: charge builds with dose.
   - **Au coating removed the charging on all 11** and moved autoFocus by at most 1 µm. It took 10.5 s
     of simulated time each time.
   - Correction (added after the follow-up probes, section 7): the white fraction fell to 0 to 3 % on
     all 11, but on tpp, asic, photonic, resist and optics the coated 10,000x field is 40 to 70 % black,
     with brightness 50 / contrast 100 (the ceiling). These specimens are signal-limited, not only
     charging-limited.
   - This confirms the team rule: coat first, then low vacuum, then a smaller spot, then lower kV.
2. **Some stage centres have nothing to align on.**
   - optics: the centre falls in the gap between the two chips (see 100x). The fast scan is 97 % black
     and the field stays featureless even after coating.
   - resist: the fast scan is 91 % black (sparse speckle).
   - soimems: the field is almost flat; the focus peak is only 1.3x the floor.

   No focus metric works on such fields. The controller must first find a structure, for example by a
   low-magnification survey and a stage move, and only then align.
3. **The final lens is misaligned on this seed.** The image moves 210 nm between -25 and +25 µm of
   defocus on mems, cpu and pic, 140 nm on photonic and 99 nm on dielectric. That is the wobble symptom:
   the objective aperture is off-axis. It is a hidden, seeded misalignment, and the simulator's
   `autoLens` can serve as the reference for our own wobble alignment.
4. **The stage-WD prior is within 15 µm of v2.1's -90 µm offset on 10 of 12 specimens, and badly wrong on insect.**
   autoFocus lies 83 to 105 µm below the stage WD on 10 specimens. On insect it is 416 µm below (a tall
   specimen; unchanged after coating, so not a charging artifact). On optics it is 21 µm below, measured
   on a featureless field. A prior therefore has to be verified.
5. **One orientation is not enough for stigmation.** At 10,000x the mems field holds a single vertical
   edge. A ±0.3 stigmator detuning lowers sharpness by only 33 %, against 76 to 86 % on textured fields.
   cpu, dielectric, pic and photonic all show the same isotropic substrate texture at the stage centre.
   That texture is ideal for stigmation, and it is the kind of patch the reduced-area method should look
   for.

| Specimen | Charging 2000x / 10,000x | White pixels 10,000x | autoCB contrast 10,000x | Fast-scan sweep | Focus peak / floor | Stig ±0.3 drop | Image shift, -25 to +25 µm (nm) | autoFocus minus stage WD (µm) | After Au coat |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| MEMS device | no / no | 1 % | 77 | usable | 4.2 | 33 % | 210 | -83 | (not needed) |
| CPU die | yes / yes | 2 % | 59 | usable | 14.5 | 86 % | 210 | -105 | no charging, 2 % white |
| Insect biosurface | yes / yes | 100 % | 67 | not usable (100 % white) | n/a | n/a | n/a | -416 | no charging, 3 % white |
| Dielectric SiO2 on Si | yes / yes | 3 % | 76 | usable | 8.7 | 83 % | 99 | -85 | no charging, 1 % white |
| TPP 3D prints | yes / yes | 100 % | 100 | not usable (100 % white) | n/a | n/a | n/a | -83 | no charging, 0 % white |
| Photonic IC (SOI) | yes / yes | 47 % | 70 | usable, up to 55 % white | 6.7 | 81 % | 210 | -86 | no charging, 2 % white |
| Diffractive optics | yes / yes | 0 % | 100 | not usable (97 % black) | n/a | n/a | n/a | -21 | no charging, 1 % white |
| Photoresist on Si | yes / yes | 0 % | 100 | not usable (91 % black) | n/a | n/a | n/a | -83 | no charging, 0 % white |
| SOI MEMS sensor | no / yes | 14 % | 73 | usable, up to 20 % white | 1.3 | 19 % | n/a (weak correlation) | -88 | no charging, 3 % white |
| Photonic IC (SiN) | yes / yes | 82 % | 83 | usable, up to 79 % white | 5.1 | 76 % | 140 | -84 | no charging, 0 % white |
| Mixed-signal ASIC | yes / yes | 100 % | 100 | not usable (100 % white) | n/a | n/a | n/a | -91 | no charging, 0 % white |
| TiO2 metalens | yes / yes | 30 % | 26 | not usable (white rose to 100 % during the sweep) | n/a | n/a | n/a | -83 | no charging, 1 % white |

"Not usable" means a frame of the fast-scan measurement was more than 90 % white or black, so no
sharpness figure from it is meaningful. Image shifts are quantised to 50 nm.

### 6.2 All specimens side by side

![All specimens at 100x](atlas/overview_100x.png)

![All specimens at 2000x](atlas/overview_2000x.png)

![All specimens at 10,000x](atlas/overview_10000x.png)

*At 100x every specimen is recognisable. At 2000x charging already whitens insect, tpp, pic, photonic,
asic and metalens. At 10,000x six fields cannot be aligned as they are: insect, tpp and asic are white;
optics and resist are black; metalens whitens during the fast scan.*

### 6.3 Each specimen and its alignment problem

Each panel shows 100x, 2000x, 10,000x, 10,000x after Au coating (when it charged), and the 10,000x
fast-scan sharpness against focus offset, with the ±0.3 stigmator probes at zero offset.

**MEMS device.** Does not charge. At 10,000x the field holds one vertical edge, so one stigmator axis is
weakly constrained (stig drop 33 %). This is why v2.1's mems stigmation lagged the provider's from near
starts. Final-lens shift: 210 nm.

![mems](atlas/mems.png)

**CPU die.** Charges from 2000x (oxide; streaks on the right of the 2000x frame), but stays usable. The
best alignment target of the set: peak / floor 14.5, stig drop 86 %. Coating changes autoFocus by 1 µm.
Final-lens shift: 210 nm.

![cpu](atlas/cpu.png)

**Insect biosurface.** Charging makes it 50 % white at 2000x and 100 % white at 10,000x, so there is
nothing to align on. After Au coating the compound-eye structure is sharp, with 3 % white. Best focus is
416 µm below the stage WD, which breaks any fixed WD offset. **Coat first, always.**

![insect](atlas/insect.png)

**Dielectric SiO2 on Si.** The simulator's charging test specimen. It charges but remains alignable at
the stage centre (peak / floor 8.7). Coating removes the charging.

![dielectric](atlas/dielectric.png)

**TPP 3D prints (polymer).** 100 % white at 2000x and 10,000x, with autoCB at its ceiling. After coating
the field is dim and low in contrast (a corner of a print), so it needs coating, an exposure correction,
and probably navigation to a print.

![tpp](atlas/tpp.png)

**Photonic IC (SOI).** Half the 10,000x field (the oxide cladding) saturates; the other half carries the
substrate texture and gives a clean focus peak (6.7). Coating brings the field to 2 % white. Final-lens
shift: 210 nm. This was the specimen on which no controller converged in section 3.

![pic](atlas/pic.png)

**Diffractive optics.** At the stage centre the beam lands in the gap between the two glass chips. The
frame is black, and featureless even after coating. **Navigation needed:** the DOE and the metalens chip
are visible at 100x.

![optics](atlas/optics.png)

**Photoresist on Si.** Almost black at 2000x and 10,000x (sparse speckle), with autoCB at its ceiling.
**Navigation needed:** the alignment crosses are visible at 100x.

![resist](atlas/resist.png)

**SOI MEMS sensor.** Charges only at 10,000x. The field is a flat area with one corner, so the focus curve
is nearly flat (1.3). This matches the earlier finding that its dense sweep and autoFocus disagree by
322 µm. **Navigation needed** to the electrode comb.

![soimems](atlas/soimems.png)

**Photonic IC (SiN).** 82 % white at 10,000x, with autoCB at its ceiling at 2000x. The remaining texture
still gives a focus peak (5.1). Coating removes the saturation.

![photonic](atlas/photonic.png)

**Mixed-signal ASIC.** 100 % white at 10,000x and streaked at 2000x, with autoCB at its ceiling. Coating
brings it to 0 % white, but the field is then 43 % black with autoCB still at its ceiling (signal-limited,
section 7).

![asic](atlas/asic.png)

**TiO2 metalens.** The pillar lattice is visible at 10,000x, but the fast scan whitens from 48 % to 100 %
during the sweep: dose-driven charging in real time. After coating the lattice is clean, with 1 % white.

![metalens](atlas/metalens.png)

### 6.4 What the atlas changes in the plan

| Finding | Specimens | Action |
|---|---|---|
| Charging, saturated frames | 11 of 12 | Charging guard as the first step: coat (10.5 s), then exposure. Then rerun the validation on coated insect, tpp, pic, photonic, asic and metalens, which today have no valid reference |
| No structure at the stage centre | optics, resist, soimems | Feature finder: survey at low magnification and move the stage to the nearest textured structure before aligning |
| Final-lens shift of 100 to 210 nm per 50 µm | mems, cpu, pic, photonic, dielectric | Wobble alignment of `apX` / `apY`, checked against `autoLens` |
| Single orientation | mems (soimems corner) | Reduced-area stigmation on an isotropic patch; the substrate texture of cpu, dielectric, pic and photonic is the model patch |
| WD prior off by 330 µm | insect | Keep the prior as a probe only; verify (already in v2.1) |

## 7. Follow-up probes: the open concerns, tested

After the first report, every open concern was tested in the sandbox: one experiment per fresh session,
seed 11 ([sandbox_concerns_probe.py](../../../scripts/sandbox_concerns_probe.py), the coated-first atlas
`sandbox_specimen_atlas.py --coated`). Tables: [data/concerns/concerns_tables.md](data/concerns/concerns_tables.md),
[data/concerns/linefocus_table.md](data/concerns/linefocus_table.md),
[data/atlas/atlas_coated_table.md](data/atlas/atlas_coated_table.md).

### 7.1 Concern, test, result

| # | Concern | Test | Result | Consequence |
|---|---|---|---|---|
| C1 | Is the next frame after a write fresh? | 12 kinds of write (focus, stigmator, contrast, brightness, beam shift, stage, kV, spot, detector, magnification, resolution), frames 1 and 2 frame times later | All fresh after one frame time (sharpness within ±1.4 %). Only a detector change left old rows: 2.6 %, median +2.1 % | v2.1 already waits one extra frame after scan and detector changes. Nothing to change |
| C2 | Is the drift charging, and can it be stopped without coating? | Image shift at fixed settings on cpu, insect and mems; then `clearHistory` (cpu, insect) or `home` (cpu) | mems (no charging): 1 nm/s. cpu 111 to 137 nm/s, insect 282 nm/s, always at +29°. After `clearHistory` 96 / 264 nm/s, after `home` 137 nm/s | Only a coat (or low vacuum) stops it. `clearHistory` cannot isolate trials |
| C3 | Beam-shift and stage calibration | ±1 and ±3 µm steps at 10,000x, differences of two steps (cancels the drift) | Stage: +41.2 / +39.7 px per µm (1 µm per µm at 24.8 nm per px; the image moves with the stage, as in the README). bsX +36.6, bsY -38.2 px per µm (opposite sign in y). The frame after a stage move is settled | The structure finder uses the README stage kinematics. Beam shift needs its own sign in y |
| C4 | Does final-lens misalignment matter? | Aperture grid, Jacobian, one-step solution, `autoLens` (cpu, 10,000x) | Image swing 7 px per 50 µm of focus at the start. Our one-step solution left 1.7 px, `autoLens` 1.9 px. Best-focus sharpness +0.8 % | Not worth the frames. Dropped from v2.2 |
| C5 | Is the stigmator optimum a property of the field or of the column? | autoStig and autoFocus at stage offsets of ±200 µm and at 2000x, 5000x and 10,000x, on cpu and mems | Stigmators the same within ±0.003 everywhere, and identical on cpu and mems. Best focus within 11 µm | Align on any good patch and carry the result back: the v2.2 structure finder |
| C6 | Does the metric peak at an astigmatic line focus? Does a direction-balanced metric help? | Focus sweeps (-150 to +150 µm, 15 µm steps) at stigmator errors of 0.3 in three directions, cpu and mems (figure below) | cpu: the provider metric peaks at a line focus (-43, +39, -41 µm), the true focus between them at 0.6 to 0.9 of the peak. The balanced metric does the same (+40, +4, -38 µm). The direction ratio drops to 0.24 to 0.46 at both line foci and is 0.8 to 0.98 at the midpoint. mems: one peak, moved by up to 42 µm; the stigmator error changes its sharpness by only 8 to 35 % | Line-focus jump in v2.2 (midpoint focus, error from the line foci). Balanced metric not adopted. Stigmators on an isotropic patch |
| C7 | Why did v2.1 fail on cpu at 10,000x? | Re-analysis of all v2.1 trials against the start stigmator error | Every cpu failure started with an error of 0.24 to 0.29. In v21b t1 (0.29) it ended at +43.7 µm (with prior) and -40.6 µm (without): the two line foci. Starts with errors of 0.16 or less ended at 0.01 to 0.06 | Same as C6 |
| C8 | Does coating make the specimens alignable? | Coated-first atlas: Au coat, then 2000x and 10,000x, sweep, stigmator probes, drift (figure below) | Alignable after the coat: cpu, insect, dielectric, pic, soimems, metalens (focus peak / floor 5.9 to 291, stigmator drop 46 to 99 %, no drift). soimems improved from 1.3 to 5.9. tpp, asic, photonic and resist are dark at the autoCB ceiling (65 to 68 % black); optics stays flat | Coat when the field is saturated or drifts. Dark specimens are short of signal, not only charging (C9) |
| C9 | Why are some coated specimens dark? | Exposure of the uncoated atlas at 100x | tpp, asic, photonic, resist and optics are already dark at 100x, uncoated and not charging (autoCB at brightness 50 / contrast 100, 39 to 80 % black). The charging glare is their only bright signal | Probe of detector and spot (section 7.4) |
| C10 | Does a 3 x 3 spike filter help? | Offline on live frames | No gain on the provider metric (cpu repeat CV 0.8 to 2.1 %) | Dropped |
| C11 | Does the line-focus model hold beyond cpu seed 11 (other seed, scan rotation, other specimen)? | Stigmator errors of known size and direction (|A| 0.15 to 0.45, 8 directions at 0.3), 7 focus frames around the predicted line foci, on cpu seeds 11 and 23, cpu with srot 0.5 rad, dielectric (section 7.2) | Orientation within 1 to 4° of theta = 90° - phi / 2 (median), in all four runs. The scan rotation turns the specimen in the image (28.6°) but not the astigmatism: the coupling is 0. Midpoint = focus within -6 / +2 µm. Half distance = sqrt((150 |A|)² - (19 µm)²), not 150 |A| | Scan rotation removed from the estimate (it would have turned the direction by 57° at srot 0.5). Size model: candidate depth-of-focus term (section 7.2) |

![Focus sweeps at fixed stigmator errors](figures/fig_linefocus.png)

*Focus sweeps at stigmator errors of 0.3 (cpu, mems; 10,000x, 256 x 192, 3 µs). Top two rows: the
provider metric and the direction-balanced metric, relative to the stigmated peak (log scale). Bottom: the
structure-tensor direction ratio (1 = isotropic blur). On cpu the astigmatic curves have two humps, one
at each line focus (±45 µm), and the ratio dips at both. On mems (one edge direction) there is a single
peak and the ratio is low at every focus.*

![Drift at fixed settings](figures/fig_drift.png)

*Image shift at fixed settings. Charging specimens drift steadily (cpu 111 to 137 nm/s, insect 282 nm/s,
always at +29°). mems does not charge and does not drift. `home` does not stop the drift.*

![All specimens coated first, 10,000x](atlas/overview_coated_10000x.png)

*All specimens Au-coated first, 10,000x, after autoCB and autoFocus (mems does not charge and was not
in this run). Charging is gone everywhere. tpp, asic, photonic and resist are dark with autoCB at its
ceiling, and optics is flat.*

### 7.2 Line-focus calibration across seed, scan rotation and specimen

[sandbox_concerns_probe.py](../../../scripts/sandbox_concerns_probe.py) `lfa`: at 10,000x (256 x 192, 3 µs,
the v2.2 working scan), after autoFocus / autoStig, the stigmators were offset by a known error (|A| 0.15,
0.20, 0.45 at one direction each, 0.3 at 8 directions) and 7 frames taken at the predicted line foci and the
midpoint. Analysis: [lfa_analysis.py](lfa_analysis.py) (peak-refined line foci, and the v2.2 estimate on the
same frames), table [data/concerns/lfa_table.md](data/concerns/lfa_table.md).

| Run | Orientation error, median [max] | Midpoint, median [range] | v2.2 estimate: direction error, median | Both line foci found |
|---|---:|---:|---:|---:|
| cpu seed 11 | 1° [6°] | +0 [-6, +0] µm | 1° | 11 / 11 |
| cpu seed 23 | 4° [42°] | +0 [-6, +1] µm | 5° | 8 / 11 |
| cpu seed 11, srot 0.5 rad | 2° [13°] | +0 [-1, +2] µm | 5° | 11 / 11 |
| dielectric seed 11 | 1° [4°] | -0 [-1, +0] µm | 3° | 11 / 11 |

- **Direction.** theta = 90° - phi / 2 holds on both seeds and both specimens. The single 42° case (seed 23,
  |A| 0.2) has a direction ratio of 0.67: no line focus, and v2.2 does not jump there (threshold 0.65).
- **Scan rotation.** With srot 0.5 rad the specimen is rotated by 28.6° in the image (cross-correlation
  peak), but the line-focus orientations moved by at most 8°. The sandbox applies the astigmatism in the
  scan frame. v2.2 had added srot to the measured angle; that would have turned the corrected direction by
  57°. Fixed (`LfaModel.srot_coupling = 0`) before the v2.2 validation runs.
- **Size.** The half distance h is not linear in |A|. A least-squares fit gives
  h = sqrt((149 |A|)² - (19 µm)²) (rms 3.1 µm; linear fit k = 135 µm, rms 4.4 µm). k = 150 is the
  colleague's value. The 19 µm term is where the two line foci merge within the depth of focus. Read back
  as |A| = sqrt(h² + (19 µm)²) / 150, the size error drops from a median of 0.029 (150 |A|, the current
  v2.2) to 0.006. v2.2 was validated with 150 |A| and its 1-D size search after the jump. The depth-of-focus
  term is a candidate that would save some of those frames.
- **Misses.** All three misses are on seed 23. Two are small errors (0.15 and 0.2, line foci within
  ±18 µm). The third is |A| 0.3 at 270° (direction ratio 0.45 at -38 µm, 0.53 at the midpoint). In all
  three, v2.2 keeps v2.1's stigmator search.

![Line-focus calibration](figures/fig_lfa_calibration.png)

*Left: orientation of the sharp edges at the lower line focus against the direction of a stigmator error of
0.3, four runs, with the model 90° - phi / 2 (orientations are modulo 180°; each point is drawn on the
nearest branch). Right: half the line-focus distance against the error size, with v2.2's k = 150 µm per
unit and the linear fit (135 µm). Small errors sit below both lines: the line foci merge within the depth
of focus.*

## 8. Limitations

- One seed (11) and the stage centre only. Seeded misalignments, texture and particles change with the
  seed.
- 4 to 6 trials per specimen and regime. Differences of one or two runs are within noise.
- The reference is the simulator's own autoFocus / autoStig, which can be wrong on low-texture fields.
  The validity rules remove the clear cases, but not all.
- Charging drifts with dose. Runs late in a session see a different specimen state from early runs. The
  shuffled method order spreads this, but does not remove it.
- 2000x results for v2.1 come from one run of 4 trials per specimen.
- The specimen atlas is a single session per specimen. Its numbers describe the stage centre for seed 11, not the specimen in general.

## 9. Next steps (v2.2)

Status of the first plan, after the follow-up probes (section 7):

| Step | Status |
|---|---|
| Charging guard (problem 6) | In v2.2: coat when the field stays saturated (`charging_guard`); low vacuum if coating is locked |
| Spike filter (problem 8) | Tested, dropped (C10) |
| Direction-balanced metric (problem 9) | Tested, dropped: it also peaks at a line focus (C6) |
| Texture patch, then back to the original field (problems 10, 16) | In v2.2, on demand (after a hold or on a one-direction field); C5 shows the result transfers back |
| Final-lens alignment (problem 11) | Tested, dropped: +0.8 % (C4) |
| No stigmation below 5000x (problem 13) | In v2.2 |
| Line-focus trap (C6, C7) | In v2.2: line-focus walk, calibrated on 2 seeds, a scan rotation and 2 specimens (C11) |

Open:
1. Live validation of v2.2 as shipped (walk + stigmator revisit) on the starts of run `v22_10k_far`
   ([v2.2 report](../../../docs/alignment/v2_2_improvement_report.md), section 3).
2. Signal after coating: detector, spot, beam energy (10 to 30 kV) and coating material (Au, Pt, C) on the
   specimens that are dark after an Au coat; and whether a coat weakens the structure of a non-charging
   specimen (mems). Probe queued (`sandbox_concerns_probe.py signal`). If it helps: a signal check after the
   coat that raises kV or changes detector before aligning.
3. Low vacuum as the fallback when coating is locked (cone-angle): detector choice (etd, lvd, bse) and drift.
4. Uncoated charging specimens degrade over a session (cpu, section 3 of the v2.2 report): whether to coat on
   the `charging` read-out alone, not only on a saturated field. A team decision (time against image quality).
5. More seeds (23, 47) for the line-focus walk and the stigmator revisit.

Each step is judged by live sandbox runs from the same seeded starts.

## Reproducing

```
PYTHONPATH=src python scripts/sandbox_validate_alignment.py --specimens cpu mems pic insect --mag 10000 \
    --trials 6 --methods provider v21 v21_np --skip-sweeps --tag v21b_10k_far
PYTHONPATH=src python scripts/sandbox_specimen_atlas.py
python report/alignment/sandbox/summarize.py
python report/alignment/sandbox/stack_figure.py
python report/alignment/sandbox/atlas_figure.py
```

All scripts use the sandbox only, and each checks that no other sandbox session is open before it
starts.
