# SEM 3.2 alignment: v2.2 improvement report

**Version:** v2.2 `PreparedCalibrator` in
[prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py), with the preparation steps in
[specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) and a `before_stig` hook added to v2.1's
`adaptive_align` ([coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py);
v2.1 behaviour unchanged when the hook is not set)

**Previous version:** v2.1 `CoarseToFineCalibrator` ([v2.1 report](v2_1_improvement_report.md))

**Next version:** v2.2.1 ([v2.2.1 report](v2_2_1_improvement_report.md)): the same class with a streak gate and a remedy retry on by default.

**Reference:** provider baseline `ColumnCalibrator.align_column`

**Owner:** Mengkun Tian (SEM image optimization). **Date:** 16 Dec 2026.

**Status:** offline tested; live sandbox validation finished (section 3): success in 19 of 21 clean far
starts, against 7 of 21 for the provider. Tested on the three practice problems that could be started
(track-short, gap-particle, cone-angle; never submitted). gap-particle aligned; cone-angle still fails
([practice report](../../report/practice/README.md), with screenshots). Not run on scored challenges.
Handover summary: [report/handover](../../report/handover/README.md).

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
| Gun | none (the sandbox gun is aligned) | `align_gun` first, when the `gunTransmission` read-out is below 0.95: for gtX, gtY, gsX, gsY in turn, three settings and the vertex of a parabola in log T (about 12 writes, no frames). Then a watchdog: every frame's read-outs carry the transmission, and below 0.9 the gun is re-aligned and the frame taken again (at most 3 times per alignment) | Practice runs start with the gun misaligned and `autoSource` locked (T 0.036, 1.2 pA, frames of noise). Later in the run the gun controls were rewritten without any write of ours (section 3). The watchdog reads a value that comes with each frame anyway, so it costs nothing until it fires |
| Network errors | retried on HTTP 429 / 503 | also retried on transport errors (read timeouts, connection resets), 2 / 4 / 6 s apart | Practice run: one `wait` got no reply within the client's 120 s timeout on a busy server, and the 2000x alignment was lost. All requests the controllers send are idempotent (absolute values, read-outs, waits) |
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

### Live sandbox

Runs `v22_10k_far` (provider, v2.1 and v2.2 with the line-focus probe, the version at the start of the
run, in shuffled order) and `v22w_10k_far` (v2.2 as shipped: walk + revisit) on the same seeded starts
([sandbox_validate_alignment.py](../../scripts/sandbox_validate_alignment.py) `--draw-as 3`): 10,000x, start
defocus 100 to 300 µm, stigmator error 0.1 to 0.3, seed 11; cpu and mems uncoated, pic and insect
Au-coated before the reference. Success = focus within 20 µm and stigmator error within 0.05 of the
simulator's autoFocus / autoStig. Tables:
[v22_tables.md](../../report/alignment/sandbox/data/v22/v22_tables.md).

| 4 specimens, clean trials | Provider | v2.1 | v2.2 (probe) | **v2.2 (walk + revisit)** |
|---|---:|---:|---:|---:|
| Success | 7 / 21 | 7 / 20 | 12 / 20 | **19 / 21** |
| Focus within 20 µm | 12 / 21 | 12 / 20 | 17 / 20 | **19 / 21** |
| Median focus error | 5.9 µm | 11.3 µm | 5.2 µm | **2.3 µm** |
| Median stigmator error | 0.092 | 0.121 | 0.047 | **0.032** |
| Line-focus starts (\|A\| ≥ 0.24) solved | 1 / 8 | 1 / 7 | 5 / 7 | **7 / 8** |
| Median frames | 31 | 34 | 43 | 39 |
| Median requests | 104 | 114 | 142 | 128 |

- By specimen, v2.2 as shipped succeeded on cpu (trials 0–2) 3 / 3, mems 4 / 6, pic 6 / 6 and insect 6 / 6.
  The two misses are on mems (one dominant edge direction).
- **Line-focus trap (cpu trial 1, start error 0.29):** the provider ended at +39.6 µm with 0.305 and v2.1 at
  −43.1 µm with 0.280, each at one of the two line foci. Both v2.2 versions ended within 2 µm with a
  stigmator error ≤ 0.011.
- **The walk removed the probe's cost** where there is no second line focus. Median frames fell from 43 to 39.
- **Cost against the provider:** about 25 % more frames and requests. Wall times are not comparable between
  the two runs: the first shared the server with practice runs (about 1.2 s per request), the second ran
  alone (about 0.4 s per request).
- **Degraded cpu field (trials 3–5) is reported apart.** In the first run all three methods failed or held
  there. v2.2 as shipped, in a fresh session, solved 2 of 3. Not a like-for-like comparison.

**Charging guard, very far starts** ([sandbox_v22_guard.py](../../scripts/sandbox_v22_guard.py), uncoated,
1.0 to 1.9 mm out of focus, 2 trials each):

- pic: v2.2 coated and ended within 2.5 µm with stigmator errors 0.011 and 0.023. v2.1 held.
- metalens: v2.2 coated and ended within 12 µm, but its stigmator errors (0.077 and 0.093) were above 0.05.
- insect: **both v2.1 and v2.2 failed.** The instrument reported charging, but the frames were under both
  guard thresholds (clipped 15 % and 2 %, changing rows 3 % and 2 %), so v2.2 did not coat. Proposed:
  coat and align again when the first pass holds and the instrument reports charging.

**Signal probe (dark coated specimens: tpp, asic, photonic, resist; 10,000x, autoCB):**

- With the ETD detector a higher kV makes them darker: 26–28 % black at 10 kV, 75–86 % at 30 kV.
- With BSE a higher kV fixes them: 0–3 % black from 20 kV.
- A larger spot fixes both: ETD 0 % black at spot 9 (15 kV).
- The rule "if the coat weakens the signal, raise kV" therefore holds only with BSE. Not yet in the code.

### Practice runs (track-short, gap-particle and cone-angle, never submitted)

The user allowed practice runs (`try-hunt-*`, title "Practice (0 points)") for testing only, never
submitted. All nine practice briefs were readable and all nine titles start with "Practice". A guarded
client ([practice.py](../../src/sem_defect_hunt/practice.py)) refuses submit, feedback, new sessions and
anything outside verified practice ids. Give-up and restart go only through explicit methods
(`give_up_practice`, `restart_practice`), used with the user's approval: two give-ups to free session
slots and one restart of cone-angle. Scripts:
[practice_column_probe.py](../../scripts/practice_column_probe.py),
[practice_gun_probe.py](../../scripts/practice_gun_probe.py).

| Finding | Measured | Consequence |
|---|---|---|
| The gun starts misaligned | T 0.036, 1.2 pA at 6 kV, spot 7: every frame was noise, so no alignment could work | `align_gun` (above): T 1.000, 32.7 pA. Two alignments from different starts found the same optimum, (gtX, gtY, gsX, gsY) = (-0.0881, -0.352, 0.1886, -0.2806) |
| The transmission is an exact separable Gaussian | T = exp(-sum k (x - x*)^2), k = 16.7 for the tilts and 10 for the shifts (0.1 off: 0.846 and 0.905); all 56 read-outs of the two alignments fit within 1.3 % | The parabola vertex in log T is exact: one round of 3 settings per axis is enough |
| The gun controls get rewritten | In both column runs the controls were later found at (-0.1975, -0.011, 0.124, -0.0266), T 0.059, 1.9 pA, between the current-vs-spot read-out and the first frame of v2.2 at 2000x. None of our code writes them after `align_gun`. Not the trigger, tested one at a time with T staying 1.000: resolution, dwell, magnification, one frame, 5 s idle, spot 5 and back, `beamShiftReset`, hv +1 kV and back; later also focus −20 µm, brightness, contrast, stigX and stigY. The trigger is still unknown; it never happened on cone-angle | The 10,000x alignments of both runs ran on noise (hold, flat focus curve), so the run gives no alignment result. The watchdog (above) re-aligns as soon as a frame shows it |
| Probe current against spot | spot 3: 3.5 pA, 5: 10.7 pA, 7: 32.7 pA (gun aligned); hv +1 kV: 34.3 pA | A higher spot number gives more current here |
| Survey magnification | At 500x the survey did not reach the textured area. At 200x it moved the stage 278 µm to a patch with 8.8x the centre's texture | A 200x survey is needed when the start field is featureless |
| Survey ignored the rotation (gap-particle) | The practice stage starts rotated (srot + rot = 306°). The survey move used unrotated kinematics and went about 250 µm from the chosen patch; 10,000x ended on hold with the focus 3.6 mm past the WD. With `find_structure` rotation-aware: ready, stigmators corrected (52 frames, 46 s of budget) | Fixed (unit test at 0° and 306°) |
| Stage move back tore a frame | With `settle_frames = 0` the first frame after the 280 µm move back mixed two fields | Fixed: stage keys get one extra settle frame |
| Focus does not carry back on a tilted stage | Tilt 28°: 277 µm of travel is up to about 130 µm of height, five depths of field at 10,000x; the start field stays blurred with the patch's focus | Open: geometric prediction plus a short focus search |
| Charging streaks | Line streaks clip 0 to 17 %, under the guard's 20 % trigger | Detection fixed: a two-frame streak test (rows that change between two frames). **The remedy did not work on cone-angle:** an earlier version of this row said low vacuum removed the streaks, but the clean frames came after a survey move. At the start position the streaks stayed at 17–29 % of the rows at 60 Pa in both runs, and on any fresh area they build up again within about 10 frames. The low-vacuum wait now waits for the pressure |
| cone-angle focus search (metalens, coating locked) | First run: the search ran to WD −7.7 mm (the lens limit). With the streak test and a focus window of WD ± 1 mm (`focus_window_m`) it stayed in the window but ended at its edge. Re-test after a restart: streaks at the start position throughout, also in low vacuum; v2.2 reported **"ready" at 2000x on streak frames**; at the test structure 92 µm away both scores peak at WD − 90 µm at 2000x, but 10,000x low-vacuum frames are noise (hold). The streaks grew as the search went out, which explains the window-edge result | Open. Proposed: re-check streaks after a remedy and never report ready on streak frames; test BSE and higher pressure; longer dwell in low vacuum at 10,000x. `align_aperture` ran on streaks and stays unvalidated (off by default) |
| Time budget | `state()["run"]`: timing "wall", 1200 s and 420 actions. The run used 1083 s for 310 actions. Idle time between our requests counts in full (4838 s an hour later), engine waits do not. A run that receives only reads stays open past the budget, but the first write after it ends the run (`409: time budget spent`, status `budget-time`). With the sandbox validation running at the same time, requests took about 1.7 s each | Wall time, not the action count, is the limit. Do not pause inside a run, and do not run sandbox jobs during a challenge run |
| Restart re-randomises hidden misalignments | A restart of cone-angle kept every visible start control but moved the gun optimum from (−0.344, 0.035, −0.117, −0.273) to (0.344, −0.035, −0.273, 0.117) | Align the gun on the read-out every run; never hard-code an optimum |

## References

- Ong, K. H., Phang, J. C. H., & Thong, J. T. L. (1997). A robust focusing and astigmatism correction
  method for the scanning electron microscope. *Scanning*, 19(8), 553-563.
  https://doi.org/10.1002/sca.4950190805. The same family of method: astigmatism read from the anisotropy
  of under- and over-focused images (there in the Fourier domain; here with the structure tensor).
- Line-focus midpoint rule and 150 µm per unit: a colleague's cone-angle procedure (branch
  nj/integration-v1, `lab/policies/nj_cone.py`), confirmed live on cpu.
- Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall. (The v2.1 search.)
