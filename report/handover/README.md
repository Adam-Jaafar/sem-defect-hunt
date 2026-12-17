# SEM image alignment: handover report

**From:** Mengkun Tian (owner of SEM image optimization: column alignment).
**For:** Yilong, who takes over the API access and makes the overall decisions.
**Date:** 16 Dec 2026. **Branch:** `mengkun/v2.2-sandbox-validation`.

This report says what the alignment does, what policy it follows, how well it works, what went wrong on
the way, what we tried that did not work, and what I recommend. Where a problem is not solved, it says so,
with screenshots. Details are in the linked reports:

- [Practice report](../practice/README.md): the v2.2 runs on practice problems 1–9.
- [Sandbox report](../alignment/sandbox/README.md): live sandbox validation and the specimen atlas.
- Version reports: [v2](../../docs/alignment/v2_improvement_report.md),
  [v2.1](../../docs/alignment/v2_1_improvement_report.md),
  [v2.2](../../docs/alignment/v2_2_improvement_report.md).

No scored challenge (`hunt-*`) was ever started, read or submitted. No practice answer was submitted.

---

## 0. One-page summary

**What I owned.** Getting a usable, sharp image: gun, charging, exposure, focus and stigmators. I did not
own the hunt itself (finding the defect, measuring, answering).

**Where it stands.** v2.2 (`PreparedCalibrator`) is the current version.

| | Evidence | Verdict |
|---|---|---|
| Works | Sandbox, 10,000x, far starts, 4 specimens: success (focus within 20 µm and stigmators within 0.05) in **19 of 21** trials, against 7 of 21 for the provider and 7 of 20 for v2.1. It escapes the astigmatic line-focus trap (7 of 8), where the provider and v2.1 solve 1 each. Cost: about 25 % more frames than the provider | **Use it** |
| Works | Practice: the misaligned gun at the start (transmission 0.04, frames of pure noise) is fixed in about 12 writes and 10 s, with no frames. The survey finds a patch and aligns there on a rotated stage (gap-particle: ready, stigmators corrected) | **Use it** |
| Partly works | Charging: coating removes it on all 11 charging sandbox specimens. Where coating is locked (cone-angle), the guard switches to low vacuum, **but on cone-angle low vacuum did not stop the streaks** | Coating: use it. Coat-locked: **open** (sections 4.7, 4.8) |
| Does not work | cone-angle (metalens, coating locked): dose-driven streaks at the start position survive low vacuum; v2.2 then reports a **false "ready"** on streak frames; at the test structure the 10,000x low-vacuum frames are too noisy | **Open** (sections 4.8, 4.13) |
| Does not work | Uncoated insect from very far starts (1.4 to 1.9 mm out of focus): no method aligns it | **Open** |
| Unknown | Six of the nine practice problems were already finished when I started, and were not re-tested | Needs restarts |

**Decisions for you** (my recommendation in bold; reasons in section 5):

1. Which alignment the hunt uses: **v2.2 with its defaults** (`PreparedCalibrator()`), wrapped in
   `LiveAlignmentSession`. The provider's `ColumnCalibrator` has no gun or charging handling, so on a
   practice start (gun misaligned, frames of noise) it would sweep noise.
2. Aperture alignment (`aperture=True`): **keep it off.** It is unvalidated: the sandbox could not measure it, and
   on cone-angle it ran on streak frames and kept the start aperture (section 4.9).
3. Time budget: the score falls with wall time, and idle time counts. **Run each challenge as one script
   with no pauses**, and align once at the magnification the answer needs.
4. Coat-locked challenges (cone-angle): low vacuum at 60 Pa is **not enough**. **Test the BSE detector and a
   higher pressure in the sandbox first**, align on the test structure rather than the start field, and use
   a longer dwell at 10,000x in low vacuum (sections 4.7, 4.8).
5. Dark coated specimens (tpp, asic, photonic, resist): **raise the spot**, or switch to **BSE at ≥ 20 kV**.
   With the ETD detector a higher kV makes them darker (section 4.7).
6. Charging guard: **add "coat and retry when the first pass holds and the instrument reports charging"**
   (fixes insect, section 4.10) and **"check that the remedy worked; never report ready on streak frames"**
   (section 4.13).
7. Tilted stage: **re-focus on the target field** after any stage move of more than about 50 µm. The focus
   does not carry over.
8. The six untested practice problems: **restart them for testing** before the scored runs. Restart is
   allowed for practice only, and a restart re-randomises hidden misalignments (the gun optimum changed).

---

## 1. Scope and versions

| Version | Module | Idea | Result |
|---|---|---|---|
| Provider baseline | `ColumnCalibrator` in [provider_baseline.py](../../src/sem_defect_hunt/provider_baseline.py), frozen at 9c8d839 | Focus sweep with the Tenengrad + FFT sharpness score, then stigmator sweeps | Reference only. Live: 2 of 6 cpu far starts within 20 µm |
| v1 | `optimize_sem` in [image_control.py](../../src/sem_defect_hunt/image_control.py) | Exposure, 5-point focus, per-axis stigmators | Offline: 3x fewer frames than the provider. **Live: held at once on every far start** |
| v2 | `DirectionalSplitCalibrator` in [directional_alignment.py](../../src/sem_defect_hunt/directional_alignment.py) | Stigmators from the focus split between two edge directions (no extra frames) | Offline best of all (median focus error 1.3 µm). **Live: held at once on all 24 far starts** |
| v2.1 | `CoarseToFineCalibrator` in [coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py) | Rebuilt on live data: exposure first, coarse search at mag / 5, stage-WD prior, plateau-aware bracket, verification | First version that works live from far starts. cpu: 4 of 6 within 20 µm (provider 2 of 6) |
| **v2.2** | `PreparedCalibrator` in [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py) + [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) | v2.1 plus preparation: gun, charging, optional aperture, line-focus walk, stigmator revisit, structure survey, focus window | Current. Sections 2 to 4 |

The main lesson of the first three versions: **offline wins did not carry over to the live
instrument.** The offline mock had no stale frames, no charging, no clipping, no noise spikes and no
misaligned gun. Since v2.1 every decision is based on live sandbox measurements, and the offline mock only
checks the logic.

---

## 2. The alignment policy (v2.2 as shipped)

### 2.1 Flow

```mermaid
flowchart TD
    A[Start: fast scan 256x192, 3 us] --> G{Gun transmission < 0.95?}
    G -- yes --> G1[align_gun: 3 settings per axis,<br/>log-parabola vertex, about 12 writes, no frames]
    G -- no --> C
    G1 --> C{Already coated or in low vacuum?}
    C -- yes --> F
    C -- no --> C1[One frame: clipped > 20 %?<br/>Line rows > 10 % and charging? then a 2nd frame:<br/>changing rows > 6 %?]
    C1 -- spoiled --> C2{Coating allowed?}
    C2 -- yes --> C3[Coat Au: vent, coat, pump, beam on<br/>10.5 s simulated]
    C2 -- "no / refused" --> C4[Low vacuum 60 Pa, LVD detector,<br/>wait for the pressure]
    C1 -- fine --> F
    C3 --> F
    C4 --> F
    F[Focus window: stage WD +- 1 mm] --> P{aperture=True and mag <= 5000x?}
    P -- yes --> P1[align_aperture: focus wobble,<br/>2x2 Jacobian, Newton steps]
    P -- no --> V
    P1 --> V[v2.1 pass: exposure loop, probes, WD - 90 um prior,<br/>coarse search at mag/5, fine search, verification]
    V --> L{At the target mag >= 5000x:<br/>best frame at a line focus? direction ratio < 0.65}
    L -- yes --> L1[Line-focus walk: 4 to 6 frames,<br/>moves stigmators and focus together]
    L -- no --> S
    L1 --> S[Per-axis stigmator search +- 0.45,<br/>revisit the uncorrected axis; skipped below 5000x]
    S --> H{Status ready and stigmator signal?}
    H -- yes --> E[Back to the start field; return status]
    H -- "hold, or one edge direction only" --> Q[find_structure: survey at 500x or 200x,<br/>move to the most isotropic textured patch]
    Q --> V2[v2.1 pass again on the patch] --> E
    W[Watchdog on every frame: transmission < 0.9?<br/>re-align the gun, take the frame again, at most 3x] -.-> V
```

### 2.2 Each step: rule, reason and cost

| Step | Rule | Why (measured) | Cost |
|---|---|---|---|
| 0. Gun | If `gunTransmission` < 0.95: for gtX, gtY, gsX, gsY in turn, read T at x − h, x, x + h and move to the vertex of a parabola in log T | Practice runs start with the gun at 0 and T 0.036 to 0.057: every frame is noise. T = exp(−Σ k (x − x\*)²) exactly (k 16.7 for tilts, 10 for shifts), so one vertex per axis is exact | About 12 writes, 26 requests, 10 s. No frames |
| 0b. Gun watchdog | Every frame's read-outs carry T. If T < 0.9: re-align the gun, take the frame again. At most 3 times per alignment | In practice runs the gun controls were rewritten mid-run without any write of ours (cause unknown, section 4.2) | Free until it fires |
| 1. Charging guard | Skip if coated or in low vacuum. Otherwise one frame: spoiled if more than 20 % is clipped after an exposure correction, or if a second frame shows more than 6 % changing bright-line rows (checked only when more than 10 % of the rows are lines and the instrument does not report `charging: False`) | 11 of 12 sandbox specimens charge at 10,000x. Streaks clip only 0 to 17 % of a frame but add false sharpness | 1 frame, 2 if streaky |
| 1a. Remedy | Coat with Au. If coating is locked or refused: low vacuum (60 Pa, LVD detector), waiting until the pressure is at 90 % of the target. **Never lower kV or spot** | Au coating removed charging on all 11 specimens and moved the best focus by at most 1 µm | Coat about 8 requests, 10.5 s simulated. Low vacuum a few s |
| 2. Focus window | Every focus search stays within stage WD ± 1 mm | cone-angle: without it the coarse search ran to the lens limit (WD − 7.7 mm) on streaky frames | None |
| 2b. Aperture (off by default) | At ≤ 5000x: focus wobble ± 0.35 x the focus-curve width; image shift by phase correlation; 2 x 2 Jacobian from apX + 0.1 and apY + 0.1; up to 2 Newton steps | cone-angle: the field moved with focus. Not validated (section 4.9) | 8 to 10 frames |
| 3. v2.1 focus pass | Exposure loop (up to 4 steps); probes at ± 0.6 x the expected curve width; a probe at stage WD − 90 µm; coarse search at mag / 5 (at least 400x); fine search at the target magnification; Brent refinement in log(sharpness); "ready" only if the peak clearly beats another target-magnification frame | Sandbox: the best focus is WD − 81 to − 103 µm on cpu, mems and pic (insect − 415 µm, so the prior is only one probe). The capture range at 10,000x is only ± 110 to 170 µm | 20 to 35 frames |
| 4. Line-focus walk | At ≥ 5000x, if the best frame's structure-tensor direction ratio is < 0.65: move the stigmators by −t u and the focus by +150 µm x t together; one frame picks the sign, a ladder (0.1, 0.2, 0.35, 0.55, 0.85) brackets the peak, a parabola refines it | With a stigmator error ≥ 0.24, the sharpness peaks at the two line foci, not at the true focus. Provider and v2.1 end at a line focus (cpu: +40 and −43 µm) | 4 to 6 frames |
| 5. Stigmators | Per-axis search in ± 0.45, accepted only on a real gain; the axis not corrected is searched again after the other one was (`stig_revisit`). Skipped below 5000x | At 2000x the image quality was 1.0 even with a 0.22 stigmator error left. The revisit fixes an early, too-high reference frame (charging specimens wander ± 4 %) | 8 to 12 frames |
| 6. Structure survey | Only on a hold, or a line focus without a perpendicular one: a survey frame at 500x (200x in practice), 32 x 32 blocks scored by texture in all directions; move the stage (rotation-aware) to the best block if it beats the centre 3x; run the v2.1 pass again there | The stage centre is featureless on optics, resist and soimems. The stigmator optimum and the best focus are column properties (same within ± 0.003 and 11 µm over ± 200 µm on a flat stage), so they carry back | 2 to 6 frames plus a second pass |
| 7. Back | Stage back to the start position, one frame at the final settings | | 1 to 2 frames |

### 2.3 Status codes and what the caller should do

| Status | Meaning | What to do |
|---|---|---|
| `ready` | Focus verified; stigmators `corrected`, `checked` or `line_focus+...` | Use the image, after checking it for streaks: a "ready" on streak frames happened on cone-angle (section 4.13) |
| `focus_only` / stigmation `skipped` | Below 5000x, or no edges in two directions | Fine at low magnification. At high magnification, align on a patch first |
| `hold_focus_unverified` | The peak did not clearly beat the other frames | Do not trust the focus. Check the gun transmission and the frame for charging, then move to a textured field |
| `hold_flat_curve` | No focus peak at all | Usually noise: gun rewritten, featureless field, or too far out of focus |
| `hold_low_texture` | The first frame is featureless even after the exposure loop | Survey for structure |

### 2.4 Defaults

| Parameter | Default | Note |
|---|---|---|
| `fast_res`, `fast_dwell_s` | 256 x 192, 3 µs | About 1.3 s of wall time per frame including requests |
| `max_frames` | 36 per pass | |
| `coat`, `remedy` | `"auto"`, `"coat"` | Use `remedy="lowvac"` where coating is locked |
| `gun`, `gun_watch_t`, `gun_watch_max` | True, 0.9, 3 | |
| `focus_window_m` | 1 mm | Around the stage WD |
| `aperture`, `aperture_max_mag` | False, 5000x | Off until validated |
| `lfa_method` | `"walk"` | `"probe"` is the older variant |
| `stig_min_mag` | 5000x | |
| `find_patch`, `survey_mag` | True, 500x | **Use 200x in practice**: at 500x the survey did not reach the textured area |
| `stig_revisit` | True | |

### 2.5 How to call it

```python
from sem_defect_hunt.live_adapter import LiveAlignmentSession
from sem_defect_hunt.prepared_alignment import PreparedCalibrator

live = LiveAlignmentSession(session)            # session: a semtwin Session
locked = challenge_detail.get("locked") or []
cal = PreparedCalibrator(remedy="lowvac" if "coat" in locked else "coat", survey_mag=200.0)
result = cal.align_column(live)                 # status, stigmation, frame
print(result.status, result.stigmation, cal.last_result.prep)   # prep: gun, charging, survey log
```

`DefectHuntAgent` calls `calibrator.align_column(session)` with a raw session. v2.2 needs the
`LiveAlignmentSession` wrapper, which waits for fresh frames and retries network errors. Plugging v2.2 into
the agent therefore needs a two-line adapter. I did not edit the shared agent files.

### 2.6 Operating rules (learned the hard way)

- **The score uses wall time.** The practice scoring notes say t is the wall-clock time since the run
  started, minus the engine waits. `t_ref` is 900 s and the budget is 1200 s and 420 actions. **Idle time
  between requests counts in full.**
- **The run ends at the budget.** After 1200 s the next write is refused (`409: time budget spent`) and
  the status becomes `budget-time`. Reads still work. One cone-angle run was lost this way, because we
  stopped to analyse in the middle of it.
- **Never pause inside a run.** Run the whole challenge as one script and analyse afterwards.
- **Two session slots per operator,** shared between the sandbox and challenges. Do not run sandbox jobs
  during a challenge run: requests slowed from about 0.5 s to 1.7 s each.
- **Every frame costs about 1.3 s of wall time** (set, wait, image), and all of it counts toward t. The
  scored formula is not visible to us (practice shows `formula: "0"`, `base` 1, `t_ref` 900 s), so I
  cannot give the exact score per frame.
- **Guarded clients only.** `SandboxClient` ([sandbox.py](../../src/sem_defect_hunt/sandbox.py)) blocks
  every challenge endpoint. `PracticeClient` ([practice.py](../../src/sem_defect_hunt/practice.py)) works
  only on verified `try-hunt-*` ids and blocks submit. Give-up and restart are explicit methods
  (`give_up_practice`, `restart_practice`), and the client checks the practice id and session before
  sending them.

---

## 3. Evidence

### 3.1 Offline (mock instrument)

Over 420 paired starts, the medians were 32, 11 and 8 frames for the provider, v1 and v2, and the focus
errors 5.7, 8.2 and 1.3 µm. v2.2 against v2.1 on 36 astigmatic starts: stigmator error below 0.06 in 34
against 27, and all 14 line-focus starts solved. The mock is far kinder than the live instrument, so these
numbers only check the logic.

### 3.2 Live sandbox

![cpu line-focus trap](../alignment/sandbox/figures/fig_linefocus.png)

*Why the line-focus walk exists: with a stigmator error of 0.3 the sharpness has two humps, one at each
line focus (± 45 µm). The true focus between them scores only 0.6 to 0.9 of a hump.*

**Main validation.** 10,000x, far starts (100 to 300 µm out of focus, stigmator error 0.1 to 0.3), seed 11,
the same seeded starts for every method; cpu and mems uncoated, pic and insect Au-coated before the
reference. Success means focus within 20 µm **and** stigmators within 0.05 of the simulator's autoFocus /
autoStig ([v22_tables.md](../alignment/sandbox/data/v22/v22_tables.md)):

| 4 specimens, 21 clean trials | Provider | v2.1 | v2.2, line-focus probe | **v2.2 as shipped (walk + revisit)** |
|---|---:|---:|---:|---:|
| Success | 7 / 21 | 7 / 20 | 12 / 20 | **19 / 21** |
| Focus within 20 µm | 12 / 21 | 12 / 20 | 17 / 20 | **19 / 21** |
| Median focus error | 5.9 µm | 11.3 µm | 5.2 µm | **2.3 µm** |
| Median stigmator error | 0.092 | 0.121 | 0.047 | **0.032** |
| Line-focus starts (stigmator error ≥ 0.24) solved | 1 / 8 | 1 / 7 | 5 / 7 | **7 / 8** |
| Median frames | 31 | 34 | 43 | 39 |
| Median requests | 104 | 114 | 142 | 128 |

(The first run was stopped after the provider's insect trial 5 to free a session slot, so v2.1 and the probe have 20.)

| Success by specimen | Provider | v2.1 | v2.2 shipped |
|---|---:|---:|---:|
| cpu (trials 0–2) | 1 / 3 | 1 / 3 | **3 / 3** |
| mems | 3 / 6 | 3 / 6 | **4 / 6** |
| pic (coated) | 2 / 6 | 1 / 6 | **6 / 6** |
| insect (coated) | 1 / 6 | 2 / 6 | **6 / 6** |

- **v2.2 as shipped is the clear winner on accuracy.** The two misses are mems trials 1 and 4 (focus +22
  and −20 µm, stigmators 0.175 and 0.091). mems has one dominant edge direction, so one stigmator axis is
  barely constrained.
- **Cost: about 25 % more frames and requests than the provider** (39 against 31 frames). That is about
  10 s of wall time per alignment at 1.3 s per frame.
- **Wall times are not comparable between the runs.** The first run (provider, v2.1, probe) shared the
  server with practice runs, at about 1.2 s per request. The shipped version ran alone, at about 0.4 s per
  request (median 50 s per alignment). Compare frames and requests instead.
- **cpu trials 3–5 are reported apart.** In the first run the uncoated, charging cpu field had degraded by
  then (near-focus scores 2.5 to 3x lower than in trial 1), and every method failed. The shipped version
  ran in a fresh session and solved 2 of 3. That is not a like-for-like comparison.
- On the cpu start with a stigmator error of 0.29 the provider ended at +40 µm and v2.1 at −43 µm (one line
  focus each). Both v2.2 versions ended within 2 µm with a stigmator error below 0.012.

![Sandbox trial 0, final frames](figures/fig_h1_sandbox_trial0.png)

*Final frame of each method on trial 0 of each specimen (sandbox, 10,000x). On insect (start stigmator
error 0.28) the provider and v2.1 stop at a line focus: the hexagon edges are smeared along one
direction. v2.2 walks out of it and the facets are sharp.*

Charging guard check ([sandbox_v22_guard.py](../../scripts/sandbox_v22_guard.py), very far starts of 1.0
to 1.9 mm, uncoated, 2 trials each):

| Specimen | v2.1 | v2.2 | Note |
|---|---|---|---|
| pic | hold, 603 and 912 µm off | **ready, +0.9 and −2.5 µm, stig 0.023 and 0.011** | v2.2 coated, then the walk fixed the stigmators |
| metalens | ready, −8 and −38 µm, stig 0.068 and 0.285 | ready, −12 and −2 µm, stig 0.093 and 0.077 | v2.2 coated. Stigmators above the 0.05 tolerance |
| insect | ready at 1190 µm off (false), hold | ready at 338 µm off (false), hold | **Both fail.** The instrument reported charging, but the frame was under both guard thresholds (clipped 15 % and 2 %, changing rows 3 % and 2 %), so v2.2 did not coat (section 4.10) |

### 3.3 Practice runs

Three of the nine practice problems could be started and were tested. The other six were already
finished. Summary below; full report with screenshots: [practice report](../practice/README.md).

| Run | Result | Valid? |
|---|---|---|
| track-short (asic), 2 runs | hold. The gun was rewritten mid-run and frames were noise | No |
| gap-particle (soimems), column run | hold, focus WD +3.6 mm (survey rotation bug) | No (bug fixed since) |
| **gap-particle, after the fixes** | **ready at 10,000x, stigmators corrected, 52 frames, 46 s, 60 actions** | **Yes** |
| cone-angle (metalens), first run | hold at WD −7.7 mm (the lens limit) | Yes: real failure |
| cone-angle, with streak test and focus window | low vacuum on; hold at WD −1.0 mm (window edge) | Yes: real failure |
| cone-angle re-test after a restart | "ready" at 2000x on streak frames (false); hold at 10,000x on the test structure; 129 s, 135 actions | Yes: real failure |

![gap-particle trace](../practice/figures/fig4_survey_rotation.png)

*gap-particle: the start field has nothing to focus on, so v2.2 surveyed at 200x and moved to a textured
patch. Before the fix the move ignored the stage rotation (306°) and missed by about 250 µm.*

---

## 4. Problems, failures and what we tried

Status key: **Fixed** (verified live), **Mitigated** (worked around), **Failed** (the idea did not work),
**Open** (not solved).

| # | Problem | Where | What we tried | Status |
|---|---|---|---|---|
| 4.1 | Gun misaligned at the start | Every practice run | `align_gun` on the transmission read-out | **Fixed** |
| 4.2 | Gun controls rewritten mid-run | track-short (2x), gap-particle (1x) | Hunted the trigger (13 candidate actions, none); watchdog | **Mitigated**, cause unknown |
| 4.3 | Offline winners fail live (v1, v2) | Sandbox | Rebuilt as v2.1 on live data | **Fixed** by v2.1 |
| 4.4 | Astigmatic line-focus trap | Sandbox cpu | Direction-balanced metric (**failed**), line-focus probe (worked, costly), line-focus walk | **Fixed** |
| 4.5 | Survey ignored stage rotation; torn frame after stage moves | Practice gap-particle | Rotation-aware move; settle frame | **Fixed** |
| 4.6 | Focus does not carry back on a tilted stage | Practice gap-particle | Nothing yet | **Open** |
| 4.7 | Charging and dark specimens | Sandbox, practice | Coating (works), `clearHistory` / `home` (**failed**), streak detection (works), low vacuum against streaks (**failed** on cone-angle); signal probe for dark specimens | Coating **fixed**; coat-locked and dark specimens **open** (cause found) |
| 4.8 | cone-angle focus fails | Practice cone-angle (3 runs) | Streak test, low vacuum, focus window, `edge` score, focus probe, aperture step; sandbox reproduction (did not reproduce) | **Open** |
| 4.9 | Aperture misalignment (image moves with focus) | Practice cone-angle, sandbox pic | Final-lens alignment (**not worth it** in the sandbox); `align_aperture` (sandbox inconclusive; practice ran on streaks) | **Open**, unvalidated |
| 4.10 | Uncoated insect from very far starts | Sandbox guard run | Nothing specific | **Open** |
| 4.11 | Server, network and budget | Everywhere | Retries; wall-time rules | **Fixed** / process rules |
| 4.12 | Smaller things that did not help | Sandbox | 3 x 3 spike filter, fresh stigmator reference, single-frame drift test | **Failed**, dropped |
| 4.13 | False "ready" on streak frames | Practice cone-angle re-test | Nothing yet | **Open** (new) |

### 4.1 The gun starts misaligned (fixed)

![Gun at start](../practice/figures/fig1_gun_at_start.png)

Every practice run starts with gtX, gtY, gsX and gsY at 0, transmission 0.036 to 0.057 and 1.2 to 1.7 pA.
Every frame is noise, so no focus method can work, and the provider's calibrator would sweep noise.
`autoSource` is locked. The read-out is an exact separable Gaussian (all 56 read-outs within 1.3 %):

![Gun model](../practice/figures/fig2_gun_model.png)

So one log-parabola per axis finds the optimum: T 0.044 → 1.000 and 1.5 → 34 pA in 12 writes and about
10 s, with no frames. **Any hunt script should check `gunTransmission` before trusting a frame.**

### 4.2 The gun controls get rewritten (mitigated, cause unknown)

![Gun rewrite](../practice/figures/fig3_gun_rewrite.png)

After a good gun alignment, the controls were later found at other values without any write of ours.
On track-short this happened twice, to the same values (T 0.059). On gap-particle it happened once
(T 0.0036), during our verification frames. Frames turn to noise, and every alignment after that is
invalid.

**What we tried.** We tested each candidate action on its own and watched T: resolution, dwell,
magnification, one and three frames, 5 s idle, spot, `beamShiftReset`, hv, focus, brightness, contrast,
stigX and stigY. T stayed 1.000 after each. "misalign" appears in the challenge's locked actions, so the
twin has such a procedure. It may fire on time or on action count. On cone-angle no rewrite happened.

**Mitigation.** The watchdog in v2.2 (section 2.2, step 0b). Scripts outside v2.2 must check T as well.

### 4.3 Offline winners failed live (fixed by v2.1)

v1 and v2 beat the provider offline on every metric. Live, at 10,000x from far starts, all 24 v1 and v2 runs
stopped at once with `hold_low_texture`: the defocused first frame looked featureless. Live problems the
mock did not have: stale frames after a change, clipped exposure, charging drift, fields with one edge
direction, final-lens misalignment and detector noise spikes ([sandbox report, section
4](../alignment/sandbox/README.md#4-problems-met-in-the-sandbox-and-what-we-did-about-them)). v2.1 was
rebuilt on live measurements and was the first version to align from far starts.

**Lesson:** the live sandbox is the only accepted benchmark. Offline tests only check the logic.

### 4.4 The astigmatic line-focus trap (fixed)

With a stigmator error of 0.24 or more, every sharpness score peaks at one of the two line foci, not at the
true focus between them. The provider and v2.1 then see no gain from the stigmators and stop there.

- **Failed:** a direction-balanced score (geometric mean over four directions). It also peaks at a line
  focus (cpu +40 / −38 µm).
- **Worked, but costly:** the line-focus probe. It finds the perpendicular line focus and jumps to the
  midpoint. It spent 6 to 7 frames when there was no second line focus.
- **Shipped:** the line-focus walk (section 2.2, step 4). Offline it solved 14 of 14 line-focus starts.
  Live sandbox: 7 of 8 line-focus starts, against 1 of 8 for the provider (section 3.2).

### 4.5 Survey rotation and torn frames (fixed)

The practice stage starts rotated (scan rotation plus stage rotation, 306° on gap-particle). The survey
move used unrotated kinematics and missed the patch by about 250 µm. It now uses
`kinematics.pixel_to_stage_delta` with srot + rot. The first frame after a 280 µm stage move mixed two
fields, so stage moves now get one extra settle frame.

### 4.6 Focus does not carry back on a tilted stage (open)

![Stage move and tilt](../practice/figures/fig5_stage_move_and_tilt.png)

v2.2 aligns on a patch and carries focus and stigmators back. That relied on a flat sandbox stage. The
practice stage is tilted 0.39 to 0.58 rad. On gap-particle (28°) a 277 µm move changed the height by up
to about 130 µm, five depths of field at 10,000x, so the start field came back blurred (right panel). The
stigmators still carry back.

**Recommendation:** predict the focus change from the geometry (travel along the tilt axis x sin(tilt),
calibrated once in the sandbox), then run a short focus search on the target field.

### 4.7 Charging, and specimens with too little signal

![Charging streaks](../practice/figures/fig6_charging_streaks.png)

- **Coating works.** In the sandbox an Au coat removed the charging on all 11 charging specimens and moved
  the best focus by at most 1 µm.
- **Failed:** `clearHistory` and `home` do not stop the charging drift (cpu 96 to 137 nm/s afterwards).
- **The 20 % clipping trigger missed streaks.** Charging streaks clipped only 0 to 17 % of a frame and
  added false sharpness. **Fixed:** a two-frame streak test (rows that change between two frames).
- **Failed: low vacuum against streaks (cone-angle).** I first reported that low vacuum removed them. That
  was wrong: the clean frames came after a survey move to a fresh area. At the start position the streaks
  stayed at 17–29 % of the rows after the switch to 60 Pa, in both runs. On any area they build up from 0
  to about 15 % within about 10 frames:

  ![Streak timeline](../practice/figures/fig9_streak_timeline.png)
- **Dark specimens: the cause is found, the fix is not in the code yet.** On tpp, asic, photonic and resist
  the coated field is 40 to 70 % black with autoCB at its ceiling. They are dark even uncoated at 100x.
  Coating removes the charging glare, which was their only bright signal. A probe of detector, kV and
  spot on the coated specimens (10,000x, autoCB each time; data:
  [signal_probe.csv](data/signal_probe.csv)) shows:

  ![Signal probe](figures/fig_h2_signal_probe.png)

  - **With the ETD detector, raising kV makes it worse:** 26–28 % black at 10 kV, 48–72 % at 15 kV, 75–86 %
    at 30 kV.
  - **With the BSE detector, raising kV fixes it:** 45–75 % black at 10 kV, 0–3 % at 20 kV, 0 % at 30 kV.
  - **A larger spot (more current) fixes both:** at 15 kV, ETD goes from 48–72 % black at spot 3 to 1–21 %
    at spot 6 and 0 % at spot 9. BSE is at 0 % from spot 6.
  - **The in-lens detector is black (99 %) on all of them.** A Pt coat is mixed against Au (better on tpp
    with ETD, worse with BSE); a C coat is worse (72–95 % black at 15 kV). Uncoated, they saturate white
    (charging).

  So the team rule "if the coat weakens the signal, raise kV" holds **only with the BSE detector**. With ETD,
  raise the spot instead. Not measured: what a larger spot or a higher kV costs in resolution (a larger
  probe, deeper interaction volume). Neither rule is in v2.2 yet: the charging guard never changes kV,
  spot or detector.
- **BSE may stop charging without a coat (one measurement).** Uncoated insect at 2000x in high vacuum: ETD
  frames were 68 % white with a drift of 294 nm/s and `charging: True`; BSE frames were 7 % white, drift
  32 nm/s, `charging: False`. The probe then crashed on a script bug (it asked for ETD in low vacuum, which
  the instrument refuses), so the low-vacuum comparison is missing. If it holds, BSE is a candidate remedy
  where coating is locked (cone-angle).
- **Failed in the guard run:** on uncoated insect from 1.4 to 1.9 mm out of focus, v2.2 did not coat and
  failed (section 4.10).

![Drift at fixed settings](../alignment/sandbox/figures/fig_drift.png)

### 4.8 cone-angle: the focus search fails (open)

![cone-angle](../practice/figures/fig7_cone_angle.png)

cone-angle (metalens): coating is locked, the specimen charges, the stage is tilted and the aperture
appears misaligned.

| Attempt | Result |
|---|---|
| First run (v2.2 as it was) | Line streaks in every frame at 2000x (0 % clipped). The guard did nothing. The 400x coarse search took noise for sharpness and ran to WD −7.7 mm, the lens limit |
| + streak test, low vacuum, pressure wait, focus window WD ± 1 mm | Streaks gone. The search stayed in the window but ended at its edge (WD −1.0 mm) at 2000x and 10,000x, although the test structure was sharp at WD −90 to −290 µm in the frames |
| Sandbox reproduction: metalens, uncoated, low vacuum, LVD | **Could not reproduce.** Both the provider score and v2.1's noise-aware `edge` score peak at autoFocus's focus (2000x and 10,000x) |
| Re-test after a restart (focus series, aperture wobble, v2.2 with `aperture=True`, `edge` score pass; one script, 129 s, 135 actions) | Streaks at the start position from the first good frame, through the focus probe and after the switch to low vacuum. v2.2 reported **"ready" at 2000x on pure streak frames** (exactly at the WD − 90 µm prior; section 4.13). The 500x survey found the test structure 92 µm away; there both scores peak at WD − 90 µm at 2000x, but at 10,000x the low-vacuum frames are noise with few edges: hold |

![cone-angle re-test](../practice/figures/fig8_cone_angle_retest.png)

**What we now know about cone-angle:**

1. **The main cause is dose-driven charging streaks,** not the focus score as such. They follow each area,
   and low vacuum at 60 Pa does not stop them.
2. **Streaks also explain the window-edge result of the second run.** At the test structure the streaks grew
   from 6 % to 15 % as the search went out, and the +1000 µm frame scored nearly as high as the true peak
   (provider score 3.8 against 4.1 at WD − 90 µm).
3. **The best focus on the clean test structure agrees with the WD − 90 µm prior** at 2000x.
4. **At 10,000x in low vacuum, 3 µs frames at 256 x 192 are too noisy,** and the 500x survey picked a spot
   with few edges at 10,000x.

**What would be needed:** a remedy that really stops the streaks (BSE detector or higher pressure, to be
tested), alignment on the test structure with low dose per area, and a longer dwell or frame averaging at
10,000x in low vacuum. None of this is implemented.

### 4.9 Aperture misalignment (open)

- **Sandbox (pic, cpu):** the image moved 7 px per 50 µm of focus. Our one-step aperture solution left
  1.7 px (autoLens 1.9 px), but best-focus sharpness rose only 0.8 %. **Not worth the frames.** Dropped from
  the default.
- **`align_aperture` (focus wobble, 2 x 2 Jacobian, Newton steps)** passes its offline test. In the
  sandbox under low-vacuum noise, the wobble shift was too noisy to validate it, and v2.2 ended ready
  within 12 µm with or without a deliberate aperture offset.
- **Practice re-test (cone-angle):** the aperture step ran at 2000x on streak frames. The measured wobble
  shift (13.6 px) was dominated by the streaks. Both Newton steps made it worse (16 to 18 px), so it kept
  the start aperture. The offline analysis of the focus probe shows random shifts between focus frames.
  **Not validated, and no evidence yet that the aperture is misaligned at all.** Keep `aperture=False`.

### 4.10 Uncoated insect from very far starts (open)

No method aligns uncoated insect from 1.4 to 1.9 mm out of focus. Both v2.1 and v2.2 reported "ready" once
at a wrong focus (1190 and 338 µm off) and held once.

**Why v2.2 did not coat.** The guard coats only when the first frame is spoiled, not on the `charging`
read-out alone:

| Trial | `charging` read-out | Clipped (limit 20 %) | Bright-line rows (screen 10 %) | Rows changing between 2 frames (limit 6 %) | Coated? |
|---|---|---:|---:|---:|---|
| insect t0 | True | 14.7 % | 22.4 % | 2.9 % | No |
| insect t1 | True | 1.9 % | 20.8 % | 2.1 % | No |
| pic t0 (for comparison) | True | 3.3 % | 22.4 % | 8.6 % | Yes |
| metalens t0 (for comparison) | True | 0 % | 24.0 % | 7.3 % | Yes |

Insect charges in a different way: it glares and drifts (282 nm/s, the fastest of all specimens) rather
than streaking. At 1.4 to 1.9 mm out of focus the blur spreads the glare, so the 10,000x frame stays under
the clipping limit. At 2000x in focus the same specimen is 68 % white (low-vacuum probe of this run). The
drift test that would catch it is off by default, because it decided nothing on cpu.

The rule "coat only when the frame is spoiled" was a deliberate cost decision: a coat costs about
8 requests (about 3.5 s of wall time; the 10.5 s of engine time is not charged), and coating also removes
the glare that is the only bright signal of the dark specimens (section 4.7). On insect that decision was
wrong.

**Caveat on the numbers.** The insect reference (autoFocus) was taken uncoated in this run. Earlier we
found uncoated insect references unreliable (sandbox report, problem 12), so the size of the error is
uncertain. The hold in trial 1 is a failure either way.

**Fix options** (not implemented; for decision):

1. coat whenever the read-out says `charging` and the first pass holds, then align again (costs a coat
   only when needed);
2. coat on the `charging` read-out at once for specimens known to glare (insect), using the challenge's
   `specimen` field;
3. lower the clipping limit, or turn on the drift test at a lower magnification.

I recommend option 1: it costs nothing on specimens that align uncoated, and one coat plus one more pass
where they do not. Coated, insect aligns well in the sandbox atlas (focus peak / floor 26).

### 4.11 Server, network and budget

| Problem | What happened | Fix |
|---|---|---|
| Read timeout | One `wait` got no reply within 120 s; a 2000x stage was lost | `LiveAlignmentSession` retries transport errors (2 / 4 / 6 s apart) and HTTP 429 / 503. All its requests are idempotent |
| Idle time counts | track-short used 1083 s for 310 actions while we worked; it read 4838 s an hour later | Process rule: no pauses |
| Run ends at the budget | cone-angle: `409: time budget spent` on the first write after 1200 s | Process rule |
| Two session slots | With two practice runs open, neither a third nor the sandbox could start | Give up practice runs that are no longer needed (with approval) |
| Busy server | 1.7 s per request with sandbox jobs in parallel, 0.5 s without | Do not run the sandbox during a challenge |
| Misleading coat refusal | "Vent the chamber and take the sample out to coat it" | Coating works vented with the sample loaded: vent, coat, pump, beam on |

### 4.12 Small ideas that did not help

| Idea | Result |
|---|---|
| 3 x 3 spike filter before scoring | No gain on the provider score |
| A fresh reference frame per stigmator axis (`stig_fresh`) | 2 more frames, no gain |
| Drift test between two frames | 0.4 px even on charging cpu: decides nothing |
| Survey at 500x in practice | Did not reach the textured area; 200x did (8.8x the centre's texture) |

### 4.13 False "ready" on streak frames (open, new)

In the cone-angle re-test v2.2 reported **"ready" at 2000x** on frames that were pure streaks (panel 5 of
the figure in section 4.8). It ended exactly on the WD − 90 µm prior. The pass with the `edge` score did the
same. Two gaps let this through:

- the charging guard does not check that its remedy worked (after the switch to low vacuum, nothing looked
  at the streaks again);
- the verification ("the peak clearly beats another frame") can pass by chance when the score jumps
  randomly with the streaks.

This matters more than a hold: **a hunt script would trust a "ready" image.** Proposed fix (not
implemented): measure the streaks again after any remedy; if they persist, escalate (BSE, higher pressure,
fresh area); never return "ready" while the streak fraction is above the limit.

---

## 5. Recommendations

### 5.1 Use now

1. **v2.2 with its defaults** for every alignment, wrapped in `LiveAlignmentSession` (section 2.5). Pass
   `remedy="lowvac"` where coating is locked and `survey_mag=200` where the start field is featureless.
2. **Check `gunTransmission` before trusting any frame**, also outside v2.2 (verification frames, hunt
   frames). Below 0.9, call `specimen_prep.align_gun(live)`.
3. **Until problem 4.13 is fixed, do not trust a "ready" blindly.** Compute
   `specimen_prep.streak_fraction` on two consecutive final frames. Above 0.06, treat the result as a hold.
4. **One script per run, no pauses, no sandbox jobs in parallel.** Check `session.state()["run"]` before
   long steps. Keep one of the two session slots free.

### 5.2 Next development steps, in order of value for effort

| # | Step | Why | Effort |
|---|---|---|---|
| 1 | Re-check streaks after the charging remedy; no "ready" on streak frames (4.13) | A false "ready" is worse than a hold: the hunt trusts it | Small |
| 2 | Coat and align again when the first pass holds and the instrument reports `charging` (4.10) | Fixes uncoated insect; costs nothing where the first pass works | Small |
| 3 | Sandbox test of BSE and higher pressure against streaks on uncoated metalens; then a cone-angle re-test (restart) | The coat-locked remedy is the open blocker for cone-angle (4.7, 4.8) | Medium |
| 4 | Low vacuum at 10,000x: longer dwell or frame averaging; aim the survey at an edge of the structure | 3 µs frames at 256 x 192 are noise in low vacuum (4.8) | Medium |
| 5 | Dark coated specimens: raise the spot, or BSE at ≥ 20 kV, when the frame is mostly black (4.7) | tpp, asic, photonic and resist are 48–72 % black at 15 kV with ETD. Measure the resolution cost first | Small to medium |
| 6 | Focus prediction after stage moves on a tilted stage (4.6) | The start field comes back blurred after a survey | Medium |
| 7 | Restart the six untested practice problems and run them end to end with the hunt flow | Nothing is known about them | Budget only |
| 8 | mems stigmators (one edge direction) | The 2 misses of the 21 sandbox trials | Medium |
| 9 | Gun-rewrite trigger | The watchdog already covers it | Low priority |

### 5.3 Not worth more time

- **Aperture or final-lens alignment:** +0.8 % sharpness in the sandbox, and not measurable in practice.
- **More focus metrics:** on clean frames the provider and `edge` scores agree (sandbox metalens, practice
  test structure). The failures came from streaks and noise, not from the metric.
- **Offline tuning:** offline wins did not transfer (section 4.3). Validate in the live sandbox.

### 5.4 Risks to keep in mind

- Scored runs charge wall time including idle time, and the next write after the budget ends the run.
  A wrong answer costs an attempt. The scored formula is not visible to us.
- The sandbox success criterion uses autoFocus / autoStig as the reference. On uncoated, charging
  specimens that reference can itself be wrong (insect).
- The practice re-test run of cone-angle was left open. It holds one of the two session slots until it
  is given up or a write ends it after the budget.

---

## 6. How to run

**Credentials.** The clients read `SEMTWIN_URL` and `SEMTWIN_KEY` from the environment or from a local
`.env` file, which is git-ignored. Never put the key in a URL, a script, a commit or a log.

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q tests                      # offline tests (80), no network
python scripts/sandbox_validate_alignment.py --help    # live sandbox validation (SandboxClient)
python scripts/practice_column_probe.py try-hunt-cone-angle --skip-spot --quick-look --record   # resumes an open practice run
```

`--restart` starts a practice challenge again from its initial state. Use it only with the team's
approval: it deletes the run's action log. The guarded client allows it for practice ids only.

| Script | What it does |
|---|---|
| [sandbox_validate_alignment.py](../../scripts/sandbox_validate_alignment.py) | Provider / v2.1 / v2.2 on seeded sandbox starts against autoFocus / autoStig |
| [sandbox_v22_guard.py](../../scripts/sandbox_v22_guard.py) | v2.1 vs v2.2 on charging specimens from far starts |
| [sandbox_concerns_probe.py](../../scripts/sandbox_concerns_probe.py) | One experiment per open concern (freshness, drift, calibration, signal, low vacuum) |
| [practice_column_probe.py](../../scripts/practice_column_probe.py) | Practice run: gun, look, focus probe, v2.2 at 2000x and 10,000x, verification. Never submits |
| [practice_gun_probe.py](../../scripts/practice_gun_probe.py) | Hunts the gun-rewrite trigger |
| [practice_focus_probe.py](../../scripts/practice_focus_probe.py) | Focus series and aperture wobble in an open practice run |
| [practice_figures.py](../practice/practice_figures.py), [handover_figures.py](handover_figures.py) | Report figures (from `outputs/`, which is git-ignored) |
| [v22_validation.py](../alignment/sandbox/v22_validation.py) | v2.2 sandbox validation tables |

---

## 7. File map

| File | Role |
|---|---|
| [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py) | v2.2 `PreparedCalibrator` |
| [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) | Gun, charging guard, coat, low vacuum, aperture, structure survey |
| [coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py) | v2.1 focus and stigmator search (used inside v2.2) |
| [live_adapter.py](../../src/sem_defect_hunt/live_adapter.py) | `LiveAlignmentSession`: fresh frames, retries, cost counter |
| [kinematics.py](../../src/sem_defect_hunt/kinematics.py) | Pixel-to-stage moves with rotation |
| [sandbox.py](../../src/sem_defect_hunt/sandbox.py), [practice.py](../../src/sem_defect_hunt/practice.py) | Guarded clients |
| [tests/](../../tests/) | Offline tests (80) |
| [report/practice/](../practice/README.md) | Practice report with screenshots |
| [report/alignment/sandbox/](../alignment/sandbox/README.md) | Sandbox report, specimen atlas, validation tables |
| `outputs/` (git-ignored, local only) | Raw frames, logs and JSON of every run. Not on GitHub; the figures in `report/` are made from it |

---

## References

- Ong, K. H., Phang, J. C. H., & Thong, J. T. L. (1997). A robust focusing and astigmatism correction
  method for the scanning electron microscope. *Scanning*, 19(8), 553–563.
  https://doi.org/10.1002/sca.4950190805
- Brent, R. P. (1973). *Algorithms for Minimization without Derivatives*. Prentice-Hall.
- Line-focus midpoint rule and 150 µm per unit: a colleague's cone-angle procedure (branch
  nj/integration-v1, `lab/policies/nj_cone.py`), confirmed live on cpu.
