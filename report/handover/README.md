# SEM image alignment: handover report

**From:** Mengkun Tian (owner of SEM image optimization: column alignment).
**For:** Yilong, who takes over the API access and makes the overall decisions.
**Date:** 16 Dec 2026. **Branch:** `mengkun/v2.2-sandbox-validation`.

This report says what the alignment does, what policy it follows, how well it works, what went wrong on
the way, what we tried that did not work, and what I recommend. Where a problem is not solved, it says so,
with screenshots. Details are in the linked reports:

- [Practice report](../practice/README.md): the v2.2 and v2.2.1 runs on practice problems 1–9, with screenshots.
- [Sandbox report](../alignment/sandbox/README.md): live sandbox validation and the specimen atlas.
- Version reports: [v2](../../docs/alignment/v2_improvement_report.md),
  [v2.1](../../docs/alignment/v2_1_improvement_report.md),
  [v2.2](../../docs/alignment/v2_2_improvement_report.md),
  [v2.2.1](../../docs/alignment/v2_2_1_improvement_report.md).

No scored challenge (`hunt-*`) was ever started, read or submitted. No practice answer was submitted.

---

## 0. One-page summary

**What I owned.** Getting a usable, sharp image: gun, charging, exposure, focus and stigmators. I did not
own the hunt itself (finding the defect, measuring, answering).

**Where it stands.** v2.2.1 (`PreparedCalibrator` with its defaults) is the current version.

| | Evidence | Verdict |
|---|---|---|
| Works | Sandbox, 10,000x, far starts, 4 specimens: success (focus within 20 µm and stigmators within 0.05) in **19 of 21** trials, against 7 of 21 for the provider and 7 of 20 for v2.1. It escapes the astigmatic line-focus trap (7 of 8). v2.2.1 gives identical results on clean specimens. Cost: about 25 % more frames than the provider | **Use it** |
| Works | Practice gun: misaligned at every start (T 0.036 to 0.058, frames of pure noise); `align_gun` fixes it in 12 writes and about 10 s. A rewrite mid-run was caught by the watchdog and the alignment still ended ready (pad-crack) | **Use it** |
| Works | **Practice batch, all 8 problems other than cone-angle (v2.2.1, restart each, nothing submitted): ready at 2000x on 7 of 8, at 10,000x on 3 of 8** (track-short, patch-unetched, gap-particle; the verification found no better focus). About 60 to 78 s of wall time per alignment pass | **Use it** at 2000x. 10,000x needs enough signal and a field with edges |
| Works (new) | Charging, v2.2.1: when the first pass fails on a charging specimen it coats and aligns again (6 practice problems; uncoated insect in the sandbox, which v2.2 failed); it no longer reports "ready" on streak frames (verified on particle-size) | **Use it** |
| Does not work | The three BSE starts (3.5 to 6 kV, 10 to 17 pA) all failed at 10,000x, one at 2000x too. The sandbox did not reproduce this at 4 kV with BSE or the ETD (both ready 9 of 9 on a structured field), so the cause is not confirmed | **Open** (section 4.14) |
| Does not work | Exposure during a search after a coat: 6 to 7 saturated frames in a row, then a hold (2 practice problems) | **Open**, small fix, my part (section 4.16) |
| Does not work | cone-angle (coating locked): streaks survive low vacuum; at the test structure the 10,000x low-vacuum frames are too noisy | **Open** (sections 4.7, 4.8) |

**Scope: what was mine, and why the practice failures are not all alignment failures.** My
assignment was automatic brightness / contrast, image quality assessment (Tenengrad, FFT and other
sharpness metrics), autofocus and automatic astigmatism correction. The team split gives the search to
Adam, the decisions (when to move, zoom, refocus, verify, switch region) to Jie and Yilong, detection to
Yichen and measurement to Olivia.

- **The clean test of my four parts is the sandbox:** a fixed field with structure, a known reference, no
  navigation needed. There v2.2 succeeded in 19 of 21 trials (section 3.2).
- **In the practice runs the alignment ran alone,** at the challenge's start position ("off centre, tilted
  and rotated"), without the search that would first bring the target into view. Several failures come
  from that, or from other prerequisites, not from the four parts themselves. None of the failures came
  from someone else's code: no search, detection or measurement code was used.
- **To get any image at all I added steps outside my four parts:** gun alignment, the charging guard (coat
  or low vacuum), a structure survey that moves the stage, and an optional aperture step. The survey
  overlaps with the search (Adam) and with the decisions (Jie, Yilong). Treat it as a stopgap: in the
  full pipeline, the search should choose the field and the alignment should run there.

| Failure | Cause | Whose part |
|---|---|---|
| track-short, first two runs: frames turned to noise | **Not a missing gun alignment:** the gun was aligned (T → 1.000) and then rewritten mid-run, before the watchdog existed | Column prerequisite. In the batch track-short was **ready at 2000x and 10,000x** |
| gap-particle, first runs | Nothing to focus on at the start position; then our survey ignored the stage rotation | Field choice (search / decisions); the rotation bug was mine and is fixed. Batch: ready at both magnifications |
| cone-angle, start position | The start is on the metalens disc, which streaks under the beam; the brief asks for the test area beside it | Field choice (search) and charging (specimen preparation) |
| cone-angle, at the test structure | 2000x: both focus scores peak at the right focus. 10,000x: low-vacuum noise on a flat area | Half mine (low-vacuum frames need a longer dwell or averaging), half field choice |
| cone-angle: "ready" on streak frames | The quality check did not recognise spoiled frames | **Mine.** Fixed in v2.2.1 (streak gate), verified live |
| Sandbox insect, uncoated: no coat | Guard thresholds | **Mine.** Fixed in v2.2.1 (remedy retry), verified live |
| particle-find, track-crack, pad-crack at 10,000x | Weak, noisy frames on BSE starts; the sandbox says the detector alone is not enough to cause it: fields with little structure and charging are likely part of it | Mixed: my exposure and focus metric, the field choice, and the column setting (detector / kV / spot, which nobody owns yet) (4.14) |
| gap-particle, patch-unetched: saturated frames | Exposure set once per stage; the signal keeps rising after a coat | **Mine** (4.16) |
| particle-find, track-crack: streaks during the search | The guard checks only the first frame | **Mine** (4.15) |
| particle-size, pad-crack, patch-etched: 10,000x unverified | Featureless field (the focus was within 25 µm) | Field choice (search / decisions) (4.18) |
| Tilted stage: focus does not carry back after a move | Height changes with stage travel (seen again in the batch) | Decisions (refocus after a move); the alignment can be re-run there |
| Dark coated specimens | Too little signal; brightness / contrast cannot create signal | Detector / kV / spot choice (section 4.7) |

So the practice results understate the four parts. A fair end-to-end test needs the search to bring the
target into view first, then the alignment on that field. That has not been run.

**Decisions for you** (my recommendation in bold; reasons in section 5):

1. Which alignment the hunt uses: **v2.2.1 with its defaults** (`PreparedCalibrator()`), wrapped in
   `LiveAlignmentSession`. The provider's `ColumnCalibrator` has no gun or charging handling, so on a
   practice start (gun misaligned, frames of noise) it would sweep noise.
2. Aperture alignment (`aperture=True`): **keep it off.** It is unvalidated (section 4.9).
3. Time budget: the score falls with wall time, and idle time counts. **Run each challenge as one script
   with no pauses**, and align once, on the target, at the magnification the answer needs. In the batch,
   gun plus two alignments plus a verification used 91 to 123 s of the 1200 s.
4. Coat-locked challenges (cone-angle): low vacuum at 60 Pa is **not enough**. **Test the BSE detector and a
   higher pressure in the sandbox first**, align on the test structure rather than the start field, and use
   a longer dwell at 10,000x in low vacuum (sections 4.7, 4.8).
5. Weak signal: on dark coated specimens **raise the spot, or BSE at ≥ 20 kV** (section 4.7, sandbox-tested).
   On BSE starts at low kV (4.14) the cause is not confirmed: trying the ETD is cheap, but **fix the field and
   charging problems first**.
6. Two small fixes in my part, not yet made: **re-expose during a search when frames clip, and re-check
   streaks when a pass ends on hold** (sections 4.15, 4.16). I recommend making both before the scored runs.
7. Tilted stage: **re-focus on the target field** after any stage move of more than about 50 µm. The focus
   does not carry over.
8. Practice restarts: **allowed for testing, but they reset the problem** (new sample, new misalignments,
   status flags reset). Every problem except cone-angle has now been restarted, tested and given up once.

---

## 1. Scope and versions

| Version | Module | Idea | Result |
|---|---|---|---|
| Provider baseline | `ColumnCalibrator` in [provider_baseline.py](../../src/sem_defect_hunt/provider_baseline.py), frozen at 9c8d839 | Focus sweep with the Tenengrad + FFT sharpness score, then stigmator sweeps | Reference only. Live: 2 of 6 cpu far starts within 20 µm |
| v1 | `optimize_sem` in [image_control.py](../../src/sem_defect_hunt/image_control.py) | Exposure, 5-point focus, per-axis stigmators | Offline: 3x fewer frames than the provider. **Live: held at once on every far start** |
| v2 | `DirectionalSplitCalibrator` in [directional_alignment.py](../../src/sem_defect_hunt/directional_alignment.py) | Stigmators from the focus split between two edge directions (no extra frames) | Offline best of all (median focus error 1.3 µm). **Live: held at once on all 24 far starts** |
| v2.1 | `CoarseToFineCalibrator` in [coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py) | Rebuilt on live data: exposure first, coarse search at mag / 5, stage-WD prior, plateau-aware bracket, verification | First version that works live from far starts. cpu: 4 of 6 within 20 µm (provider 2 of 6) |
| **v2.2** | `PreparedCalibrator` in [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py) + [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) | v2.1 plus preparation: gun, charging, optional aperture, line-focus walk, stigmator revisit, structure survey, focus window | Validated. Sections 2 to 4 |
| **v2.2.1** | Same class, new defaults `streak_gate=True`, `retry_remedy=True` ([v2.2.1 report](../../docs/alignment/v2_2_1_improvement_report.md)) | Never report "ready" on a streaky final frame; coat and align again when the first pass holds on a charging, uncoated specimen; check that a streak remedy worked | Current. Same result as v2.2 on clean specimens (section 3.2) |

The main lesson of the first three versions: **offline wins did not carry over to the live
instrument.** The offline mock had no stale frames, no charging, no clipping, no noise spikes and no
misaligned gun. Since v2.1 every decision is based on live sandbox measurements, and the offline mock only
checks the logic.

---

## 2. The alignment policy (v2.2.1, the current defaults)

v2.2.1 is v2.2 plus two checks, marked "v2.2.1" below. `PreparedCalibrator(streak_gate=False,
retry_remedy=False)` is exactly v2.2, the version behind the sandbox validation in section 3.2.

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
    S --> SG{v2.2.1 streak gate: ready, but the final frame<br/>has > 10 % line rows and > 6 % changing rows?}
    SG -- "yes: hold_charging_streaks" --> R
    SG -- no --> H{Status ready and stigmator signal?}
    H -- yes --> E[Back to the start field; return status]
    H -- "hold, or one edge direction only" --> R{v2.2.1 remedy retry: first pass held,<br/>charging reported, uncoated, high vacuum?}
    R -- yes --> R1[Coat, or low vacuum where coating is locked;<br/>the same pass again, streak gate again] --> H
    R -- no --> Q[find_structure: survey at 500x or 200x,<br/>move to the most isotropic textured patch]
    Q --> V2[v2.1 pass again on the patch,<br/>streak gate again] --> E
    W[Watchdog on every frame: transmission < 0.9?<br/>re-align the gun, take the frame again, at most 3x] -.-> V
```

### 2.2 Each step: rule, reason and cost

| Step | Rule | Why (measured) | Cost |
|---|---|---|---|
| 0. Gun | If `gunTransmission` < 0.95: for gtX, gtY, gsX, gsY in turn, read T at x − h, x, x + h and move to the vertex of a parabola in log T | Practice runs start with the gun at 0 and T 0.036 to 0.057: every frame is noise. T = exp(−Σ k (x − x\*)²) exactly (k 16.7 for tilts, 10 for shifts), so one vertex per axis is exact | About 12 writes, 26 requests, 10 s. No frames |
| 0b. Gun watchdog | Every frame's read-outs carry T. If T < 0.9: re-align the gun, take the frame again. At most 3 times per alignment | In practice runs the gun controls were rewritten mid-run without any write of ours (cause unknown, section 4.2) | Free until it fires |
| 1. Charging guard | Skip if coated or in low vacuum. Otherwise one frame: spoiled if more than 20 % is clipped after an exposure correction, or if a second frame shows more than 6 % changing bright-line rows (checked only when more than 10 % of the rows are lines and the instrument does not report `charging: False`) | 11 of 12 sandbox specimens charge at 10,000x. Streaks clip only 0 to 17 % of a frame but add false sharpness | 1 frame, 2 if streaky |
| 1a. Remedy | Coat with Au. If coating is locked or refused: low vacuum (60 Pa, LVD detector), waiting until the pressure is at 90 % of the target. **Never lower kV or spot**. v2.2.1: after a streak remedy, two more frames measure the streaks again (`remedy_check`, logged; it does not change the flow) | Au coating removed charging on all 11 specimens and moved the best focus by at most 1 µm. On cone-angle, low vacuum did not stop the streaks (section 4.8) | Coat about 8 requests, 10.5 s simulated (3.5 s of wall time). Low vacuum a few s. Check: 2 frames |
| 2. Focus window | Every focus search stays within stage WD ± 1 mm | cone-angle: without it the coarse search ran to the lens limit (WD − 7.7 mm) on streaky frames | None |
| 2b. Aperture (off by default) | At ≤ 5000x: focus wobble ± 0.35 x the focus-curve width; image shift by phase correlation; 2 x 2 Jacobian from apX + 0.1 and apY + 0.1; up to 2 Newton steps | cone-angle: the field moved with focus. Not validated (section 4.9) | 8 to 10 frames |
| 3. v2.1 focus pass | Exposure loop (up to 4 steps); probes at ± 0.6 x the expected curve width; a probe at stage WD − 90 µm; coarse search at mag / 5 (at least 400x); fine search at the target magnification; Brent refinement in log(sharpness); "ready" only if the peak clearly beats another target-magnification frame | Sandbox: the best focus is WD − 81 to − 103 µm on cpu, mems and pic (insect − 415 µm, so the prior is only one probe). The capture range at 10,000x is only ± 110 to 170 µm | 20 to 35 frames |
| 4. Line-focus walk | At ≥ 5000x, if the best frame's structure-tensor direction ratio is < 0.65: move the stigmators by −t u and the focus by +150 µm x t together; one frame picks the sign, a ladder (0.1, 0.2, 0.35, 0.55, 0.85) brackets the peak, a parabola refines it | With a stigmator error ≥ 0.24, the sharpness peaks at the two line foci, not at the true focus. Provider and v2.1 end at a line focus (cpu: +40 and −43 µm) | 4 to 6 frames |
| 5. Stigmators | Per-axis search in ± 0.45, accepted only on a real gain; the axis not corrected is searched again after the other one was (`stig_revisit`). Skipped below 5000x | At 2000x the image quality was 1.0 even with a 0.22 stigmator error left. The revisit fixes an early, too-high reference frame (charging specimens wander ± 4 %) | 8 to 12 frames |
| 5b. Streak gate (v2.2.1) | Before any pass returns "ready": if more than 10 % of the final frame's rows are bright lines and the instrument does not report `charging: False`, take one more frame; if more than 6 % of the rows change between the two, the status becomes `hold_charging_streaks` | cone-angle re-test: v2.2 reported "ready" at 2000x on frames of pure streaks (section 4.13) | Free on clean frames; 1 frame otherwise |
| 5c. Remedy retry (v2.2.1) | If the first pass holds (including a streak-gate hold), the instrument reports charging, and the specimen is uncoated and in high vacuum: apply the remedy (step 1a), then run the same pass again | Sandbox insect: the instrument reported charging, but the guard's frame was under both thresholds, so v2.2 never coated and failed (section 4.10) | A coat and a second pass, only after a failed first pass |
| 6. Structure survey | Only on a hold, or a line focus without a perpendicular one: a survey frame at 500x (200x in practice), 32 x 32 blocks scored by texture in all directions; move the stage (rotation-aware) to the best block if it beats the centre 3x; run the v2.1 pass again there | The stage centre is featureless on optics, resist and soimems. The stigmator optimum and the best focus are column properties (same within ± 0.003 and 11 µm over ± 200 µm on a flat stage), so they carry back | 2 to 6 frames plus a second pass |
| 7. Back | Stage back to the start position, one frame at the final settings | | 1 to 2 frames |

### 2.3 Status codes and what the caller should do

| Status | Meaning | What to do |
|---|---|---|
| `ready` | Focus verified; stigmators `corrected`, `checked` or `line_focus+...` | Use the image. With v2.2 (gate off), check it for streaks first: a "ready" on streak frames happened on cone-angle (section 4.13) |
| `hold_charging_streaks` (v2.2.1) | The pass found a peak, but the final frame is streaky: the sharpness came from charging streaks | Do not trust the focus. The calibrator has already tried the remedy and the survey. Move to a fresh area, or change the detector / pressure (section 4.7) |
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
| `streak_gate`, `retry_remedy` | True, True (v2.2.1) | Both False = v2.2 |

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
| insect | ready at 1190 µm off (false), hold | ready at 338 µm off (false), hold | **Both fail.** The instrument reported charging, but the frame was under both guard thresholds (clipped 15 % and 2 %, changing rows 3 % and 2 %), so v2.2 did not coat (section 4.10; fixed in v2.2.1) |

**v2.2.1 in the sandbox** ([v2.2.1 report](../../docs/alignment/v2_2_1_improvement_report.md), section 3):

| Test | Result |
|---|---|
| Regression: cpu and mems, 10,000x, far starts, 6 trials each, trial by trial against v2.2 | **Identical**: same status, frames and end settings in all 12 trials (9 of 12 successes for both). The new steps cost nothing on clean frames |
| Uncoated insect and pic, fresh specimens, very far starts | Ready within 1.3 µm in 3 of 4. The fourth hit a server 503 during the coat, which the code took as "coating refused" and switched to low vacuum: a bug, fixed (section 4.17) |
| Remedy retry alone (the guard disabled on purpose), uncoated insect and pic | **4 of 4 ready within 3.4 µm** (insect −0.6 and +3.4 µm, where v2.2 failed): the first pass held, the retry coated and aligned again. Cost: 10 to 14 more frames than a coat decided by the guard |
| Weak signal: coated cpu, BSE against the ETD at 4 kV, spot 6, dwell 3, 10 and 30 µs | **Not reproduced:** both ready at 10,000x in 9 of 9 (focus within 2 µm with BSE, 0.6 µm with the ETD); dwell changed almost nothing; the detector does not move the focus (v2.2.1 report, section 3.6) |

### 3.3 Practice runs

First, v2.2 on the three problems that could be started (the other six were finished, and restarts were
not yet authorised). Then v2.2.1 on all eight problems other than cone-angle, in one batch. Full report with
screenshots: [practice report](../practice/README.md).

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

**Batch: all eight problems other than cone-angle, v2.2.1** (each restarted, tested and given up; no search,
detection or measurement code; nothing submitted; [practice report](../practice/README.md), section
"Batch"):

| Problem (specimen) | Start column | Current | 2000x | 10,000x | New events |
|---|---|---|---|---|---|
| particle-find (varies) | BSE, 4 kV | 16.6 pA | `hold_exposure` | `hold_flat_curve` | remedy retry |
| particle-size (varies) | ETD, 2.5 kV | 25.2 pA | **ready** | unverified (verification +25 µm) | **streak gate**, remedy retry |
| pad-crack (soimems) | BSE, 6 kV | 10.7 pA | **ready** | unverified (0 µm) | **gun watchdog** |
| track-crack (asic) | BSE, 3.5 kV | 15.9 pA | **ready** | `hold_flat_curve` | – |
| track-short (asic) | ETD, 6 kV | 32.7 pA | **ready** | **ready** | remedy retry |
| patch-etched (metalens) | ETD, 7.5 kV | 20.0 pA | **ready** | unverified (+12 µm) | remedy retry |
| patch-unetched (metalens) | ETD, 6 kV | 32.7 pA | **ready** | **ready** | remedy retry |
| gap-particle (soimems) | ETD, 7 kV | 34.3 pA | **ready** | **ready** | remedy retry |

![gap-particle in the batch](../practice/figures/batch_gap-particle.png)

*gap-particle in the batch. Row 1: the start (gun misaligned, noise), after `align_gun`, and the looks at
the start position and the stage centre. Row 2: the last alignment frame on the patch (sharp finger edges at
2000x and 10,000x) and the frame back at the start position (blank at 2000x, blurred at 10,000x: the stage
is tilted 28°, section 4.6).*

---

## 4. Problems, failures and what we tried

Status key: **Fixed** (verified live), **Mitigated** (worked around), **Failed** (the idea did not work),
**Open** (not solved).

| # | Problem | Where | What we tried | Status |
|---|---|---|---|---|
| 4.1 | Gun misaligned at the start | Every practice run | `align_gun` on the transmission read-out | **Fixed** |
| 4.2 | Gun controls rewritten mid-run | track-short (2x), gap-particle (1x), pad-crack (1x, batch) | Hunted the trigger (13 candidate actions, none); watchdog | **Mitigated, verified live** (pad-crack); cause unknown |
| 4.3 | Offline winners fail live (v1, v2) | Sandbox | Rebuilt as v2.1 on live data | **Fixed** by v2.1 |
| 4.4 | Astigmatic line-focus trap | Sandbox cpu | Direction-balanced metric (**failed**), line-focus probe (worked, costly), line-focus walk | **Fixed** |
| 4.5 | Survey ignored stage rotation; torn frame after stage moves | Practice gap-particle | Rotation-aware move; settle frame | **Fixed** |
| 4.6 | Focus does not carry back on a tilted stage | Practice gap-particle, track-short (batch) | Nothing yet | **Open** |
| 4.7 | Charging and dark specimens | Sandbox, practice | Coating (works), `clearHistory` / `home` (**failed**), streak detection (works), low vacuum against streaks (**failed** on cone-angle); signal probe for dark specimens | Coating **fixed**; coat-locked and dark specimens **open** (cause found) |
| 4.8 | cone-angle focus fails | Practice cone-angle (3 runs) | Streak test, low vacuum, focus window, `edge` score, focus probe, aperture step; sandbox reproduction (did not reproduce) | **Open** |
| 4.9 | Aperture misalignment (image moves with focus) | Practice cone-angle, sandbox pic | Final-lens alignment (**not worth it** in the sandbox); `align_aperture` (sandbox inconclusive; practice ran on streaks) | **Open**, unvalidated |
| 4.10 | Uncoated insect from very far starts | Sandbox guard run | Remedy retry (v2.2.1) | **Fixed**, verified live |
| 4.11 | Server, network and budget | Everywhere | Retries; wall-time rules | **Fixed** / process rules |
| 4.12 | Smaller things that did not help | Sandbox | 3 x 3 spike filter, fresh stigmator reference, single-frame drift test | **Failed**, dropped |
| 4.13 | False "ready" on streak frames | Practice cone-angle re-test | Streak gate (v2.2.1) | **Fixed**, verified live (particle-size) |
| 4.14 | Too little signal on BSE starts | Practice batch (3 problems) | Nothing yet; sandbox comparison of detector and dwell | **Open** |
| 4.15 | Streaks build up after the guard's one check | Practice batch (particle-find, track-crack) | Nothing yet | **Open** |
| 4.16 | Exposure during a search after a coat | Practice batch (gap-particle, patch-unetched) | Nothing yet | **Open**, small fix |
| 4.17 | Server 503 during the coat taken as "refused" | Sandbox pic | Retries; the read-outs decide | **Fixed** (v2.2.1) |
| 4.18 | 10,000x on a featureless field | Practice batch (3 problems) | – | Field choice |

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

**track-short: was it simply a missing gun alignment? No.** Both track-short runs aligned the gun first
(T 0.036 → 1.000 and 0.059 → 1.000). Both times the four gun controls were later found at
(−0.1975, −0.011, 0.124, −0.0266), T 0.059, 1.9 pA. Both times this happened between the current-vs-spot
read-out and the first frame of the 2000x alignment. The second run resumed the first (we had no restart
then), so its starting T of 0.059 is the rewritten state left over from run 1. At that time the gun was
aligned once by the test script, and the calibrator trusted every frame after that. So the frames turned to
noise after a correct gun alignment, not because the alignment was missing. The watchdog (step 0b) was
added because of this.

**What we tried.** We tested each candidate action on its own and watched T: resolution, dwell,
magnification, one and three frames, 5 s idle, spot, `beamShiftReset`, hv, focus, brightness, contrast,
stigX and stigY. T stayed 1.000 after each. "misalign" appears in the challenge's locked actions, so the
twin has such a procedure. It may fire on time or on action count. On cone-angle no rewrite happened.

**Mitigation.** The watchdog in v2.2 (section 2.2, step 0b). Scripts outside v2.2 must check T as well.

**Verified live in the batch (pad-crack).** At frame 24 of the 2000x pass (the first frame of the 200x
survey) T read 0.135. The watchdog re-aligned the gun in 12 writes (T 1.000), to exactly the same optimum as
the first alignment, so the hidden optimum did not move; the controls were displaced. The pass then ended
ready. That batch run skipped the current-vs-spot read-out, so the read-out is not the trigger. In the
other seven batch runs, track-short included, the gun stayed aligned.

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

### 4.10 Uncoated insect from very far starts (fixed in v2.2.1)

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

**Done in v2.2.1 (option 1, `retry_remedy`).** With the guard disabled on purpose, so that only the retry
could coat, the uncoated insect from the same 1.4 to 1.9 mm starts ended **ready at −0.6 and +3.4 µm**
(stigmators 0.022 and 0.028), and pic at +0.8 and −0.2 µm. The first pass held (`hold_flat_curve`), the retry coated and aligned again
([v2.2.1 report](../../docs/alignment/v2_2_1_improvement_report.md), section 3.5). In normal runs the guard's
decision on insect is borderline (2 to 14 % changing rows on the same start); the retry is the backstop.

### 4.11 Server, network and budget

| Problem | What happened | Fix |
|---|---|---|
| Read timeout | One `wait` got no reply within 120 s; a 2000x stage was lost | `LiveAlignmentSession` retries transport errors (2 / 4 / 6 s apart) and HTTP 429 / 503. All its requests are idempotent |
| Idle time counts | track-short used 1083 s for 310 actions while we worked; it read 4838 s an hour later | Process rule: no pauses |
| Run ends at the budget | cone-angle: `409: time budget spent` on the first write after 1200 s | Process rule |
| Two session slots | With two practice runs open, neither a third nor the sandbox could start | Give up practice runs that are no longer needed (with approval) |
| Busy server | 1.7 s per request with sandbox jobs in parallel, 0.5 s without | Do not run the sandbox during a challenge |
| Misleading coat refusal | "Vent the chamber and take the sample out to coat it" | Coating works vented with the sample loaded: vent, coat, pump, beam on |
| 503 during the coat | Taken as "coating refused": low vacuum on a coated specimen (4.17) | Fixed in v2.2.1 |

### 4.12 Small ideas that did not help

| Idea | Result |
|---|---|
| 3 x 3 spike filter before scoring | No gain on the provider score |
| A fresh reference frame per stigmator axis (`stig_fresh`) | 2 more frames, no gain |
| Drift test between two frames | 0.4 px even on charging cpu: decides nothing |
| Survey at 500x in practice | Did not reach the textured area; 200x did (8.8x the centre's texture) |

### 4.13 False "ready" on streak frames (fixed in v2.2.1)

In the cone-angle re-test v2.2 reported **"ready" at 2000x** on frames that were pure streaks (panel 5 of
the figure in section 4.8). It ended exactly on the WD − 90 µm prior. The pass with the `edge` score did the
same. Two gaps let this through:

- the charging guard does not check that its remedy worked (after the switch to low vacuum, nothing looked
  at the streaks again);
- the verification ("the peak clearly beats another frame") can pass by chance when the score jumps
  randomly with the streaks.

This matters more than a hold: **a hunt script would trust a "ready" image.**

**Done in v2.2.1:** the streak gate (no "ready" when the final frame is streaky: `hold_charging_streaks`)
and a remedy check after streak remedies. **Verified live** on practice particle-size: the first 2000x pass
ended "ready" on a frame with 24 % bright-line rows (9.9 % changing); the gate turned it into a hold, the
retry coated, and the pass on a patch ended ready. Still not implemented: escalation when the remedy does
not work (BSE, higher pressure, fresh area), which cone-angle needs.

### 4.14 Weak signal on BSE starts (open; cause not confirmed)

Three practice problems start with the BSE detector at low kV: particle-find (4 kV), track-crack (3.5 kV)
and pad-crack (6 kV), with 10.7 to 16.6 pA after the gun alignment. The other five start with the ETD at
2.5 to 7.5 kV (20 to 34 pA). **All three BSE starts failed at 10,000x; all three runs with ≥ 32 pA (ETD,
spot 7) were ready there.** On particle-find even 2000x failed: the brightness reached its limit (+50) and
the frame was still too dark (`hold_exposure`); at 10,000x the noise flattened the focus curve although
the target's edge was visible.

![particle-find](../practice/figures/batch_particle-find.png)

Our policy never changes the detector, kV or spot. The sandbox signal probe (section 4.7) points the same
way: BSE at 10 kV left 74 to 75 % of a frame black, the ETD 28 %; BSE needed ≥ 20 kV or a larger spot. The
in-lens detector was black in every sandbox test (default WD only; a short WD was never tried).

**Sandbox check: not reproduced.** On coated cpu with BSE at 4 kV, spot 6 (about 14 to 20 pA in the
sandbox, close to practice), v2.2.1 was ready at 10,000x in 9 of 9, focus within 2 µm; a 10 or 30 µs dwell
changed almost nothing; autoFocus moved only 6 µm between the two columns. The same test with the ETD at
4 kV was also ready in 9 of 9 (focus within 0.6 µm), and autoFocus was identical for the two detectors
([v2.2.1 report](../../docs/alignment/v2_2_1_improvement_report.md), section 3.6). So the detector and kV
alone do not explain the practice failures; the fields (little structure at 10,000x), uncoated charging
(4.15) and the specimen's yield are likely part of it.

**Whose part:** the exposure and focus metric are mine; the field is the search's; the detector / kV /
spot is a column setting nobody owns yet. **Proposal:** fix 4.15, 4.16 and 4.18 first. Trying the ETD on a
weak BSE start is cheap and may help, but it is not proven.

### 4.15 Streaks that build up after the guard's check (open, new)

The guard checks the first frame only. On particle-find and track-crack that frame was clean (9.4 % and
0 % bright-line rows) and the read-out said `charging: False`; the streaks then built up with dose during
the search (figure in the practice report, problem 12). The streak gate checks only a pass that ends
"ready", so a pass that ends on hold because of streaks is not caught. **Proposal:** check the streaks
again when a pass ends on a flat or unverified curve, and apply the remedy then. Small.

### 4.16 Exposure during a search after a coat (open, new, my part)

![Exposure after a coat](../practice/figures/fig10_exposure_after_coat.png)

Per-frame records of the last four batch problems: after a coat the first frame is dark, the exposure
loop oscillates, and the signal keeps rising for seconds. The exposure is set once per stage, so on
gap-particle and patch-unetched the 2000x search ran 6 and 7 frames in a row on 36 to 60 % saturated
frames and held; only the pass on the survey patch, after a new exposure correction, converged.
**Proposal:** re-expose whenever a search frame is more than about 20 % clipped, carry the brightness from
the coarse to the fine stage, and wait a few frames after a coat until the median settles. Small, and it is
squarely in my part (automatic brightness / contrast).

### 4.17 A busy server during the coat (fixed in v2.2.1)

Sandbox pic: the coat request got `503: server busy`. `coat()` used raw requests, so the error escaped
the retry; `apply_remedy` took it as "coating refused" and switched to low vacuum on a specimen that was in
fact coated; the pass held. Fix: every chamber request goes through the retrying client, and after an
error the read-outs decide (coated: finish the cycle; uncoated: low vacuum). Three offline tests.

### 4.18 10,000x on a featureless field (field choice)

particle-size, pad-crack and patch-etched ended `hold_focus_unverified` at 10,000x on fields without
edges (a particle interior, a gradient, a flat film). Their verification put the best focus within 0 to
25 µm: probably close, but not proven. At 10,000x the field is about 12 µm wide, and the survey picks
texture in a 200x frame. **Whose part:** field choice (search / decisions). In the full pipeline the
alignment should run on the target, which has edges.


---

## 5. Recommendations

### 5.1 Use now

1. **v2.2.1 with its defaults** (`PreparedCalibrator()`) for every alignment, wrapped in
   `LiveAlignmentSession` (section 2.5). Pass `remedy="lowvac"` where coating is locked and
   `survey_mag=200` where the start field is featureless.
2. **Check `gunTransmission` before trusting any frame**, also outside v2.2 (verification frames, hunt
   frames). Below 0.9, call `specimen_prep.align_gun(live)`.
3. **Align on the target field, at the magnification the answer needs.** "Ready" on a survey patch does
   not carry back on a tilted stage (4.6), and a featureless field cannot verify (4.18).
4. **On BSE starts with a weak signal, the ETD is worth a try** (4.14), but it is not proven: in the sandbox
   both detectors aligned equally well at 4 kV; the ETD only gives more signal for the same gain.
5. **One script per run, no pauses, no sandbox jobs in parallel.** Check `session.state()["run"]` before
   long steps. Keep one of the two session slots free. Give up a practice run when done.

### 5.2 Next development steps, in order of value for effort

| # | Step | Why | Effort |
|---|---|---|---|
| 1 | Re-expose during a search when a frame clips > 20 %; carry the brightness from coarse to fine; let the signal settle after a coat (4.16) | 6 to 7 wasted frames and a hold in two batch runs; my part | Small |
| 2 | Re-check streaks when a pass ends on a flat or unverified curve (4.15) | Streaks that build up after the guard's one check | Small |
| 3 | Find the cause of the BSE-start failures (4.14): sandbox on an uncoated, low-texture field with BSE at 4 kV; then ETD / spot / dwell | All three BSE starts failed at 10,000x; BSE alone did not reproduce it | Small to medium |
| 4 | Run the alignment on the target field from the search, at the answer's magnification (4.6, 4.18) | Removes the tilted-stage carry-back and the featureless-field holds | Integration |
| 5 | Sandbox test of BSE and higher pressure against streaks on uncoated metalens; then a cone-angle re-test (restart) | The coat-locked remedy is the open blocker for cone-angle (4.7, 4.8) | Medium |
| 6 | Low vacuum at 10,000x: longer dwell or frame averaging (4.8) | 3 µs frames at 256 x 192 are noise in low vacuum | Medium |
| 7 | Focus prediction after stage moves on a tilted stage (4.6) | Only if the alignment cannot run on the target itself | Medium |
| 8 | mems stigmators (one edge direction) | The 2 misses of the 21 sandbox trials | Medium |
| 9 | Gun-rewrite trigger | The watchdog covers it, verified live (pad-crack) | Low priority |

Done since the first draft of this report: the streak gate and the remedy retry (v2.2.1, verified live),
the 503 fix, and the restart-and-test of all eight other practice problems (section 3.3).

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
- An idle run keeps charging wall time. The cone-angle re-test finished in 129 s and was then left open;
  2.5 hours later it showed 8931 s used of 1200 s but still `open` (only reads, no write to end it).
  It was given up at 23:50 on 16 Dec (0 attempts used). No session is open now.
- Restarting a practice problem resets its status: pad-crack, patch-etched and patch-unetched showed
  "solved" before the batch (best 0.0) and "abandoned" after it.

---

## 6. How to run

**Credentials.** The clients read `SEMTWIN_URL` and `SEMTWIN_KEY` from the environment or from a local
`.env` file, which is git-ignored. Never put the key in a URL, a script, a commit or a log.

```powershell
$env:PYTHONPATH = "src"
python -m pytest -q tests                      # offline tests (87), no network
python scripts/sandbox_validate_alignment.py --help    # live sandbox validation (SandboxClient)
python scripts/practice_column_probe.py try-hunt-cone-angle --skip-spot --quick-look --record   # resumes an open practice run
bash scripts/practice_batch.sh                 # restart, test and give up every practice problem except cone-angle
python scripts/practice_batch_summary.py       # the batch table
```

`--restart` starts a practice challenge again from its initial state. Use it only with the team's
approval: it deletes the run's action log. The guarded client allows it for practice ids only.

| Script | What it does |
|---|---|
| [sandbox_validate_alignment.py](../../scripts/sandbox_validate_alignment.py) | Provider / v2.1 / v2.2 on seeded sandbox starts against autoFocus / autoStig |
| [sandbox_v22_guard.py](../../scripts/sandbox_v22_guard.py) | v2.1 / v2.2 / v2.2.1 on charging specimens from far starts; `v221_noguard` tests the remedy retry alone |
| [sandbox_concerns_probe.py](../../scripts/sandbox_concerns_probe.py) | One experiment per open concern (freshness, drift, calibration, signal, low vacuum) |
| [practice_column_probe.py](../../scripts/practice_column_probe.py) | Practice run: gun, looks, v2.2.1 at 2000x and 10,000x, verification, optional restart / give-up, per-frame settings. Never submits |
| [practice_batch.sh](../../scripts/practice_batch.sh), [practice_batch_summary.py](../../scripts/practice_batch_summary.py) | The batch over all practice problems except cone-angle, and its table |
| [practice_gun_probe.py](../../scripts/practice_gun_probe.py) | Hunts the gun-rewrite trigger |
| [practice_focus_probe.py](../../scripts/practice_focus_probe.py) | Focus series and aperture wobble in an open practice run |
| [practice_figures.py](../practice/practice_figures.py), [handover_figures.py](handover_figures.py) | Report figures (from `outputs/`, which is git-ignored) |
| [v22_validation.py](../alignment/sandbox/v22_validation.py) | v2.2 sandbox validation tables |

---

## 7. File map

| File | Role |
|---|---|
| [prepared_alignment.py](../../src/sem_defect_hunt/prepared_alignment.py) | `PreparedCalibrator` (v2.2.1 defaults) |
| [specimen_prep.py](../../src/sem_defect_hunt/specimen_prep.py) | Gun, charging guard, streak check, coat (with `restore_column`), low vacuum, aperture, structure survey |
| [coarse_to_fine_alignment.py](../../src/sem_defect_hunt/coarse_to_fine_alignment.py) | v2.1 focus and stigmator search (used inside v2.2) |
| [live_adapter.py](../../src/sem_defect_hunt/live_adapter.py) | `LiveAlignmentSession`: fresh frames, retries, cost counter |
| [kinematics.py](../../src/sem_defect_hunt/kinematics.py) | Pixel-to-stage moves with rotation |
| [sandbox.py](../../src/sem_defect_hunt/sandbox.py), [practice.py](../../src/sem_defect_hunt/practice.py) | Guarded clients |
| [tests/](../../tests/) | Offline tests (87) |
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
