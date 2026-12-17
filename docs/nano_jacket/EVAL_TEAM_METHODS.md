# Why some team methods were not adopted: offline evidence (17 December 2026)

The final pipeline (`lab/`, settings in `lab/data/live_params.json`) answered 7 of 9 practice problems with the exact
code path of the scored runs. This note tests the team's methods that are not in that pipeline, on the same data. It
uses the saved frames of our live practice runs and the server's verdicts on them. The scripts and raw results are in
`docs/nano_jacket/eval_team/`.

Branches tested, as on GitHub at 10:00 on 17 December:
- Olivia `olivia/metrology` a9cd44e;
- Adam `feat/center-out-pipeline` 31ab2d6 (PR #8);
- Yichen `yyang3025/jepa-unet` dd6f694;
- Jie `jie-hackathon3` 8c0be51.
Mengkun's v2.2.1 is in `main` and is used (gun alignment idea; his calibrator on the gap-particle target).

## How the verdicts are used as ground truth

The server does not publish the true values. It does judge every answer:
- a correct answer v means the truth T lies within the tolerance of v, for example T in [v/1.04, v/0.96] for the 4 %
  particle-size tolerance;
- a wrong answer means T lies outside that band.
Practice samples repeat across runs (identified by the md5 of the first frame), so all verdicts on a sample are
intersected. A method's reading m is then counted as:
- **RIGHT** if every truth still possible is within tolerance of m;
- **WRONG** if none is;
- **?** if the verdicts cannot decide.
Every method reads the same frame: the final measurement frame of the run, or its highest-magnification frame when
the run has none.

## 1. Particle diameter (tolerance 4 %)

8 live runs on 7 samples. Three samples have a correct answer, so their truth is known to a narrow interval:
- 9.878-10.429 µm (three verdicts on one sample);
- 9.170-9.934 µm;
- 6.853-7.424 µm.

| Method (branch) | RIGHT | WRONG | ? | no value | On the 4 frames of correct runs |
|---|---|---|---|---|---|
| ours, `lab.recog.particle.particle_size` (BSE) | 1 | 1 | 6 | 0 | **inside the truth interval 4 of 4** (9.99, 10.27, 9.55, 7.12) |
| Olivia, outer-edge circle = her AUTO for round targets | 0 | 0-1 | 7-8 | 0 | **below the interval 3 of 4** (9.68, 9.61, 9.25, 6.76: 1.3-2.7 % under the lowest possible truth) |
| Olivia, halfmax / radial erf / feret / otsu | 0 | 1-4 | 4-7 | 0 | below the interval on every correct run, 2-12 % under the lowest possible truth |
| Olivia, ransac ellipse | 1 | 0 | 7 | 0 | inside 4 of 4, but **12.23 µm** on a ~5.2 µm particle in another run (a gross failure) |
| Adam, `metrology.measure_feature` | 0 | 3 | 5 | 0 | 11.73 and 11.67 µm on the ~10.2 µm particle; 32.4 µm on the 7.1 µm one |
| Yichen, `readout.circle` (/0.9421) | 0 | 1 | 0 | 7 | no value on 7 of 8 real frames (tuned to 96 x 96 synthetic scenes) |

Our measurement was not always right live: the ETD runs and one metalens run measured at 120 px were wrong. That is
why the pipeline now measures with BSE at about 60 px. The ENGINE agrees: 60 px reads within 0.5 % on all three
specimens. Olivia's outer-edge fit is the best of the other methods and is close to ours, but it reads low on every
sample with a known truth, consistent with a 5-16 % low bias for an outer-circle fit in the ENGINE (16 particles per
specimen, known diameters). It was therefore not adopted.

## 2. Unetched square side (tolerance 3 %)

3 live runs, 3 samples, all answered correctly by our pipeline.

| Method | Readings (µm) | Verdict-backed |
|---|---|---|
| ours, `lab.recog.square` (submitted) | 48.68, 46.66, 49.81 | RIGHT 3 of 3 |
| Olivia, `square_side` / AUTO (rotated-rectangle erf sides) | 48.66, 46.63, 49.72 | within 0.2 % of ours on all three; ? (the verdicts cannot decide 0.2 %) |
| Adam, `measure_feature` | 48.68, 46.74, **138.19** | one gross failure |
| Yichen, `readout.square` (/1.0246) | none, **15.57**, **12.35** | WRONG 2 of 3 |

Olivia's square measurement is as good as ours on these samples. Ours stays, being the one tested end to end on the
live runs; hers is a valid cross-check.

## 3. Cone sidewall angle (tolerance 10 %)

Our pipeline: 5 of 5 correct live. In the ENGINE, on 96 policy hunts, the angle network C was within 10 % on 85
against 74 for our formula (paired score difference +0.173 ± 0.036).

The other branches' angle methods need data our pipeline does not take, so they could not be run on these frames:
- Olivia's `sidewall_angle*` needs a pillar height or tilted views;
- Yichen's `slope()` needs two acquisitions at 30° and 45° stage tilt.
Neither branch implements that acquisition live, so neither can answer a scored run as it stands.

## 4. Localisation (locate hunts)

Full benchmark, method and tables: [eval_team/LOCALISATION.md](eval_team/LOCALISATION.md) (prepared in a second
session on the same server, offline, all teammate code read only). Data:
- LIVE: 18 of our practice runs on 15 samples. The reference is the mean answer of the correct runs of a sample, so our
  own LIVE errors are circular (they show consistency, not accuracy).
- ENGINE: 50 hunts of our shipped policy, 10 own seeds per locate hunt, every frame saved with the exact target position.

Each detector was run on the same frames. Three questions: does it put the target within tolerance on the zoom and
verify frames; does it fire at the target on survey tiles that contain it; does it fire on survey tiles that do not.
The survey decides where the policy goes, so the last two decide whether a run can be won at all.

| Method | Zoom / verify frames | Survey tiles with the target | False hits on tiles without it |
|---|---|---|---|
| ours | all hunts except patch-etched (by design, below) | LIVE 17/17, ENGINE 63/63 | LIVE 0/45, ENGINE 1/161 (asic and soimems) |
| Yichen V8 | equal to ours; better on pad-crack verify frames (ENGINE 26/30 vs 20/30) | fails at survey scale: patch-etched ENGINE 0/10, particle-find 1/23 | very few (ENGINE 1/90, 1/49, 0/22, 2/67) |
| Adam `VoidAndDefectDetector` | fails track-crack (ENGINE 0/20 found); pad-crack median error 10.3 µm | | every tile passes his acceptance rule (295/295) |
| Olivia `auto_measure` | a centring step, not a detector: correct only when the target is nearest the frame centre | not applicable | not applicable |

- patch-etched: our detector returns nothing on the zoom frames, because the 55 µm square fills most of the field.
  This is by design: the answer is the 150x survey sighting plus the drift correction; the zoom frames only check
  focus and size. ENGINE 10/10 correct, LIVE all three runs that have a reference correct.
- None of the other detectors can replace ours, because none finds the target reliably on the survey tiles.
  Yichen's is the one useful at zoom scale: see section 6.

## 5. Jie's decision agent

**Branch `jie-hackathon3` 8c0be51 (the version at the 10:00 deadline).** His `DecisionAgent` (own plan, calibrator
and `DefectDetector`) runs end to end in the ENGINE harness. Over 100 runs in 4 configurations, including his plan with
Adam's detector: 0 answers verified by the agent, 3 correct by chance, and never a wrong answer marked verified. Our
shipped policy on the same seeds: 46/50 correct. Details: LOCALISATION.md, section "ENGINE: Jie's DecisionAgent".

**Branch `jie-hackathon3-practice-agent` 088844a (pushed 11:38, after the deadline).** A new practice agent in its own
folder, built on our `lab/` solver plus his own solvers. It is not the code tested above. His report gives live
practice verdicts that bear directly on our weakest hunts (section 6); they are his runs on his operator, and have not
been reproduced by us yet.

## 6. Review of the strong points: what is worth borrowing

All nine scored hunts have the same weight: score = 1000 · q · exp(−t/900), with q = 1 for an exact answer and 0.5 at
the tolerance (`materials/api/challenges.json`). A method can therefore matter in three ways: it turns a wrong answer
into a right one, it raises q, or it saves time. Every point where another method did better in sections 1-5 was
checked against these three levers.

**Counterfactual on the answer frame (ENGINE, 10 seeds per hunt).** For each run of our policy: our submitted answer,
and the answer it would have given with another method's position on the same frame (the last zoom frame, from which
the policy answers), with the same drift correction. Truth from the engine.

| Hunt | ours (submitted) | Yichen on the answer frame | Adam | Olivia |
|---|---|---|---|---|
| track-short | 9/10 right, mean q 0.833 | **10/10, mean q 0.972** | 10/10, 0.970 | 9/10, 0.875 |
| track-crack | 10/10, 0.963 | 10/10, 0.971 | 0/10 | 7/10, 0.628 |
| pad-crack | **10/10, 0.966** | 8/10, 0.781 | 3/10, 0.260 | 8/10, 0.778 |
| particle-find | 7/10, 0.648 | 7/10, 0.647 | 7/10, 0.646 | 6/10, 0.550 |

(mean q counts a wrong answer as 0.) Scripts: `eval_team/swap2.py`, `eval_team/consensus.py`.

Findings:
1. **track-short: Yichen's zoom detector is better than ours where it matters.** In 3 of 10 runs (seeds 71004,
   71006, 71008) our detector on the zoom frame, taken before the final focus, lands away from the point where Yichen's
   and Adam's agree; the final error of those runs (0.74, 0.25, 0.24 µm) equals that disagreement, and 71004 is our only
   wrong track-short answer. A rule that keeps ours unless Yichen and Adam agree with each other and differ from ours by
   more than 0.3 tolerance gives 10/10, mean q 0.966, and changes nothing on track-crack and pad-crack. Candidate for a
   second opinion at zoom (credit: Yichen Yang); to be validated end to end on new ENGINE seeds and in practice before
   it enters the scored settings. LIVE, ours and Yichen's agree on all six track-short target frames.
2. **particle-find: the misses are ours, and no other detector fixes them.** All four methods place the particle
   within 0.05 µm of each other on every zoom frame; the error grows with each zoom step (metalens 1.4 to 3.0 µm,
   asic up to 0.5 µm), i.e. the image drifts during the zoom and our particle-find policy has no drift correction
   (the track policies have one). LIVE, particle-find was 3/3 correct, so whether this drift exists on the server is
   still to be checked.
3. **pad-crack verify frames:** Yichen's detector accepts more of them, but our answer comes from the zoom frame,
   where ours is best; no gain.
4. **patch-etched:** using another method's zoom centring does not improve on our survey answer (best: Adam, mean q
   0.805 vs our 0.825).
5. **Measurement:** Olivia's square side equals ours (no score gain; a cross-check at most); her particle diameter
   reads low (section 1). Cone: no other method can run live (section 3).
6. **Jie's new practice agent (088844a)** reports, from his live practice runs (`jie_practice_agent/report/practice_runs.csv`):
   - a 20 nm carbon coat at the start (vent, coat, pump, beam on: 4 actions, about 10 s) removes a charge print of the
     wires that misleads focus and stigmator scans on the chip. With it, track-crack went to 4/4 (answered by our own
     `nj` solver) and track-short to 4/4 (his `strict` solver); without it both were wrong in every run.
   - gap-particle: his `grain` solver, 3 of the last 3 runs right (3/4 in all). Our pipeline has no right gap-particle
     answer.
   These are the two largest possible gains of this review (a wrong hunt is worth about 0, a right one up to 1000).
   The coat is not a locked action in the scored hunts. Status: to be reproduced with our pipeline in practice.
