# SEM Agent V5

This experimental agent operates the digital twin in an unscored sandbox. It handles nine task requests with a shared survey, task-specific image tests and an explicit option to abstain. It has no path for starting a challenge or submitting an answer. The local tests cannot establish an official score.

## Review without a Python environment

Open the supplied inspection HTML in a browser. Select the run, task and frame. Use **Play** to walk through the exposures, and select the associated model overlay to see where the detector responded. The standalone search replay is a separate experiment with reference masks. All playback is local and requires no credential.

## Install and run

Python 3.10 or later. A CPU is sufficient. The bundled model files are local PyTorch state dictionaries. Load them only from a trusted release. From the project root, install the runtime and run the offline tests.

```sh
python -m pip install -e '.[v5,dev]'
python -m pytest -q tests
python -m sem_defect_hunt.v5 --help
```

Supply the agent key through a secure environment variable named SEMTWIN_KEY. The command below creates its own unscored session at the official HTTPS host. It verifies the specimen, performs all selected tasks, logs the observations, then releases only its own session. Use a fresh directory on every run. Each run consumes sandbox time and network bandwidth.

```sh
python -m sem_defect_hunt.v5 --sandbox --method unet --array-guide --seed 75413 --start-seed 8044 --retries 1 --out study_u
python -m sem_defect_hunt.v5 --sandbox --method jepa --array-guide --seed 75413 --start-seed 8044 --retries 1 --out study_j
python -m sem_defect_hunt.v5.viewer --out inspection.html study_u study_j
```

The two recorded comparison runs also used --persistent. This optional Linux accelerator reuses a TLS connection. Build the local shared library before selecting it, using a C compiler and libcurl development files version 7.85 or newer. Ordinary operation uses the curl CLI or the Python HTTPS client.

```sh
cc -O2 -fPIC -shared src/sem_defect_hunt/v5/persistent.c -lcurl -o src/sem_defect_hunt/v5/_persistent.so
```

The local engine mode requires the original standalone digital twin, the pinned Three.js module, a working Chromium installation and the standalone extra. The two third-party files are excluded from this release. Their SHA-256 fingerprints are checked in standalone.py. The browser reads local copies only and rejects other routes. Local engine time and network time have different meanings.

```sh
python -m pip install -e '.[v5,standalone]'
python -m sem_defect_hunt.v5 --standalone twin_folder --browser /path/to/chromium --method geometry --tasks 1 2 --out local_check
```

## Control policy

The environment supplies a repeatable random starting stage pose with X within ±170 µm and Y within ±130 µm. The camera checks stage travel, clearance and the measured raster. Focus is bracketed around the stage working distance at −60, +60 and 0 µm. The default stays at the geometric estimate unless the sharpness metric improves by more than 5%. Optional --stig adds four stigmator probes. These are modest focus and astigmatism adjustments. The test does not demonstrate recovery from arbitrary column or source misalignment.

The agent ranks proposals with a weighted sum of task morphology (0.59), detector output near the candidate (0.22) and task-oriented edge or intensity features (0.19). These are heuristic weights. The image map is a generic anomaly response. The policy cannot read hidden defects, answer coordinates, reveal labels or the specimen seed. It uses public stage and pixel readings to recenter a candidate, then rechecks it in a narrower field. --retries 1 permits a second region after failed evidence. A rejected raster is discarded. An unsafe instrument state stops the run.

With --array-guide a circular region found on the wide metalens image takes priority over borders. The taper task takes a six-position fine-focus sweep at 1 kV and a 5 µm field before evaluating the sidewalls. If a pillar is resolved it attempts a 30° and 45° pair, checks registration and compares two flank fits. Rejecting ambiguous registration is essential because the lattice is periodic. Tilt-angle inference assumes 0.60 µm nominal height and an isolated silhouette. It remains experimental.

| Task | Test applied at the selected site |
|---|---|
| Loose particle | Closed rim with edge support and interior relief |
| Particle diameter | Area-equivalent circle from a radial contour in µm |
| Cracked pad | Elongated dark slot with brighter material on both banks |
| Open track | Missing segment between aligned vertical wire ends |
| Short circuit | Bright material reaching both neighboring horizontal tracks |
| Missing pillars | Low-texture dark square in a textured array |
| Unetched film | Opposite contrast and four matched edges for a side length in µm |
| Electrode gap | Submicrometre particle between electrode ridges |
| Pillar taper | Consistent projected flank angle from two registered views, in radians |

Specimens are grouped to reuse surveys and, when the pose and scan settings match, detail frames. This sharing applies to the joint sandbox run. A set of isolated challenge starts would incur additional setup. One task may therefore have zero new scans. A failed detection can reflect missing defects, limited coverage, focus or poor transfer. Treat every positive as an image-based hypothesis.

Optional --claude is off by default. With an appropriate ANTHROPIC_API_KEY and a reachable official Anthropic endpoint, it sends one fixed task description and up to eight numeric candidate summaries. It accepts one valid candidate index. No raw image, SEM key, stage, user text or control interface is exposed to the planner. Invalid replies and missing credentials select the local ranking. SEM_CLAUDE_MODEL can override the default model. The recorded runs did not use this option.

## Reproduce training and evaluation

The data directory needs the earlier SEM_Defect_Hunt_500_Targets.zip and SEM_Seed_Splits.csv. There are 350 train, 75 validation and 75 test targets, each at two scales. All targets sharing one specimen seed stay together. Use a separate copy of the project if retraining, since these commands replace the default detector weights.

```sh
python -m sem_defect_hunt.v5.train_unet --data data --metrics out/unet_metrics.json --epochs 30
python -m sem_defect_hunt.v5.train_jepa --data data --metrics out/jepa_metrics.json --epochs 35
python -m sem_defect_hunt.v5.compare_vision --data data --metrics out
python -m sem_defect_hunt.v5.replay --data data --out out/replay --split test --threads 1
python -m sem_defect_hunt.v5.guided --data data --out out/guided --split test
```

U-Net uses 4×4 pooled mean and maximum channels. JEPA jointly learns a supervised foreground mask and a masked embedding predictor with a moving-average teacher. Both operate on crops of existing detector frames. There are no independently rendered training defects. These pipelines differ in architecture, resolution, crop distribution and checkpoint selection, so their performance difference cannot be attributed solely to a loss function.

The direct localization test uses the largest activation inside the annotation and a validation-set cutoff. Its background windows have no annotated target pixels, though other features may be present. The shuffled replay uses a jittered 12-tile cover with 12 starting orders for each of 150 views. The model sees only the current tile and stops on its first accepted peak. The guided replay is exploratory. It first ranks the same tiles from a 2×2 average-pooled overview of the stored image. It counts that overview and every visited tile. Both experiments reuse detector pixels and exclude physical moves and network time.

Runtime logs contain frames.json (stage, focus, image scale and acquisition times), tasks.json (ranked candidates, timings, accepted estimates and rejections), transport.json (API operation timings without bodies, credentials or identifiers), and run.json (settings, weights fingerprints and total duration). F-number PNGs store the most significant eight detector bits at the actual scan resolution. Suffixes identify model maps. The original server PNG is 16 bit. The standalone HTML uses compressed previews.

## Revision after the paired test

Commit 67f346a supplied the acquisition policy for the paired comparison. Its array detector sometimes followed a substrate edge when the die occupied much of the frame. The subsequent revision also evaluates intensity percentiles 90, 92 and 94, closes small lattice holes, and ranks sufficiently circular regions by area and shape. The regression fixture is the unannotated 512 × 384 detector image from the U-Net metalens survey, frame F043. A regression check on this image measures implementation consistency only. The later metalens inspections are separate development runs.
