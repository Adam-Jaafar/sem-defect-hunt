# Virtual SEM   /   Lower magnification series

This collection contains one independent seed for each target. The standard and reduced gain archives contain two scans of the same 300 seeds. They form 300 matched pairs. Keep every related field, crop and exposure together. Each subject belongs to one of nine task folders numbered in the same order as the SEM Defect Hunt.

## Provenance and scope

The images come from the official Virtual SEM 1.15.0 by Diogo Aguiam and Joana Santos (INL), downloaded from https://virtual-sem-hackathon.bracara-photonics.com/ on 15 December 2026. They are digital twin outputs from an isolated copy of the simulator. They are separate from experimental SEM data and the unscored online sandbox observations. No answer was sent to a challenge or leaderboard. The standalone Hunt button has a different catalog. For all nine tasks, an offline engine run selected the built-in specimen and flaw, read its reference point and dimensions, and acquired the detector image with a randomized stage offset. No custom defect primitives or post-acquisition changes to training pixels were used.

The local scan adaptation set the calculation grid to 512 × 384. It also refreshed the existing low-pass signal buffer for the current field before detector sampling to avoid carryover. The specimen builders, geometry, electron optics and shader formulas stayed intact. The separate pilot archive includes the unmodified 1024 × 768 engine with a warm buffer. These acquisitions use the TV scan path at 5 µs per pixel and 15 kV with ETD. Source, lens and astigmatism alignment were applied. The focus plane accounts for mount and target height. Actual wall times reflect software rendering in Chromium and can vary sharply with CPU load.

## What is in each folder

- frames/ contains the original 16-bit grayscale PNGs without overlays.
- crops/ contains exact image regions. Crop pixels have been checked against their corresponding frames. The boxes supply context for visual review. They are not segmentation masks.
- metadata/ contains acquisition settings, timings, simulator dimensions, anchors and quality checks for each frame. The filenames, folders, metadata and overlays reveal the class or answer. Use only eligible image pixels and necessary calibration as model input.
- labels.csv provides the index for each task. The root manifest.csv covers all nine tasks. Join the exposures by uid and verify the seed. Each archive uses the same split of 207 training seeds, 45 validation seeds and 48 test seeds.
- annotations.json gives target points, crop positions and available nominal geometric dimensions. tasks.csv reports timing by task. Pixel measurements in pixel_check.csv use the known site and a simple image-based estimate. They are for checking scale. No trained detector was evaluated.

## Coordinates and calibration

Pixels use a top-left origin with x right and y down. The first pixel center is (0.5, 0.5). Crop bounds are [left, top, right, bottom) with exclusive upper bounds. The local geometry at zero rotation and tilt gives the target stage coordinates as minus the first and third components of the specimen point in µm. The effective pixel size is the displayed nominal pixel size multiplied by 1 + (working distance minus lens focus) / 40 mm. Use the calibrated pixel size and stage center in manifest.csv. The row's actual detector settings override any requested field width, which can be limited to retain enough pixels on the smallest targets.

## Label strength

The six location targets use simulator center coordinates. Particle diameter and film side are nominal dimensions. The task 9 sidewall angle is the value set by the simulator. The image shows the test lattice, and its period can be checked. A top view alone does not establish the physical sidewall angle. Nominal circle outlines indicate the geometric envelope and can differ from the observed intensity boundary.

The simulator's size test uses a reference scale. For the pad crack this is a conservative 15 µm length. For the open track it is the wire width. For the array it is the nominal pillar diameter. The additional image screen checks particle contrast, slot contrast, gap contrast, patch edges or lattice periodicity as appropriate. This confirms a useful local feature without establishing how a search policy performs over an unobserved specimen.

This is a positive-only, target-guided set. Specimen, magnification and background differ by task. Tasks 1 and 2 both depict a particle but have different goals. Avoid evaluating nine-way defect classification on these fields alone, because the specimen and imaging conditions are shortcuts. Reserve defect-free and confusable windows, and separate external sandbox seeds, for evaluating rejection and transfer. Do not mix exposure pairs across splits.
