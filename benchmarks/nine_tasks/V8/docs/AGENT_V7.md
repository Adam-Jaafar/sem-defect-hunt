# SEM Agent V7

V7 searches detector images in the Virtual SEM. One controller selects a structural test from the requested task, acquires an overview pair, ranks candidate regions and checks the detail image. A weak candidate can trigger a narrower scan. The controller may abstain. No model service, API for language models or GPU is required. V5 and V6 retain their earlier learned models for reproducing baselines.

## Review

Open SEM_Agent_V7_Viewer.html locally. Select any task, specimen and frame. Use the reference switch to see post-run positions on the offline cases. The comparison tab holds the original V7 development pass and the V6 run with matching seeds. The live tab shows every exposure in the final sandbox run. Compressed previews are for inspection. Use the lossless detector PNGs for analysis.

## Install

Use Python 3.10 or later with an editable checkout. The optional native client requires libcurl and a C compiler. The default Python transport remains available without building the shared library.

```bash
python -m pip install -e '.[v7,standalone,dev]'
cc -O2 -fPIC -shared src/sem_defect_hunt/v5/persistent.c -lcurl -o src/sem_defect_hunt/v5/_persistent.so
python -m pytest -q tests/test_v7*.py
```

Install the v6 extras to run older learned baselines and the full test suite. Optional native tests use SEM_STANDALONE_DIR and SEM_CHROMIUM.

## Live, unscored sandbox

Set SEMTWIN_KEY in the environment only. Always choose a new output directory.

```bash
python -m sem_defect_hunt.v7 --sandbox --out release
```

The client opens its own sandbox, checks identity and microscope status, and releases the sandbox on exit. It has no challenge start, reveal or answer command. The only extra action allowed by V7 is automatic stigmation for the metalens test lattice. An unscored specimen may have no requested fault. A local answer is a candidate only. The client groups tasks by specimen and reuses a detail frame only when pose, focus and requested width agree within the specified tolerances. The cache clears on a specimen or stigmation change. Use --tasks 9 for a taper-only check, --initial-optics for the previous zero-stigmation protocol or --http-client to force the standard Python transport.

The ETD settings are 5.5 kV, spot 3, contrast 28 and brightness −6. At stage X = 0, Y = ±150 µm the 1,270 µm fields give overlapping views at 512 × 384 pixels and 1.5 µs dwell. Details use 1024 × 768 at 5 µs. Stored grayscale PNGs retain the high byte of the native 16-bit detector. At zero tilt, recenter on the detected pixel center by subtracting its offset from the reported stage position. Effective pixel pitch includes the focus correction. The nominal focus offset is 88 µm for devices, 82 µm for the metalens and 82.32 µm for the aligned taper detail.

The taper fit uses an empirical 80–20% radial falloff on a regular lattice. It assumes a 0.60 µm height and a factor of 3.54 calibrated on four development images. A weak or inconsistent rim requires a matched pair of angled views or an abstention. The empirical estimate alone cannot validate physical sidewall geometry. Automatic alignment and fixed working heights limit transfer to a misaligned challenge.

## Native offline evaluation

The offline adapter expects the pinned public standalone HTML and Three.js assets used in V5. They are separate from this package. Replace ENGINE and CHROMIUM below with local paths. The evaluator creates one built-in flaw per specimen. No defect pixels are drawn. Only the evaluator uses the seed, native reference and measurement labels. The test starts after the twin's native column preparation. No remote requests are required.

```bash
python -m sem_defect_hunt.v7.lab ENGINE --browser CHROMIUM --out runs --reps 1 2 3 4 5 6 7 8 9 10 --initial-optics
python -m sem_defect_hunt.v7.lab ENGINE --browser CHROMIUM --out paired --tasks 9 --paired-taper --reps 1 2 3 4 5 6 7 8 9 10
python -m sem_defect_hunt.v7.lab ENGINE --browser CHROMIUM --out fixed --tasks 9 --reps 0 1 2 3 4 5 6 7 8 9 10
python -m sem_defect_hunt.v7.lab ENGINE --out runs --scores-only
```

The primary release table uses tasks 1–8 from runs and the ten fresh T9 specimens from fixed. The original 90-case table remains separate. The paired folder tests the corrected taper policy on the same ten original seeds. R00 is reserved for the V6 development cases. Do not pool these studies. The early matched run preceded the one-row gap trigger and taper fix. Its traces are preserved. Use --cached with a verified v7.local survey collection for the original cases and paired retests. This charges the earlier acquisition plus specimen reload. Timing varies with CPU contention and instrument service latency.

One case passes if the returned site is within local tolerance and its measurement, if requested, meets the unit and error limits. A withheld answer counts as a miss. Task 9 is angle-only. The local evaluator imposes no requirement for two tilted views on that task. The output records sites, step costs, field widths, projected reference positions and camera settings. These local tests provide no competition score.
