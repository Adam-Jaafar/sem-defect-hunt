# Offline Virtual SEM wide-field acquisition

This code runs the nine built-in task types from the offline Virtual SEM engine in Chromium. It contains no competition credentials, challenge control calls or answer routes. The files work with the public Virtual SEM v1.15.0 by Diogo Aguiam and Joana Santos (INL). The browsable report and detector archives are already built. Everything below concerns reproducibility.

## Inputs

The simulator and Three.js distribution are external dependencies, omitted from this code package. The collector checks their hashes and supplies their contents to an isolated temporary browser page. During capture, the page can load only this local HTML and the pinned Three.js module. Use these exact sources from 15 December 2026, saved beside the Python scripts.

- hack.html from https://virtual-sem-hackathon.bracara-photonics.com/ (public page without a session), SHA-256 1a0e8b8318c2d9c0f218d751403f55f4056be54d9d6fe09eb0854e5e620d8ed9
- three.module.js from https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js, SHA-256 76dea8151bc9352aef3528b4262e249b2604f62543828328db978d060d61a495

The version-checked 512 × 384 adaptation changes the local detector calculation grid and refreshes the current low-pass detector cache before readout in TV mode. No changes are written back to the original files. An attribution note and modification notice accompany the temporary copy. The full-resolution comparison uses the unmodified simulator with a state restore to refresh that cache.

## Acquisition and checks

Use Python 3.12, the packages in requirements.txt, Chromium with WebGL 2 support, and the DejaVu Sans fonts for PDF and plate rendering. The default collector displays terminal progress. The wide-field collector also has a progress bar in the browser when launched with --headed. The output folders must be fresh for different seeds or settings. Existing complete JSON records are treated as checkpoints.

```sh
python -m pip install -r requirements.txt
python -m playwright install chromium
python collect_dataset.py --samples-per-feature 1 --base 71234 --out-dir focused
python collect_wide.py
python paired.py
python screen.py dataset review
python screen.py paired review_low
python exposure.py
python release.py dataset release
python release.py paired low
python pixel_check.py dataset release/pixel_check.csv
python pixel_check.py paired low/pixel_check.csv
python viewer.py --review review/review.csv --paired paired
python report.py release out/SEM_Acquisition_Atlas.pdf
python plate.py
```

The standard 512 × 384 schedule is 33 seeds per task, plus one each for the pad crack, open track and electrode gap. Each target has a distinct seed. The second series uses identical seeds, offsets, specimen and optics commands at lower detector gain. Detector noise, residual automatic alignment and wall time can vary between runs. Checksums identify the actual archived observations. Use the two series together only with the shared split in manifest.csv.

The program reads the reference dimensions and location of each locally generated specimen. Its purpose is supervised acquisition. These checks do not evaluate an autonomous agent. The extra full-resolution pilot and rejected initial series in the audit use their own seed series and are excluded from the 300 pairs. See DATA.md for the coordinate convention and interpretation.
