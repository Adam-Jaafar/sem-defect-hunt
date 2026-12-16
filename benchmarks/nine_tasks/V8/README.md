# SEM Agent V8

The nine-task controller searches from a randomized starting pose, adjusts the virtual SEM and checks candidate defects on repeated exposures. It uses image measurements and control readbacks. V8 runs without trained weights or a cloud model.

- Read the [V8 field report](SEM_Agent_V8_Report.pdf) for the nine zero-point practice runs and their timings.
- Inspect the [controller](src/sem_defect_hunt/v8/controller.py), [optics](src/sem_defect_hunt/v8/adjust.py), [practice interface](src/sem_defect_hunt/v8/practice.py) and [tests](tests).
- The [operating notes](docs/AGENT_V8.md) explain the acquisition and review paths. A live practice run creates a public entry. V8 contains no answer submission step.
- Download the [source snapshot](SEM_Agent_V8_Source.zip) for the complete historical benchmark scripts through V4, V5–V8 source, tests, documentation and checksums. This folder exposes the current package, all four generations of its dependencies and their tests as plain source.

## What the tests establish

The offline twin supplied known references after the decisions. Nine fresh scenes, one per task, met the numerical tolerances. The server also checks image quality, and the local comparison omits that grading step. Recorded practice produced candidates on two first passes and seven tasks after development retries across 21 passes. The film and taper decisions were withheld. No answers were submitted. The live success rate is unknown.

The final code replayed the nine recorded practice decisions and the nine offline decisions. These replays use the same images as the original runs. They test reproducibility. The V5 U-Net and JEPA training studies use a separate set of 11 Reveal labels. They do not measure the accuracy of the nine-task V8 controller.

## Offline software check

Start in this directory with a clean Python 3.12 environment. The v7 extra provides OpenCV for both V7 and V8.

```sh
python -m pip install -e ".[v7,dev]"
python -m pytest -q -rs -p no:cacheprovider -o "python_files=test_v8*.py" tests
python -m sem_defect_hunt.v8 --help
```

The source-only V8 run passed 46 checks. Six additional checks require earlier detector archives. All 52 passed when those inputs were present. The source snapshot provides the fixture layout in V8_SOURCE.md. The separate private evidence package contains the viewer, lossless frames, per-frame settings, decisions and timings. Credentials, original datasets, raw practice recordings and model weights are excluded from this public release.
