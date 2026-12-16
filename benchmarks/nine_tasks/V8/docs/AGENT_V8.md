# SEM Agent V8

V8 runs a detector-driven search on the nine zero-point SEM Defect Hunt practice tasks. It does not submit answers. There is no score or correctness verdict for an abandoned run. The controller uses image analysis and instrument readings, with no chat model or external inference account. A task number selects a detector and measurement rule.

## Review recordings

Open SEM_Agent_V8_Viewer.html in a desktop browser. Select a task and use the arrow keys to step through raw detector previews. Compare the first detection and the repeat scan. The ZIP contains the original PNGs and timing records. Review requires no installation.

## Live acquisition

Use the project's dependencies plus NumPy, SciPy, OpenCV and Pillow. The V5 optional libcurl bridge speeds up repeated microscope operations. See its build command in src/sem_defect_hunt/v5/persistent.c. The Python transport can also run without it.

Only run the following on an authorized, previously unplayed practice task. It creates a live zero-point entry. The command prompts for the agent credential without echoing it. The default operator and team are SEM_JEPA_Yichen and Nano_jacket. Set --operator and --team to the matching registered agent if needed. A key can also be supplied to the process via SEMTWIN_KEY.

```sh
python -m sem_defect_hunt.v8 --practice --tasks 1 --out recordings --end-saved --review
python -m sem_defect_hunt.v8.viewer recordings review.html
```

Select distinct tasks from 1 to 9. Each starts a separate instrument. The first command waits after writing the result. Entering end at that prompt publicly marks that run abandoned, releases its slot and earns zero points. Without --end-saved the agent leaves a run open. With --end-saved and no --review, it closes immediately after validation. No automatic restarts are supported. The live driver rejects unknown identities, mismatched briefings, used answers, existing recordings and other sessions. Local ownership tickets are private working files. Never include these, API keys or session IDs in a shared recording.

## Optical feedback

1. V8 measures source transmission and fits four one-dimensional peaks to log transmission using paired manual tilt and shift probes. It rechecks the joint setting and restores the starting setting if transmission falls.
2. V8 brings the specimen to zero tilt, clears rotations and beam shift, and uses a 10 mm working distance. Focus starts from the nominal surface height. Two overlapping 1,270 µm surveys guide the search. The ETD settings are 5.5 kV and spot 3. Survey and alignment scans use 512 × 384 at 1.5 µs. Detail images use 1024 × 768 at 5 µs.
3. On a candidate in tasks 1 through 8, adjust.autocontrast uses the 0.5th and 99.5th percentiles to control gain and the median to control brightness. A featureless image leaves the settings unchanged. adjust.optimize compares the initial focus and two offsets, then varies stigmator X and Y separately. Only changes exceeding a noise margin are retained. The controller applies the settings through permitted controls. All server automation stays disabled.
4. A fresh detail image must reproduce the candidate. Centers must agree within the location limit, with 2 µm for particle diameter and 3 µm for film. The diameter and side length also need agreement within 4% and 3%, respectively. When two square detections move by more than 3 µm but no more than 8 µm, V8 takes another image with unchanged optics. The two corrected positions must then agree within 3 µm and the two corrected film measurements must agree within 3%. The first disagreement remains visible. Repeat agreement alone does not establish accuracy.
5. For pillar taper, V8 uses a separate calibration at fixed gain and a focus offset of 82.32 µm. A six-direction scan and symmetric probes maximize lattice contrast before the radial profile measurement. The 0.60 µm pillar height is specified in the task. This calibration depends on the twin's detector and rendering.

Source files are in src/sem_defect_hunt/v8. Run python -m pytest -q tests/test_v8*.py offline. The release includes the recorded decisions, request durations, scan locations, image metadata and public closure checks. Timestamps for the server's wall clock, simulated beam time and client processing have distinct origins.

## Recovery policies

- The M4 search can request a narrow scan if a single conductor has a localized deficit that is absent from its neighbors. Only the resolved image can support a break. On a close-up it checks both contrast polarities and the transverse terminations. If correcting the optics moved the M4 or M3 position by 0.6 to 2 µm, one more frame at fixed optics may support a provisional location. The original disagreement stays in the record.
- The M3 check seeks a particle spanning two adjacent conductors in projection. Low contrast on the 25 µm view triggers a 76 µm context view. Projected overlap is the visual criterion available to the agent. It cannot measure electrical continuity.
- A failed square fit triggers a second check after subtracting the median of each raster row. The raw image is preserved. Signed edges, square geometry and evidence of surrounding texture are still required. This correction assumes that the substrate occupies most of the image width.
- On a gap proposal, a transverse intensity profile can guide a revisit. Only the supported compact-core test can validate a high-magnification location. The controller can retry an unresolved 7 µm field with corrected optics, with two fresh detections required.

The live series is a development run. Tasks 1, 4, 5 and 6 were used to diagnose failures or change the procedure while their individual practice sessions were open. The release preserves all unsuccessful passes. A new sample per task with the final code frozen would be needed for a prospective test. No online answer or correctness check is part of this release.

If the row-corrected field still fails, V8 may double its digital contrast for another fit. The additional fit is skipped when more than 0.5% of pixels would be clipped. This step changes the analysis input only. Stored scans and reported acquisition parameters are unchanged.

## Separate film review

The optional film_review.consensus function estimates side length from three accepted, independently acquired film fields only when the largest and smallest dimensions differ by at most 3% of the smaller value and at least half the smallest fitted square is common to all three stage footprints. It reports the median separately from the original decision. This retrospective rule was developed on task 7. It does not validate the absolute location or change a withheld result. The 50% overlap condition is a heuristic that needs new specimens.

Task 8 also checks for a dark disk inside a bright gap when the positive intensity test fails. Both flanks must show paired, consistent steps. The disk must be compact, fit between the steps and lie near the coarse proposal. A displaced disk up to 1.85 µm from the center can aim a fresh scan. If the measured position moves by more than 0.45 and up to 2 µm, a final pair under fixed optics must agree within 0.45 µm. This branch was developed with the live practice specimen.

When the high-resolution pillar frame fails the row-freshness test after a refresh, V8 can move 14 µm along X and try a second detail scan on the test patch. The same stigmation and detector settings apply. This is a single bounded retry. The subsequent lattice verification is mandatory. Task 9 records additional raw received detector planes in its working folder so rejected images can be audited. The run summary only counts fields that passed the raster check.

On resuming the same owned taper session at a calibrated high-magnification focus, the controller can reuse both stigmator readbacks. It first obtains new surveys. If the reference area has shifted or saturated, it checks up to four neighboring sites around the survey proposal with unchanged gain and focus. The original radial profile and sampling tests still apply.
