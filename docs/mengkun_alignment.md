# SEM 3.2 — Mengkun's offline image alignment

The module controls brightness, contrast, lens focus and two stigmators on one fixed field. It measures image quality and returns a fresh image for the detector. It never connects to a server, moves the stage, starts a task or sends an answer. Only the offline simulator is supplied.

[Read the three-page comparison](alignment/SEM32_Methods_and_Results.pdf) · [Inspect the per-frame trace](alignment/trace.csv)

![Exposure, focus and stigmation on a simulated texture](alignment/SEM_Alignment_Demo.png)

## Reproduce the results

In PowerShell, open the repository root. Use Python 3.10 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy>=1.26" "scipy>=1.11" "pillow>=10" "matplotlib>=3.8"
.\.venv\Scripts\python.exe scripts\demo_alignment.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_image_control.py -v
.\.venv\Scripts\python.exe scripts\benchmark_alignment.py --first-seed 501 --count 15
.\.venv\Scripts\python.exe scripts\compare_alignment.py
.\.venv\Scripts\python.exe scripts\compare_alignment_regions.py
.\.venv\Scripts\python.exe scripts\plot_alignment_regions.py
```

The demo writes to `outputs/demo`. All benchmark and comparison scripts write to `outputs/alignment`. The reference data linked below stay unchanged. These commands require the images in `data/samples` to reproduce all four fields. They use no SEM account or network connection after dependency installation.

| File | Contents |
| --- | --- |
| [comparison.csv](alignment/comparison.csv) | 60 paired trials. `main_*` denotes the provider baseline and `ours_*` denotes the experimental controller. |
| [roi.csv](alignment/roi.csv) | 15 starts with three manually selected views of the same resist pattern. |
| [alignment_trials.csv](alignment/alignment_trials.csv) | 120 trials of our controller with stigmator correction switched off and on. |
| [focus_metrics.csv](alignment/focus_metrics.csv) | 120 five-position sweeps with zero imposed astigmatism. |

## Comparison with the provider baseline

We compared [ColumnCalibrator.align_column](../src/sem_defect_hunt/provider_baseline.py) at revision `9c8d839` (frozen copy) with [optimize_sem](../src/sem_defect_hunt/image_control.py). The provider's [separate alignment example](https://github.com/daguiam/semtwin-hackathon/blob/312fc7edfb21b2cc2cda5d28559620b34bf6c2ba/examples/05_align_column.py) also uses directional edges. We reviewed that example separately and did not benchmark it.

| Median across 60 paired starts | Provider | Experimental |
| --- | ---: | ---: |
| Frames | 31.5 | 11 |
| Absolute focus error (µm) | 5.15 | 12.52 |
| Stigmator error (control units) | 0.0483 | 0.0378 |

The two methods received the same starting settings, specimen, noise seed, resolution and dwell. Each used its default search budget. The experimental controller used fewer frames in all 60 pairs. The baseline had lower focus error in 43 pairs. Stigmator error favored the experimental controller in 31 pairs. These offline frame counts do not establish a time saving or a score change in the live competition.

### Selecting an alignment region

![Directional information in two regions of the resist pattern](alignment/SEM_Directional_Detail.png)

We chose two 64 × 64 regions by eye on one 256 × 192 image. Both use columns 79–142, with rows 36–99 for straight lines and 107–170 for rounded ends (zero-based, inclusive). Median focus error was 44.60 µm across the full field, 46.84 µm on straight lines and 2.71 µm at the rounded ends. This pilot used the experimental controller only. Automatic selection on new patterns remains untested.

## Controller interface

Import the function from `sem_defect_hunt.image_control` with the project’s src folder on the Python path. The example in `scripts/demo_alignment.py` uses an in-memory simulated field.

```python
from sem_defect_hunt.image_control import Frame, Settings, optimize_sem

# capture is a caller-supplied function taking Settings and returning Frame.
start = Settings(focus_m=0.01008, brightness=-35, contrast=72, stig_x=0.14, stig_y=-0.13)
result = optimize_sem(capture, start, max_frames=13, correct_stig=True)
print(result.status, result.stigmation, result.frames_used)
image = result.frame.image
measured_settings = result.frame.actual
```

- The caller must pass current settings in meters and native control units. Supply an acquisition function that applies only the requested changes, waits for a complete frame and returns `Frame(index, actual, image)` with confirmed readbacks and a strictly increasing frame index. Do not fabricate an index for a stale image.
- Use the same field, detector, gain during optical sweeps, magnification, dwell, orientation and array geometry. Crop away the viewer overlays and scale bar before passing the fixed region. Use uint8 or uint16 without per-frame histogram stretching. Repeated indices, changed image dimensions or mismatched settings cause an immediate exception. On error the controller should hold and read the state. Recovery after an exception is the caller's responsibility.
- `ready` means the optical search and stigmator checks completed. `focus_only` means the stigmators were skipped. When directions are insufficient, request a field with edges in two directions before attempting astigmatism correction. Any status beginning with `hold_` asks the controller to pause. Inspect the reason and trace before continuing.
- The frame cap counts calls to capture, including the first image and verification. It cannot determine server action counts, remaining time or dose. The caller must enforce those limits before each action. The module uses no challenge client. A live adapter still needs readback and timing validation in an unscored sandbox.

## Why these decisions

1. **Exposure** — Use the median, 1st and 99th percentiles and clipping near either intensity limit. Allow two feedback adjustments with headroom for sharper edges. Stop on a blank frame. Keep exposure fixed for subsequent comparisons.
2. **Quality** — Smooth at σ = 1 pixel, then compute normalized Sobel energy (Tenengrad). When edges span both directions, use twice the geometric mean of the gradient tensor eigenvalues to reward sharpness in both. The FFT diagnostic reports the power at 0.10–0.35 cycles/pixel divided by that at 0.02–0.35, using a Hann window. Flat regions, clipping and noise can distort these measures.
3. **Focus** — Use five positions including the starting focus at 150 µm intervals by default. If a peak falls at a boundary, extend by one step if possible. For an interior peak, fit reciprocal sharpness locally and verify the new point. Require a 1.5% improvement to keep a refinement. Adjust the step size to the field and magnification in future calibration.
4. **Astigmatism** — Probe X and Y separately at ±0.15 control units. A combined correction needs more than 4% improvement over the focused reference on a fresh frame. Restore and verify the reference if a proposed change fails. Skip this step for nearly parallel edges or a low frame budget. These thresholds are provisional.

## Offline evaluation

Each of four fields used the same 15 starting conditions (seeds 501–515) paired with stigmator correction off and on. Three fields came from the team's CPU, MEMS and resist PNGs and one was generated. All optical errors, noise and control responses were simulated. These seeds were separate from development, although the underlying images were reused. There is no ground truth for native blur in the PNGs.

| Measure across 60 starting cases | Initial | Focus and exposure | With stigmator checks |
| --- | ---: | ---: | ---: |
| Within exposure criteria | 32/60 | 60/60 | 60/60 |
| Median absolute focus error, µm | 111.0 | 12.5 | 12.5 |
| Median stigmator error in control units | 0.156 | 0.156 | 0.038 |
| Median frames | — | 8 | 11 |
| Maximum frames | — | 9 | 13 |

The known focal plane was 9.900 mm. Stigmator error is the Euclidean norm of the two simulated offsets from zero. The 60 runs with checks enabled produced 33 accepted corrections, 5 rollbacks, 6 cases with no useful gain and 16 focus-only results. Of the latter, 15 lacked directional detail and one had too few remaining frames. The resist field had a median focus error of 44.6 µm. In one resist run, error increased from 22.7 to 68.8 µm. Passing the internal quality checks does not prove accurate focus.

In a separate comparison with zero imposed astigmatism, a known peak on a five-point grid and two noise levels, both ordinary smoothed Tenengrad and the FFT fraction picked the correct plane on 120/120 sweeps. The direction-balanced score did so on 116/120. On the original CPU PNG pair, smoothed Tenengrad rose 3.64-fold with alignment, while this FFT fraction fell from 0.237 to 0.160. Those images also have different clipping. Keep FFT as a diagnostic until matched sandbox sweeps discriminate between the metrics.

Next test the control response and stigmator step size on one textured sandbox field and one parallel pattern. Compare predicted and acquired readbacks before trusting any live measurement. Save all results locally.
