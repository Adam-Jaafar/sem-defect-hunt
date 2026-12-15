# Nine local searches with specimen maps

The final experiment starts with the four public sandbox specimens, seed 731. Only the controlled replay has a reference answer. A local pass requires the right field, an active detector, and the specified tolerance. Never submit answers, including practice answers.

## Reproduce the saved analysis offline

From a copy of the evidence archive, use Python 3.12 and the dependencies in requirements.txt. Set CODE to the absolute path to this directory in the checkout or to the code directory in the archive. Run the following in the data directory with captures, results, weights, checkpoints and logs. Use a working copy since rerunning produces new timing files.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$CODE/final_cases.py"
python "$CODE/final_replay.py"
python "$CODE/final_guide.py"
```

The viewer opens as a self-contained HTML file. Its numbered fields point to the original source images. X increases to the left, Y upward on a level stage. The survey to field conversion subtracts the pixel offset relative to (512, 384) multiplied by the measured pixel width. Each local field is centered at (47.5, 47.5) in its own 96 × 96 coordinates. Transposed track crops reverse the axes on return to the stage. Reported positions describe inserted targets on those images. They do not identify a challenge answer.

The runner reads the frozen detector and classical thresholds from results/cuts.csv. The optional results/visual.csv contains the two fields selected from blinded preview sheets by ChatGPT. Omit that file for model-only replay. The visual guide uses the same pretrained detail ensemble and threshold as Intent + SADL. Its saved order cannot reproduce the original visual selection latency.

For cases 1–8 one of four fields receives a simulated defect. The unmodified control shares resampling, blur and noise. The two particle cases use independent sets of crops. Case 9 uses synthetic 30° and 45° profiles without a stage match. The 61st ordered maximum of 64 earlier blank examples set each cutoff. Localization is in µm and percentage error is absolute relative error multiplied by 100. Model angles in the prediction CSV are radians. The annotated stage CSV and viewer convert these to degrees.

Each guide orders four previews, inspects its top two, and uses a second angle only on the winning taper field. The scripts time five randomized repetitions after warm-up, and one fresh Python process per method. Previews and zooms in this controlled test are arrays derived offline, so computation times exclude the server. A local score is not an official result.

## Optional unscored collection

Use a fresh working folder with weights, checkpoints and results/cuts.csv. Keep SEMTWIN_KEY in the environment and never paste keys into a report, script, shell history or commit. Each explicit command below uses the sandbox only. The client has no challenge or answer route.

```bash
python "$CODE/live_routes.py" --sandbox setup
python "$CODE/live_routes.py" --sandbox U
python "$CODE/live_routes.py" --sandbox J
```

Setup acquires reference images and records the early off-target lens views for reproducibility. The two optional live runs use the same sample seed, four preselected regions per task, and a persistent HTTPS client. Each model chooses where to zoom on unmodified fields. They share a survey within a run when the tasks use the same image. Server availability affects elapsed time. The release uses Python's HTTPSConnection. The recorded experiment used a reusable libcurl handle. The transport implementations can differ in latency. No client can recover the hidden score from a sandbox image.

Tests run without any service or operator key. From the benchmark directory run the following command.

```bash
python -m unittest test_benchmark test_revision test_final_replay test_live_routes
```
