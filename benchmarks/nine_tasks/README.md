# Nine SEM practice tasks

See [V3 results and reproduction steps](V3.md) for the nine-task comparison, the independent confirmation set, the frame viewer and optional unscored sandbox acquisition.

The original benchmark and the final replay run offline. An optional collector connects only to unscored sandbox sessions. See [the final comparison and field maps](FINAL.md) for replay, timing and acquisition instructions. It compares a task-specific classical baseline, U-Net, JEPA-pretrained U-Net and a two-view JEPA policy. The data source matters. An offline pass does not establish an official result.

## Run from source

Use Python 3.12 and the packages in requirements.txt. A compatible CPU build of PyTorch works. Run the following commands from this folder in a clean checkout. Each reproduction needs an unused work directory.

```sh
python -m pip install -r requirements.txt
python -m unittest test_benchmark -v
python reproduce.py --train
```

To evaluate saved weights and reproduce the private image review, create an empty working folder, copy the weights and captures directories from the associated data archive into it, and run the absolute path to reproduce.py with the --sandbox-crops option. The four underlying public specimen types are MEMS, SOI MEMS, ASIC and metalens. Exclude --sandbox-crops for a fully generated study. All outputs stay under the current directory. Keep new evaluation outputs separate from the supplied results and do not commit credentials, private captures or model weights.

## Design

- scenes.py renders eight families of 96 × 96 tiles. A search scene consists of four independent tiles and a 48 × 48 overview of each. One tile contains the designated target in positive scenes. Location and size share the same particle scenes. Units are µm with angular values in radians.
- Standard, stress and blank panels contain 120, 80 and 64 search scenes per family. The blank calibration panel has another 64 per family. Starting seed blocks are 810001, 820001, 830001 and 840001, with a 1000-seed offset per family. The self-supervised, training and development sets start at 100001, 200001 and 300001. The earlier pilot was discarded before the final evaluation.
- Training uses 2,048 unlabeled pairs and 3,584 supervised fields. Half of the supervised fields are negative. A masked joint-embedding predictive architecture learns to predict high-resolution teacher features from the low-resolution view over 1,200 updates. The frozen feature predictor feeds a supervised ranking head for 500 updates. A candidate action selects an overview tile to reimage at 2× linear sampling. This is one-step ranking over a fixed grid. It does not learn arbitrary stage, focus or tilt dynamics.
- The U-Nets use three downsamplings, skip connections and eight task heads. The loss combines focal and soft Dice terms. Seeds 17, 29 and 43 have matched data, decoder starts and 1,000 updates of batch size 12. The pretrained encoder starts from the same moving-average teacher. Map probabilities and the mean of each model's 18 strongest logits are averaged separately.
- Classical fields use broad compact brightness, pad dark ridges, signed row residuals, local brightness loss, suppressed texture or segmented side profiles. All use task knowledge and approximate scan alignment. The shared geometry readout uses radial rims, a square intensity profile or a half-width slope fitted to two tilted silhouettes. Development-set median correction ratios for diameter and side length are 0.9421 and 1.0246. Test tilts are 30° and 45°. The idealized training silhouettes at 45° and 60° span a different range. The sandbox limits tilt to 45°.
- infer.py caches every potential field. evaluate.py selects two or four tiles without reading the answers and chooses only from visited fields. JEPA first uses one. Raster 2 is a fixed two-tile order with the pretrained detector. U-Net guide and Pretrained guide rank resized overview tiles directly with the respective segmenter. No unvisited detail scores enter selection. A common overview and one detail scan per visited tile are charged. Taper adds one second-angle scan. Projected times use the measured frame duration of 1.36677 seconds per scan, excluding controls, download and alignment. latency.py measures separate warm CPU timings.
- Success requires a peak strictly above the task-specific 61st ordered negative maximum of 64, selection of the target tile, and error at or below the task tolerance. Relative error is absolute. Missing estimates fail. The constraints and tolerances are in scenes.py. The test models assume a levelled local field with the task already known. There is no simulation of a complete challenge or its focus and scoring checks.
- The optional transfer test inserts synthetic targets in seven families of crops from six real sandbox frames, reusing the metalens scan for two tasks. Each altered crop has a matched control. These are repeated backgrounds, not independent specimens. No inserted-target taper test is provided. route.py, retarget.py and fieldcheck.py reconstruct the sandbox suggestions and visible rim fits from supplied captures without making further requests.
- The CSV in results/trials.csv includes one row per method, task, seed and panel. Tile indices start at 1 with 0 for no target. The order column lists visited tiles. A pick is reported even if the alarm is suppressed. Coordinates start at zero in the chosen tile. For wrong tiles the location distance uses grid coordinates. Use correct_tile = 1 for local size or position error summaries. summary.csv reports conditional errors alongside coverage. paired.csv uses 4,000 within-family paired bootstrap resamples, with the two particle endpoints kept together. Task zero is the nine-task mean. seeds.csv records single-model runs. verify.py checks split isolation and the pass logic.

The visual notebook is built from review.py and review_template.html. It shows all test cases, including failed localizations and quiet controls. Export notes before closing the page.
