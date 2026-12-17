# Practice Solve Note — `try-hunt-patch-etched` (*Missing pillars*)

- **Task:** `try-hunt-patch-etched` (`metalens`, `locate` — find centre of etched square where both film and pillars are missing, within `3 µm`)
- **Verified outcome (`feat/center-out-pipeline` / `0a81f7d`):** `correct=True`, `status="solved"` on two consecutive fresh randomized seeds (`sim_t=16.4 s`, `wall=16.03 s`, final stage `(+28.54, -49.23) µm`).

## Settings & Frame Budget

- **Total Stage 2 tiles scanned:** `tiles_scanned=2` (`120x` full-chip overview -> `250x` centered metalens array).
- **Total acquisitions (~5–6 frames):** Stage 0 geometry reset (`1` settle frame) -> `120x` overview (`512x384`, `1.0 µs`) -> `250x` coarse (`1024x768`, `1.5 µs`) -> `630x` mid (`1024x768`, `1.5 µs`) -> `900x` verify (`1024x768`, `1.5 µs`, plus re-center step if delta `> 4 µm`). Blind Stage 1 pre-alignment is skipped on live sessions since Stage 0 anchors `focus = stage.wd` (`0.009784148891 m` in the logged solve) and zeros `stigX=stigY=0`, `bsX=bsY=0`, `srot=rot=tilt=0`.
- **Beam/Detector:** `detector="etd"`, `hv=7500 V`, `fastMove=False`.

## Key Simulator Findings (Reusable Across Column & Search Modules)

1. **Stale raster frame lag after `set()` (`session_utils.py`):**
   Calling `acquire()` immediately after changing `stageX`, `stageY`, `mag`, or scan controls returns the previous raster buffer (1-frame lag). Flushing at least two full frame times (`dt = min(60.0, 2.0 * frameTime + 0.35)` via `wait(dt)` + `image()`) guarantees a synchronized frame.
2. **`fastMove=True` resolution lock (`center_out_agent.py`):**
   Leaving `fastMove=True` keeps `512x384` captures downsampled in `128x96` (`8x8` block) mode across stage moves. Explicitly setting `fastMove=False` during Stage 0 geometry setup restores crisp `512x384` and `1024x768` images.
3. **Low-dwell speckle at mid/high magnification:**
   Scanning Stage 4 (`630x`) at `512x384` and `0.5 µs` dwell produced heavy Poisson noise (`std ~15.7k` on 16-bit), fragmenting smooth-patch segmentation. Using `1024x768` at `1.5 µs` dwell (`~1.2 s` sim time) yielded clean segmentations.
4. **Dark-void vs. local-variance detection (`detection_void.py`):**
   When both film and pillars are etched away, the bare-Si square is `~20–26%` darker than surrounding pillars (`_detect_dark_void_patch`), whereas small-window local variance (`win=17`) fragments on pillar shot noise at `630x–900x`. Masking dark interior regions strictly inside the filled metalens pillar mask (and rejecting `>= 2`-edge outer-substrate corners) keeps tracking locked onto the target square.
