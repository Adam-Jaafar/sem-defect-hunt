# SEM Agent V6

V6 operates the public Virtual SEM. The live entry point only opens a new, unscored sandbox. It has no start-challenge, reveal, answer or submission action. A sandbox result is a local candidate. The service returns no defect label or score. The separate offline evaluator configures the unmodified twin's own built-in flaws. Its simulator references stay outside the search policy.

## Inspect an existing run

Open SEM_Agent_V6_Viewer.html in a web browser. Select the final or initial run, select a task and step through the detector frames. The U-Net heat map ranks generic anomalies. Geometry checks decide whether to return an estimate. A scan marked reused took no additional exposure. The blind view shows the reference only in the saved replay. The guided comparison starts with a field containing the target and does not include search.

## Installation

Use Python 3.10 or later. From the package root run the following.

```bash
python -m pip install -e '.[v6,dev,standalone]'
python -m pytest -q tests
```

The tested persistent transport uses libcurl 7.85 or newer and the C compiler. Build it locally inside an editable checkout. Use --http-client for the standard Python TLS client where available.

```bash
cc -O2 -fPIC -shared src/sem_defect_hunt/v5/persistent.c -lcurl -o src/sem_defect_hunt/v5/_persistent.so
```

## Unscored operation

Supply SEMTWIN_KEY via the process environment. Credentials are never command-line arguments or report fields. Use fresh output directories. These reproduce the settings of the two online runs.

```bash
python -m sem_defect_hunt.v6 --sandbox --out final_run --regions 3 --no-stig
python -m sem_defect_hunt.v6 --sandbox --out initial_run --initial --rl --regions 3
```

Default acquisition is 5.5 kV, spot 3, ETD, contrast 28 and brightness −6. Surveys are 512 × 384 at 1.5 µs and details 1024 × 768 at 5 µs. Logged detector PNGs use the high byte of the native 16-bit value. The policy selects an edge-rich field, probes three focus settings and optionally probes two values on each stigmator axis. The run labelled final skips those four probes per specimen to reduce acquisition time. The camera must settle and complete a fresh sweep. A failed freshness check after one repeat rejects the field. The HTTP trace lists operations, statuses and times. It omits keys and session identifiers.

The local planner uses trained U-Net or JEPA maps, a five-class neighborhood model, spatial history, physical-size checks, an optional Q policy and a bounded set of candidate regions. The Q policy can suggest a visit. Only the specialists can accept a defect. The basic policy is guided search. With --claude and a separately configured ANTHROPIC_API_KEY, the optional V5 numerical ranker may reorder the initial shortlist. It cannot control the microscope. It was disabled in these runs.

The initial module is agent.py. The final policy in refined.py adds isolated survey spots, square contact-pad and local patch proposals, a transverse track profile, paired texture windows at four patch edges, and first-order tilt compensation from the estimated working height. It does not read the hidden flaw anchor. Taper requires independently resolved opposing edges, competing matches excluded and at least three consistent wall fits. A focus-derived working height is approximate. Tilt registration may fail. Caps alone are insufficient.

## Training and evaluation

No artificial defect pixels were generated for these experiments. The fixed V5 U-Net and JEPA weights came from the earlier native Reveal collection. They were not retrained on the new test data. The additional training jobs use an existing set of reviewed sandbox crops and existing 500-target Reveal archive. Those original inputs are separate prior deliverables. Both trained V6 models are shipped under weights. The context model recognizes neighborhoods and cannot certify defects. The reinforcement learner trains on local frame replay. Study the four-view stress test before using it.

```bash
python -m sem_defect_hunt.v6.train_context --data v3/survey/out --out context_reproduction
python -m sem_defect_hunt.v6.train_rl --data v3/reveal --out rl_reproduction
```

For the optional standalone tests use the official public HTML and corresponding Three.js asset accepted by v5.standalone. Both are pinned by hash and excluded from distribution. Use an installed Chromium binary or the Playwright browser. Replace the example paths appropriately. The browser run is offline.

```bash
python -m sem_defect_hunt.v6.blind v3/hunt_ui --browser /path/to/chromium --out blind_initial --summary blind_initial.csv
python -m sem_defect_hunt.v6.blind v3/hunt_ui --browser /path/to/chromium --out blind_final --summary blind_final.csv --refined
python -m sem_defect_hunt.v6.audit --native v6/positives --release v3/hunt_ui/release --out initial_audit
python -m sem_defect_hunt.v6.audit --native v6/confirmation --release v3/hunt_ui/release --out final_audit --refined
```

The earlier 300-image development archive is required only for archive-specific audits and tests. Both the new guided field sets and their reference labels are included in the evidence package. The first 18 fields informed revisions and must not be pooled as independent final tests. The 27-case confirmation used disjoint seeds. The separate blind runs have different seeds, one per task and version, so their differences are descriptive. Native test particles use SOI MEMS and photonics specimens. The remote sandbox uses MEMS for both particle tasks. The offline evaluator initializes the source and lens, then the controller performs its own focus search. This does not test recovery from every form of misalignment.

All tolerances are local. Particle centers must be within one quarter diameter and diameter error within 5%. The location limits are 2 µm for pad cracks, 1 µm for open tracks, 0.5 µm for shorts, and 0.25 µm for gap particles. Square centers must be within 10% of the side length. Film side error must be at most 3%. Absolute taper error must be at most 0.02 rad. Wrong answers and abstentions both count as misses. The location convention is a zero-based pixel center. The stage command to center a target has the opposite sign to the target offset.

## Additional coverage check

The exploratory two-panel diagnostic revisits the final nine offline specimens. Starting with a prealigned column, it orders the two fields by the sign of the randomized Y pose. The fields span 1270 µm each and are centered at (0, ±150 µm). Their union covers the reachable ±600 µm square at the nominal working plane. It follows one ranked region. Differences from the main test also include alignment and acquisition budget. The result is not an independent confirmation.

```bash
python -m sem_defect_hunt.v6.blind v3/hunt_ui --browser /path/to/chromium --out panels --summary panels.csv --panels
```

The image viewer does not call a server. Use the archived folders to regenerate it. The inputs for raw PNG review are detector intensities. The heat-map PNGs are prediction maps and are named separately.

## Reviewing an alignment frame

The optional --reuse-alignment flag checks only the selected, untilted probe from the current specimen. It requires a 95–155 µm field and at most 0.3 µm per pixel. The same physical checks for missing pillars and film still apply. It is disabled by default. It was tested by replay after the experiment. Neither historical scores nor timing totals credit those retrospective detections.
