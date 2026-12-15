# Universal SEM Defect Hunt Agent — Prototype

Prototype codebase, quantitative SEM CV benchmarks, and pitch materials for **ML for Microscopy Hackathon 3 (Topic 3.2: Universal SEM Defect Hunt Agent)**.

- **Challenge portal:** https://virtual-sem-hackathon.bracara-photonics.com/guide?competition=sem-defect-hunt
- **API & OpenAPI reference:** https://virtual-sem-hackathon.bracara-photonics.com/docs
- **Digital twin client:** `daguiam/semtwin-hackathon` (`Client`, `semtwin.gym.TwinEnv`, `semtwin-mcp`)

---

## Offline alignment experiment

[Methods and results (PDF)](docs/alignment/SEM32_Methods_and_Results.pdf) · [Run the experiment and inspect the data](docs/mengkun_alignment.md)

On 60 paired, simulated starts, the experimental controller used a median of 11 frames versus 31.5 for the provider baseline. Median absolute focus error was 12.52 µm versus 5.15 µm. The experiment runs independently of the four-stage agent and leaves its default behavior unchanged.

## Architecture (4-Stage Autonomous Pipeline)

Because scored competition runs disable built-in column automation (`autoFocus`, `autoStig`, `autoContrast`, `autoBrightness`, `autoCB`, `autoLens`, `autoStigCentre`, `autoSource` return `422 unknown_action`), this prototype implements physics-grounded replacements alongside hierarchical defect search:

1. **Stage 1 — Column Alignment & Calibration (`src/sem_defect_hunt/alignment.py`)**
   - Percentile (`p1–p99`) contrast/brightness stretching to eliminate clipping.
   - Golden-Section focus search maximizing **Tenengrad + mid/high-band 2D FFT sharpness** (immune to shot noise that fools raw Laplacian variance), guarded by `WD >= 3.05 mm` to avoid `-50 pt` touch alarms (`< 3.00 mm`).
   - Sequential Golden-Section optimization along `stigX` and `stigY` followed by fine focus.
2. **Stage 2 — Coarse Low-Dwell Exploration (`src/sem_defect_hunt/explorer.py`)**
   - Outward spiral tiling over the `±600 µm` stage using fast `256×192` / `128×96` frames (`0.5–1.0 µs` dwell) to preserve score under `exp(-t / 300 s)`.
3. **Stage 3 — Task-Guided Defect Detection (`src/sem_defect_hunt/detector.py`)**
   - Selects `etd` (topography/bridges/cantilevers) vs. `bse` (high-Z particles) from the task brief.
   - Auto-detects periodic structures via 1D autocorrelation and flags symmetry-breaking defects via periodic shift residuals; falls back to local background residuals on non-periodic regions.
4. **Stage 4 — Zoom, Stage Centering & Safe Submission (`src/sem_defect_hunt/kinematics.py`, `agent.py`)**
   - Uses exact simulator kinematics (`hfw = 0.127 / mag`, `ΔstageX = -(u - 512) · pixel`, `ΔstageY = -(v - 384) · pixel`) to center the target, verify `≥ 15 px` span at high magnification, and submit once.

---

## Verified Quantitative Results on Real Simulator Samples

Measured directly on `1024×768` PNG captures in `data/samples/`:

| Sample | Finding |
|---|---|
| `cpu_misaligned.png` vs. `cpu_aligned.png` (`10.0 kx`) | Raw Laplacian variance stayed flat (`397.8 → 362.2` due to shot noise), whereas **Tenengrad jumped `2.56×`** (`1173.8 → 3007.7`), **HF-FFT fraction jumped `3.98×`** (`1.90% → 7.57%`), and `45°` grain-edge FFT power jumped **`19.5×`**. |
| `mems_smiley_etd.png` vs. `mems_smiley_bsd.png` (`25.0 kx`, `30 µs`) | `ETD` achieved lower Si background noise (`σ = 0.38`, `SNR = 535`) vs. `BSD` (`σ = 2.22`, `SNR = 87`), motivating fast `ETD` search + `BSD` Z-contrast verification. |
| `resist_bridge.png` (`20.0 kx`, `HFW = 6.35 µm`) | Autocorrelation recovered `160 px` (`0.992 µm`) grating pitch; periodic shift residual localized the resist break at `(u = 443, v = 557)` with **`19.4×` peak-to-median SNR** (`ΔstageX = +0.43 µm, ΔstageY = -1.07 µm`). |

---

## Quickstart (Offline Verification & Tests)

```bash
python -m pip install -r requirements.txt
set PYTHONPATH=src
python -m unittest discover -s tests -v
python scripts/run_offline_poc.py
```

### Live Hackathon Server Usage (Once `git` & Team `X-API-Key` Are Ready)

```bash
pip install "semtwin[mcp,gym] @ git+https://github.com/daguiam/semtwin-hackathon"
```

```python
from semtwin import Client
from sem_defect_hunt import DefectHuntAgent

client = Client("https://virtual-sem-hackathon.bracara-photonics.com", "<YOUR_API_KEY>")
session = client.session("mems", seed=7)  # or client.start("<challenge_id>")
agent = DefectHuntAgent()
result = agent.run_locate_task(session, brief="Find the hidden particle defect")
print(result)
```

---

## Repository Layout

- `src/sem_defect_hunt/` — Modular Python prototype (`kinematics`, `metrics`, `alignment`, `explorer`, `detector`, `agent`)
- `data/samples/` — `1024×768` PNG captures from the Bracara Photonics Virtual SEM across MEMS, CPU, and Photoresist
- `scripts/run_offline_poc.py` — Reproduces all image-quality and anomaly-localization metrics offline
- `tests/` — Unit and end-to-end synthetic physics tests (`unittest` / `pytest`)
- `docs/` — Topic pitch deck (`SEM_Defect_Hunt_Pitch.pptx`), `slide_previews/`, and quantitative `figures/`
