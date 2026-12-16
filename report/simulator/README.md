# The Virtual SEM simulator: what it can do

The hackathon's Virtual SEM is not a picture generator with a few sliders. It is a full digital twin of a
field-emission SEM operating session: vacuum system, gun, column alignments, a five-axis stage in a 3D
chamber, four detectors, scan engine, sample preparation (sputter coating) and twelve procedural,
to-scale specimens with seeded misalignments, charging and noise. The same instrument is exposed three
ways:

| Surface | What it is | How we used it |
|---|---|---|
| Standalone web UI (`/`) | The whole simulator running in the browser; no login | Screenshots in this report |
| Remote viewer (`/?remote`) | The same UI attached to a server session (needs the team key, typed into the page only) | Not used |
| REST API (sandbox and challenges) | 45 controls, 22 actions, 29 read-outs, 16-bit 1024 x 768 frames | All live alignment experiments (sandbox only) |

Versions: the standalone page reports v1.14.0; the sandbox server reports 1.15.0.

## 1. Screenshot tour of every function

Each screenshot is the whole browser window, as an operator sees it. The right-hand control panel was
scrolled with overlap, so every section appears at least once with its name legible. Drop-down lists are
shown expanded (headless Chrome cannot draw an opened native list), so every option name is visible too.
Icon-only buttons are named in the table in section 2.

### Start-up

![Welcome](screenshots/01_welcome.jpg)

*Welcome screen with a live SEM preview, "Play on this server" / "another server…" (competition mode)
and Close.*

### Beam Control page (three overlapping screens)

![Beam Control 1](screenshots/02_beam_control_1.jpg)

*Screen 1. Vacuum (Vent, Unload sample, Clear sample history, High / Low Vacuum, Chamber Pressure,
Sputter coating: None / Au 10 nm / Pt 5 nm / Carbon 20 nm), Column (Beam On, Spot with probe size,
current and electrons per pixel, High Voltage with interaction range), Magnification (HFW, pixel size),
Beam (Focus WD, Focus fine, Auto focus, objective-lens current, depth of field), Status.*

![Beam Control 2](screenshots/02_beam_control_2.jpg)

*Screen 2. Stigmator and Beam Shift 2D boxes with numeric fields, Show beam-spot viewer, Wobble, TV scan,
Auto stigmator, Zero stigmator, Beam shift reset, Scan rotation, Beam deceleration (Stage Bias, Beam
deceleration On, landing energy), Detectors (Contrast, Brightness, Auto contrast, Auto brightness, ABC).*

![Beam Control 3](screenshots/02_beam_control_3.jpg)

*Screen 3. Scan & capture: Dwell time, Reduced area, Reduced area size, Data bar label, Fast TV scan
while stage moves, Scan resolution (1024 x 768 down to 16 x 12), TV scan (low resolution), TV scan
resolution, Freeze, Photo (slow scan), Save PNG.*

### Navigation, Detectors and Alignments pages

![Navigation](screenshots/03_navigation.jpg)

*Navigation (panel widened so the full specimen descriptions fit): stage X, Y, Z / WD, rotation and tilt,
the touch-alarm Z limit, Home stage, the 12-specimen library and the random seed with "New".*

![Detectors](screenshots/04_detectors.jpg)

*Detectors: ETD (Everhart-Thornley SE), In-lens SE, BSD (Z contrast), LVD (low-vacuum gaseous SE);
display colour map (neutral grey or P31 green phosphor); notes.*

![Final lens alignment](screenshots/05_alignments_1.jpg)

*Alignments, Final Lens Alignment: Lens Align 2D box, Lens Modulator (wobble), Amplitude, Auto, and a
live read-out of the wobble image swing in pixels.*

![Stigmator alignment](screenshots/05_alignments_2.jpg)

*Alignments, Stigmator Alignment: Stigmator Center X / Y box, Modulator X, Modulator Y, Auto, and the
image shift per modulation.*

![Source alignment](screenshots/05_alignments_3.jpg)

*Alignments, Source Tilt and Shift: Source Tilt and Source Shift boxes, Crossover, Modulator, the
transmitted-current meter, Auto and Misalign (practice).*

### SEM monitor tools and help

![Hotkeys](screenshots/06_hotkeys.jpg)

*Monitor toolbar (Home, Reduced, Draw area, Freeze, Defect hunt, maximise, full screen, float, show / hide
panel) and the Hotkeys overlay (16 bindings).*

![Reduced area and spot viewer](screenshots/07_reduced_area_spot_viewer.jpg)

*Reduced-area scan on the monitor (only the box refreshes) and the beam-spot viewer showing the probe
shape, size and astigmatism.*

![Help pop-up](screenshots/08_help_popup.jpg)

*Every section has a "?" pop-up with a short explanation and a link into the full guide.*

![Defect hunt](screenshots/09_defect_hunt.jpg)

![Defect hunt panel](screenshots/10_defect_hunt_panel.jpg)

*Built-in Defect hunt: up to three seeded defects per specimen. Only the symptom is given (here a hidden
1 µm gold smiley). The panel has Identify [I], Hint and Reveal.*

![Guide](screenshots/11_guide.jpg)

*User guide: 30 topics, from how an SEM makes an image to charging, artifacts and the model's limitations.*

![SOP](screenshots/12_sop.jpg)

*Standard operating procedure with embedded screenshots and a "Start interactive walkthrough" button.*

![About](screenshots/13_about.jpg)

![Tutorial menu](screenshots/14_tutorial.jpg)

![Tutorial step](screenshots/14b_tutorial_step.jpg)

*Tutorials: "Operate the SEM" (a 26-step walkthrough that highlights each control) and "Play on a
competition server".*

### Chamber, sample preparation and layout

![Chamber sample view](screenshots/15_chamber_sample_view.jpg)

*3D chamber, Sample camera: the 12.7 mm stub carrying the 1.3 mm specimen under the pole piece, drawn to
scale, with the beam.*

![Vented, coating](screenshots/16_vented_coating.jpg)

*After Vent: the beam is forced off, the chamber is at 760 Torr, and the sputter-coating selector becomes
active (the Vent button now reads Pump).*

![Floating windows](screenshots/17_floating_windows.jpg)

![Dark theme](screenshots/18_dark_theme.jpg)

*Free-floating window layout and the dark theme.*

## 2. Complete function inventory, UI and API side by side

API keys are the names used by the REST interface (`outputs/sandbox/probe/schema.json`, captured from the
sandbox). "UI only" marks functions that exist only in the browser.

| UI section | UI function | API key / action | Range or options |
|---|---|---|---|
| Vacuum | Vent / Pump | `vent`, `pump` | about 3 s to vent, about 7 s to pump (measured) |
| Vacuum | Load / Unload sample | `load`, `unload` | vented only |
| Vacuum | Clear sample history | `clearHistory` | forgets contamination and charging from earlier scans |
| Vacuum | High / Low Vacuum, Chamber Pressure | `lowVac`, `pres` | 10.7 to 200 Pa |
| Vacuum | Sputter coating | `coat` | none, au, pt, c (vented only) |
| Column | Beam On / Off | `beamOn`, `beamOff` | |
| Column | Spot | `spot` | 1 to 10; probe current x1.75 per step (measured) |
| Column | High Voltage | `hv` | 1 to 30 kV |
| Magnification | Magnification | `mag` | 100 to 500,000 x (HFW = 127 mm / mag) |
| Beam | Focus WD, Focus fine | `focus` | 1.5 to 40 mm (fine jog: UI only) |
| Beam | Auto focus | `autoFocus` | |
| Beam | Stigmator X / Y | `stigX`, `stigY` | -1 to 1 |
| Beam | Auto stigmator, Zero stigmator | `autoStig`, `zeroStig` | |
| Beam | Beam Shift X / Y, Beam shift reset | `bsX`, `bsY`, `beamShiftReset` | ±25 µm |
| Beam | Wobble, TV scan (during wobble) | `wobble`, `wobbleTV` | |
| Beam | Show beam-spot viewer | UI only | |
| Scan rotation | Rotation | `srot` | ±180° |
| Beam deceleration | Stage Bias, Beam deceleration On | `bias`, `bdOn` | 0 to 4000 V |
| Detectors (Beam page) | Contrast, Brightness | `contrast`, `brightness` | 0 to 100 %, -50 to 50 % |
| Detectors (Beam page) | Auto contrast, Auto brightness, ABC | `autoContrast`, `autoBrightness`, `autoCB` | |
| Scan & capture | Dwell time | `dwell` | 0.1 to 10 µs |
| Scan & capture | Reduced area, size | `reduced`, `rsize` | 10 to 60 % |
| Scan & capture | Fast TV scan while stage moves | `fastMove` | |
| Scan & capture | Scan resolution, TV scan, TV resolution | `res`, `tvScan`, `tvres` | 1024 x 768 to 16 x 12 |
| Scan & capture | Freeze / resume | `freeze`, `resume` | |
| Scan & capture | Photo (slow scan) | `photo` | 1024 x 768 at 30 µs, about 3.5 s |
| Scan & capture | Data bar label, Save PNG | UI only | |
| Navigation | Stage X, Y | `stageX`, `stageY` | ±0.6 mm |
| Navigation | Z / WD, rotation, tilt | `wd`, `rot`, `tilt` | 3 to 30 mm, 0 to 360°, 0 to 45° |
| Navigation | Home stage | `home` | |
| Navigation | Specimen, Random seed | `specimen`, `seed` | 12 specimens, 1 to 999,999 |
| Detectors page | Detector | `detector` | etd, inlens, bse, lvd |
| Detectors page | Display colour map | UI only | grey, P31 phosphor |
| Alignments | Lens Align X / Y, Lens Modulator, Amplitude, Auto | `apX`, `apY`, `wobble`, `wamp`, `autoLens` | -1 to 1; 0.2 to 4 |
| Alignments | Stigmator Center X / Y, Modulator X / Y, Auto | `scX`, `scY`, `smodX`, `smodY`, `autoStigCentre` | -1 to 1 |
| Alignments | Source Tilt X / Y, Source Shift X / Y | `gtX`, `gtY`, `gsX`, `gsY` | -1 to 1 |
| Alignments | Crossover, Modulator, Auto, Misalign (practice) | `xover`, `autoSource`, `misalign` | |
| Monitor toolbar | Home, Reduced, Freeze | `home`, `reduced`, `freeze` | |
| Monitor toolbar | Draw area (draw the reduced-area box) | UI only | |
| Monitor toolbar | ◎ Defect hunt: Identify [I], Hint, Reveal | UI only (challenges have their own API) | |
| Monitor toolbar | ⤢ maximise, ⛶ full screen, ⧉ floating windows, ☰ show / hide panel | UI only | |
| Chamber | Overview, Sample camera, ⤢, ⛶ | UI only | |
| Panel header | ⇕ collapse / expand all, ▶ Tutorial, ⇄ Play on this server, another server…, SOP, ? Guide | UI only | |
| Footer | ◐ light / dark theme, About | UI only | |
| Hotkeys | Drag (stage), Wheel (mag), W/S focus, A/D and Q/E stigmator, R/F rotation, T/G tilt, ↑/↓ Z, X reduced, P freeze, I identify, V wobble, Home, Space photo, Shift fine, Esc release | UI only | |

Read-outs available through the API (29): `beam`, `beamLevel`, `charging`, `coat`, `detector`, `dwell`,
`emission`, `focus`, `frameTime`, `gunTransmission`, `hfw`, `hv`, `landing`, `lowVac`, `mag`, `message`,
`panel`, `pixel`, `pressure`, `probeCurrent`, `sampleLoaded`, `scan`, `spot`, `stage`, `t`,
`touchAlarm`, `vacuum`, `wdMin`, `xover`. In the UI they appear in the Status block, the data bar under
the image (HV, WD, MAG, HFW, SPOT, DWELL, DET, TILT, ROT) and the grey meta lines under each control.

## 3. Physics that makes it a real test bench

From the simulator's About page and guide (quoted in substance), and confirmed by our sandbox
measurements where marked:

- **Image formation.** The image is computed live from procedural, to-scale specimens. It uses a secant-law
  SE yield, atomic-number weighting for BSE, a detector direction term, edge brightening and occlusion
  shadowing. Blur is an elliptical Gaussian from geometric defocus plus the probe size. Noise is Poisson
  shot noise plus a detector bandwidth model.
- **Focus and depth of field.** Depth of field scales with magnification. *Measured:* at 10,000x the focus
  curve FWHM is 20 to 80 µm; at 2000x it is about 220 µm (mems).
- **Astigmatism is seeded per specimen and seed.** Seed 11's optimum is near (-0.23, -0.28). *Measured:*
  ±0.3 stigmator detuning cuts the cpu sharpness score by 86 %.
- **Hidden column misalignments.** Objective aperture, stigmator centre and gun tilt / shift are set by
  the seed. Each has its own symptom: image swing on wobble, image shift when stigmating, low transmitted
  current. *Measured:* on the photonic IC (pic) the image moves when focus changes, which is the
  aperture-misalignment symptom.
- **Charging and drift.** It is dose-driven: it grows with probe current, dwell and magnification. It
  washes out insulators, bends lines, adds streaks and drifts the field. *Measured:* insect charges from
  2000x; cpu (oxide) reports charging at 2000x and 10,000x; the sharpness at identical settings fell 25 %
  in 5 minutes.
- **Charging remedies behave as on a real SEM.**
  - *Measured:* 15 kV to 2 kV, or 5 kV with spot 2, or low vacuum at 60 Pa, each stops insect charging.
  - *Measured:* vent, Au coat, pump and beam on takes 10.5 s of simulated time in 4 API writes. It
    removes charging, and focus moves only 0.3 µm.
  - *Measured:* lowering the spot from 3 to 1 cuts the probe current from 4.6 pA to 1.5 pA (x1.75 per
    step).
- **Scan engine realism.**
  - *Measured:* reduced-area frame time scales as rsize², so 10 % at 1024 x 768 takes 0.04 s.
  - Stale rows: after a change, the old image stays below the scan line until it is rescanned.
    *Measured:* the first frame after a magnification or scan change is a mixed frame (median about 10 %
    off, score inflated by up to 76 %), so our live adapter waits one extra frame.
- **Interaction volume and landing energy.** The HV sets the range, shown in the UI as about 2.92 µm in Si
  at 15 kV. The edge width and halo depend on kV; beam deceleration lowers the landing energy.
- **Vacuum and sample-exchange procedure.** It has real interlocks: coating is allowed only while vented,
  venting forces the beam off, and loading is only possible when vented. The stage has a touch alarm
  (Z ≥ 3 mm).
- **Training scaffolding.** Built-in auto procedures (autoFocus, autoStig, autoCB, autoLens,
  autoStigCentre, autoSource) give a reference to benchmark our own controllers against. Defect hunt,
  SOP, a 26-step tutorial and a 30-topic guide make it usable without an instructor.

The authors' own limitation statement: it is an educational simulation, not a Monte-Carlo electron
transport code. The physics is empirical and not calibrated to a specific instrument.

## 4. Why this mattered for our work

Because the simulator reproduces the failure modes of a real column, we could develop and validate
alignment controllers against effects that do not exist in a synthetic test image:
- stale frames after a change;
- dose-dependent charging;
- seeded astigmatism;
- aperture misalignment;
- detector noise spikes;
- exposure clipping.

We did all of this in the sandbox, without touching any scored challenge. See
[../alignment/sandbox/README.md](../alignment/sandbox/README.md) for the validation report and the
specimen atlas.

## Reproducing the screenshots

```
python scripts/simulator_ui_screenshots.py --out report/simulator/screenshots
```

The script drives the locally installed Chrome over the DevTools protocol (`scripts/cdp_browser.py`; only
the already-installed `websockets` package). It opens the standalone page, which needs no login and no
API key, and clicks through the panels. Before capture it presses Auto focus and ABC so the live image is
sharp. `screenshots/ui_inventory.json` lists all 132 UI elements with their tooltips;
`screenshots/index.json` holds the captions.
