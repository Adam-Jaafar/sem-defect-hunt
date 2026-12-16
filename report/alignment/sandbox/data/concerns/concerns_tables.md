## Frame freshness (cpu, 10,000x, 256 x 192, 3 µs)

| Write | Old rows, 1st frame | Sharpness change, 1st frame vs settled | Median change, 1st frame vs settled |
|---|---:|---:|---:|
| none | 0.0 % | +0.9 % | -0.1 % |
| focus +50 um | 0.0 % | +0.7 % | -0.2 % |
| stigX +0.2 | 0.0 % | -1.3 % | +0.2 % |
| contrast +10 | 0.0 % | -0.7 % | -0.7 % |
| brightness +8 | 0.0 % | +0.6 % | -0.2 % |
| bsX +2 um | 0.0 % | +0.8 % | -0.0 % |
| stageX +2 um | 0.0 % | +0.6 % | +0.2 % |
| hv 15 -> 14 kV | 0.0 % | -1.4 % | +0.0 % |
| spot 3 -> 4 | 0.0 % | +0.3 % | +0.5 % |
| detector etd -> inlens | 2.6 % | -1.3 % | +2.1 % |
| mag 10,000 -> 12,000 | 0.0 % | +1.1 % | -0.5 % |
| res 256x192 -> 512x384 | 0.0 % | +0.2 % | -1.0 % |

## Drift at fixed settings

| Run | Frames | Time span (s) | Drift (nm/s) | Direction (deg) | Sharpness, last / first |
|---|---:|---:|---:|---:|---:|
| cpu 10000x (charging) | 30 | 11.6 | 111 | +29 | 0.97 |
| cpu 10000x after clearHistory | 10 | 3.6 | 96 | +28 | 0.86 |
| insect 2000x (charging) | 15 | 5.6 | 282 | +29 | 0.67 |
| insect 2000x after clearHistory | 8 | 2.8 | 264 | +29 | 0.95 |
| mems 10000x (no charging) | 12 | 4.4 | 1 | -88 | 0.98 |
| cpu 10000x, second session | 12 | 4.4 | 118 | +29 | 1.09 |
| cpu 10000x after home | 12 | 4.4 | 137 | +29 | 1.23 |

## Beam shift and stage: image shift

| Control | Steps used (µm) | Image shift per µm (px, 512 x 384 at 10,000x; x right, y down) |
|---|---|---|
| bsX | +3 and -3 | (+36.6, -1.9) |
| bsY | +3 and +1 | (+3.6, -38.2) |
| stageX | +3 and -3 | (+41.2, +0.5) |
| stageY | +3 and +1 | (-0.9, +39.7) |

Pixel at 10,000x, 512 x 384: 24.8 nm.

## Stigmator optimum and best focus across positions and magnifications

| Specimen | Magnification | Stage (µm) | autoStig stigX | autoStig stigY | autoFocus (mm) |
|---|---:|---|---:|---:|---:|
| cpu | 10000 | (+0, +0) | -0.2264 | -0.2808 | 9.8969 |
| cpu | 10000 | (+200, +0) | -0.2254 | -0.2821 | 9.8960 |
| cpu | 10000 | (+0, -200) | -0.2260 | -0.2807 | 9.9016 |
| cpu | 5000 | (+0, +0) | -0.2249 | -0.2837 | 9.8971 |
| cpu | 2000 | (+0, +0) | -0.2282 | -0.2800 | 9.9001 |
| mems | 10000 | (+0, +0) | -0.2264 | -0.2808 | 9.9189 |
| mems | 10000 | (+200, +0) | -0.2254 | -0.2821 | 9.9080 |
| mems | 10000 | (+0, -200) | -0.2260 | -0.2807 | 9.9086 |
| mems | 5000 | (+0, +0) | -0.2249 | -0.2837 | 9.9191 |
| mems | 2000 | (+0, +0) | -0.2282 | -0.2800 | 9.9221 |

Simulated time of the built-in procedures (s): {'autoCB': [1.5, 1.5], 'autoFocus': [2.0, 2.0], 'autoStig': [1.5, 1.5], 'autoLens': [1.5, 1.5], 'autoStigCentre': [1.5, 1.5]}

## Final-lens alignment (cpu, 10,000x, 512 x 384)

- Image shift between -25 and +25 µm defocus at apX = apY = 0: [-4.2, -4.6] px
- Jacobian (px per unit of apX, apY): [[25.16, -4.55], [2.37, -34.52]]
- One-step solution: {'ap': {'apX': 0.14338075287706517, 'apY': -0.12470906021232653}, 'shift_px': [0.006143233871556431, -1.7095125942424048], 'psr': 19.131873517579553, 'score_at_ref_focus': 11782283896.722769}
- autoLens: {'apX': 0.22549231563099953, 'apY': -0.21444907634818625}, swing {'ap': {'apX': 0.22549231563099953, 'apY': -0.21444907634818625}, 'shift_px': [1.9021946867404407, 0.0897375349090346], 'psr': 21.160853145542497, 'score_at_ref_focus': 11305110525.360147}
- Best-focus sharpness, aligned / start: [9576906254.26565, 9502043707.171627]
