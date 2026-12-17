# v2.2 live validation, 10,000x, far starts (seed 11)

### All specimens, without the degraded cpu trials (3-5)

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 6 | 3 | 3 | 0 | 22.7 | 0.142 | 32 | 106 | 137 |
| v2.1 | 6 | 3 | 4 | 0 | 9.7 | 0.071 | 30 | 102 | 116 |
| v2.2, line-focus probe | 6 | 4 | 5 | 0 | 7.0 | 0.047 | 44 | 146 | 213 |

### cpu

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 3 | 1 | 1 | 0 | 39.6 | 0.305 | 31 | 103 | 152 |
| v2.1 | 3 | 1 | 2 | 0 | 13.7 | 0.094 | 27 | 89 | 119 |
| v2.2, line-focus probe | 3 | 2 | 3 | 0 | 1.3 | 0.027 | 34 | 111 | 236 |

### mems

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 3 | 2 | 2 | 0 | 5.9 | 0.048 | 33 | 109 | 108 |
| v2.1 | 3 | 2 | 2 | 0 | 5.8 | 0.047 | 36 | 120 | 112 |
| v2.2, line-focus probe | 3 | 2 | 2 | 0 | 8.3 | 0.048 | 46 | 151 | 190 |

### Starts with a stigmator error of 0.24 or more (line-focus trap)

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 3 | 1 | 1 | 0 | 39.6 | 0.235 | 31 | 103 | 152 |
| v2.1 | 3 | 1 | 1 | 0 | 36.7 | 0.270 | 34 | 114 | 130 |
| v2.2, line-focus probe | 3 | 2 | 2 | 0 | 8.3 | 0.045 | 45 | 148 | 257 |

### Degraded cpu field (trials 3-5)

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 3 | 0 | 0 | 0 | 362.3 | 0.648 | 33 | 109 | 185 |
| v2.1 | 3 | 0 | 0 | 3 | 239.9 | 0.237 | 25 | 87 | 92 |
| v2.2, line-focus probe | 3 | 0 | 0 | 3 | 436.3 | 0.237 | 27 | 98 | 121 |

### Every trial: focus error (µm) / stigmator error, frames

| Specimen | Trial | Start defocus (µm) | Start stig | Provider baseline | v2.1 | v2.2, line-focus probe | v2.2 (walk + revisit) |
|---|---:|---:|---:|---|---|---|---|
| cpu | 0 | +288 | 0.117 | **-4 / 0.004**, 33 | **-1 / 0.041**, 27 | **-1 / 0.027**, 34 | - |
| cpu | 1 | -108 | 0.293 | +40 / 0.305, 31 | -43 / 0.280, 34 | **+1 / 0.007**, 43 | - |
| cpu | 2 | +287 | 0.165 | +263 / 0.522, 31 | +14 / 0.094, 27 | +14 / 0.094, 33 | - |
| cpu (degraded) | 3 | +252 | 0.267 | +551 / 0.386, 33 | -1906 / 0.267, 25 (hold) | -436 / 0.267, 27 (hold) | - |
| cpu (degraded) | 4 | +105 | 0.154 | +362 / 0.648, 33 | +240 / 0.154, 17 (hold) | +1080 / 0.154, 20 (hold) | - |
| cpu (degraded) | 5 | -138 | 0.237 | -258 / 0.747, 33 | -226 / 0.237, 26 (hold) | +264 / 0.237, 29 (hold) | - |
| mems | 0 | +190 | 0.260 | **-6 / 0.036**, 33 | **-4 / 0.045**, 36 | **-8 / 0.045**, 45 | - |
| mems | 1 | -206 | 0.270 | +41 / 0.235, 31 | +37 / 0.270, 24 | -73 / 0.052, 69 | - |
| mems | 2 | +169 | 0.167 | **+4 / 0.048**, 33 | **-6 / 0.047**, 36 | **-6 / 0.048**, 46 | - |

Bold: success (focus within 20 µm and stigmator error within 0.05).
