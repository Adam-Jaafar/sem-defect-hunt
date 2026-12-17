# v2.2 live validation, 10,000x, far starts (seed 11)

### All specimens, without the degraded cpu trials (3-5)

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 21 | 7 | 12 | 0 | 5.9 | 0.092 | 31 | 104 | 128 |
| v2.1 | 20 | 7 | 12 | 0 | 11.3 | 0.121 | 34 | 114 | 122 |
| v2.2, line-focus probe | 20 | 12 | 17 | 0 | 5.2 | 0.047 | 43 | 142 | 179 |
| v2.2 (walk + revisit) | 21 | 19 | 19 | 0 | 2.3 | 0.032 | 39 | 128 | 50 |

### cpu

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 3 | 1 | 1 | 0 | 39.6 | 0.305 | 31 | 103 | 152 |
| v2.1 | 3 | 1 | 2 | 0 | 13.7 | 0.094 | 27 | 89 | 119 |
| v2.2, line-focus probe | 3 | 2 | 3 | 0 | 1.3 | 0.027 | 34 | 111 | 236 |
| v2.2 (walk + revisit) | 3 | 3 | 3 | 0 | 1.3 | 0.031 | 39 | 128 | 38 |

### insect

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 6 | 1 | 1 | 0 | 34.7 | 0.250 | 32 | 105 | 135 |
| v2.1 | 5 | 2 | 2 | 0 | 33.7 | 0.210 | 35 | 117 | 162 |
| v2.2, line-focus probe | 5 | 5 | 5 | 0 | 2.5 | 0.017 | 43 | 143 | 173 |
| v2.2 (walk + revisit) | 6 | 6 | 6 | 0 | 2.0 | 0.013 | 40 | 133 | 65 |

### mems

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 6 | 3 | 5 | 0 | 5.1 | 0.051 | 33 | 109 | 167 |
| v2.1 | 6 | 3 | 4 | 0 | 5.4 | 0.065 | 36 | 120 | 140 |
| v2.2, line-focus probe | 6 | 3 | 4 | 0 | 8.3 | 0.050 | 45 | 148 | 267 |
| v2.2 (walk + revisit) | 6 | 4 | 4 | 0 | 8.3 | 0.046 | 40 | 134 | 50 |

### pic

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 6 | 2 | 5 | 0 | 3.9 | 0.079 | 31 | 104 | 107 |
| v2.1 | 6 | 1 | 4 | 0 | 14.1 | 0.153 | 30 | 100 | 99 |
| v2.2, line-focus probe | 6 | 2 | 5 | 0 | 5.9 | 0.079 | 38 | 126 | 109 |
| v2.2 (walk + revisit) | 6 | 6 | 6 | 0 | 2.2 | 0.035 | 36 | 122 | 45 |

### Starts with a stigmator error of 0.24 or more (line-focus trap)

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 8 | 1 | 3 | 0 | 32.3 | 0.215 | 31 | 103 | 103 |
| v2.1 | 7 | 1 | 2 | 0 | 36.7 | 0.256 | 34 | 114 | 126 |
| v2.2, line-focus probe | 7 | 5 | 6 | 0 | 2.0 | 0.045 | 43 | 144 | 173 |
| v2.2 (walk + revisit) | 8 | 7 | 7 | 0 | 2.2 | 0.026 | 40 | 134 | 50 |

### Degraded cpu field (trials 3-5)

| Method | Runs | Success | Focus within 20 µm | Held | Median abs focus error (µm) | Median stig error | Median frames | Median requests | Median wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Provider baseline | 3 | 0 | 0 | 0 | 362.3 | 0.648 | 33 | 109 | 185 |
| v2.1 | 3 | 0 | 0 | 3 | 239.9 | 0.237 | 25 | 87 | 92 |
| v2.2, line-focus probe | 3 | 0 | 0 | 3 | 436.3 | 0.237 | 27 | 98 | 121 |
| v2.2 (walk + revisit) | 3 | 2 | 2 | 0 | 3.5 | 0.049 | 36 | 122 | 36 |

### Every trial: focus error (µm) / stigmator error, frames

| Specimen | Trial | Start defocus (µm) | Start stig | Provider baseline | v2.1 | v2.2, line-focus probe | v2.2 (walk + revisit) |
|---|---:|---:|---:|---|---|---|---|
| cpu | 0 | +288 | 0.117 | **-4 / 0.004**, 33 | **-1 / 0.041**, 27 | **-1 / 0.027**, 34 | **-1 / 0.041**, 34 |
| cpu | 1 | -108 | 0.293 | +40 / 0.305, 31 | -43 / 0.280, 34 | **+1 / 0.007**, 43 | **+2 / 0.011**, 42 |
| cpu | 2 | +287 | 0.165 | +263 / 0.522, 31 | +14 / 0.094, 27 | +14 / 0.094, 33 | **-1 / 0.031**, 39 |
| cpu (degraded) | 3 | +252 | 0.267 | +551 / 0.386, 33 | -1906 / 0.267, 25 (hold) | -436 / 0.267, 27 (hold) | -26 / 0.112, 43 |
| cpu (degraded) | 4 | +105 | 0.154 | +362 / 0.648, 33 | +240 / 0.154, 17 (hold) | +1080 / 0.154, 20 (hold) | **+4 / 0.022**, 32 |
| cpu (degraded) | 5 | -138 | 0.237 | -258 / 0.747, 33 | -226 / 0.237, 26 (hold) | +264 / 0.237, 29 (hold) | **-1 / 0.049**, 36 |
| insect | 0 | +137 | 0.278 | -38 / 0.283, 31 | -38 / 0.256, 36 | **+2 / 0.032**, 43 | **+2 / 0.032**, 41 |
| insect | 1 | -171 | 0.232 | +31 / 0.217, 32 | +34 / 0.210, 35 | **+3 / 0.002**, 45 | **-1 / 0.003**, 40 |
| insect | 2 | +279 | 0.139 | +366 / 0.712, 33 | **+2 / 0.041**, 35 | **-3 / 0.017**, 34 | **-3 / 0.041**, 34 |
| insect | 3 | -122 | 0.104 | **-2 / 0.040**, 31 | **+5 / 0.003**, 34 | **+5 / 0.003**, 34 | **+5 / 0.002**, 34 |
| insect | 4 | -255 | 0.283 | -440 / 0.499, 32 | +43 / 0.283, 31 | **+1 / 0.021**, 47 | **-1 / 0.005**, 41 |
| insect | 5 | +193 | 0.264 | -26 / 0.195, 31 | - | - | **+2 / 0.020**, 39 |
| mems | 0 | +190 | 0.260 | **-6 / 0.036**, 33 | **-4 / 0.045**, 36 | **-8 / 0.045**, 45 | **-8 / 0.045**, 41 |
| mems | 1 | -206 | 0.270 | +41 / 0.235, 31 | +37 / 0.270, 24 | -73 / 0.052, 69 | +22 / 0.175, 32 |
| mems | 2 | +169 | 0.167 | **+4 / 0.048**, 33 | **-6 / 0.047**, 36 | **-6 / 0.048**, 46 | **-5 / 0.048**, 41 |
| mems | 3 | +163 | 0.187 | **-2 / 0.033**, 31 | **-5 / 0.030**, 36 | **-8 / 0.031**, 44 | **-8 / 0.030**, 39 |
| mems | 4 | -226 | 0.235 | -16 / 0.106, 33 | -27 / 0.190, 36 | -23 / 0.190, 45 | -20 / 0.091, 40 |
| mems | 5 | +178 | 0.179 | -4 / 0.054, 33 | +4 / 0.082, 36 | +6 / 0.081, 45 | **-8 / 0.024**, 40 |
| pic | 0 | +127 | 0.225 | **+4 / 0.046**, 31 | -4 / 0.065, 34 | -7 / 0.065, 42 | **+11 / 0.035**, 36 |
| pic | 1 | -152 | 0.148 | -4 / 0.090, 31 | -19 / 0.148, 23 | -19 / 0.148, 31 | **-0 / 0.036**, 38 |
| pic | 2 | -121 | 0.298 | +3 / 0.068, 31 | +9 / 0.162, 35 | +5 / 0.092, 43 | **-5 / 0.012**, 36 |
| pic | 3 | +282 | 0.200 | -26 / 0.186, 33 | -28 / 0.200, 21 | -28 / 0.200, 32 | **+2 / 0.009**, 29 |
| pic | 4 | -243 | 0.101 | **+5 / 0.027**, 33 | **+3 / 0.044**, 26 | **+2 / 0.043**, 35 | **+2 / 0.043**, 31 |
| pic | 5 | +192 | 0.276 | -4 / 0.092, 31 | -20 / 0.159, 34 | **-1 / 0.048**, 43 | **-2 / 0.041**, 39 |

Bold: success (focus within 20 µm and stigmator error within 0.05).
