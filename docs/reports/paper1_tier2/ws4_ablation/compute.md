| System | Params total | Trainable | Peak mem (MB) | ms/utt 3 s | ms/utt 10 s |
|---|---|---|---|---|---|
| 7c19bf8 (1x) | 239.9 M | 0.04 M | 1148 | 46 | 125 |
| Dual-Path (2x) | 555.4 M | 311.26 M | 2353 | 116 | 324 |
| SharedTrunkSplitTop | 315.5 M | 75.66 M | 1502 | 65 | 182 |
| DirectMDHead | 240.5 M | 0.54 M | 1248 | 54 | 151 |

Device: cuda, batch 1, 10 runs after warm-up; memory = cuda_peak.
