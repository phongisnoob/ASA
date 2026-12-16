| System | Params total | Trainable | Peak mem (MB) | ms/utt 3 s | ms/utt 10 s |
|---|---|---|---|---|---|
| 7c19bf8 (1x) | 239.9 M | 0.04 M | 1112 | 48 | 95 |
| Dual-Path (2x) | 555.4 M | 311.26 M | 2317 | 81 | 217 |
| SharedTrunkSplitTop | 315.5 M | 75.66 M | 1434 | 43 | 120 |
| DirectMDHead | 240.5 M | 0.54 M | 1193 | 34 | 100 |

Device: cuda, batch 1, 10 runs after warm-up; memory = cuda_peak.
