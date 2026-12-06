# PackedStorage on the official 7-Scenes split with an NVIDIA A40

The paired comparison uses the registered RGB and camera priors, seed 42, and the authors’ ordered sparse keyframes. The A40 predictions are registered and scored on CPU with the pinned 7-Scenes evaluator. Distance means weight matched recordings equally. Timing and memory ratios use a geometric mean across those pairs.

## Coverage

| Cohort | Scored | Planned |
|---|---:|---:|
| First-pass main cases | 72 | 72 |
| Pilot subset | 8 | 8 |
| Strict TCO40 controls | 2 | 2 |

| Arm | First-pass status counts | Retry status counts |
|---|---|---|
| TCO10 | completed 18 | — |
| PackedStorage10 | completed 18 | — |
| TCO40 | completed 18 | — |
| PackedStorage40 | completed 18 | — |

## Paired reconstruction and runtime

Each method’s distance, time and memory means appear in TCO → PackedStorage order. Changes compare the paired groups. Accuracy and completeness thresholds are applied independently.

| Updates | Pass | Pairs | Accuracy, mm | Completeness, mm | Normal consistency | ≤ +5% accuracy | ≤ +5% completeness |
|---:|---|---:|---:|---:|---:|:---:|:---:|
| 10 | First | 18 | 29.51 → 37.33 (+26.52%) | 36.76 → 51.69 (+40.63%) | 0.7578 → 0.7460 | No | No |
| 10 | Including retries | 18 | 29.51 → 37.33 (+26.52%) | 36.76 → 51.69 (+40.63%) | 0.7578 → 0.7460 | No | No |
| 40 | First | 18 | 22.31 → 22.52 (+0.93%) | 32.18 → 29.24 (-9.13%) | 0.7847 → 0.7860 | Yes | Yes |
| 40 | Including retries | 18 | 22.31 → 22.52 (+0.93%) | 32.18 → 29.24 (-9.13%) | 0.7847 → 0.7860 | Yes | Yes |

| Updates | Pass | Warm s | Cold s | Paired warm speedup | Peak allocated MiB | Peak reserved MiB | Paired allocated saving | Allocator retries |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | First | 18.43 → 14.29 | 27.55 → 23.25 | 1.29× | 7889.4 → 6191.3 | 8687.1 → 7214.4 | 21.47% | 0.00 → 0.00 |
| 10 | Including retries | 18.43 → 14.29 | 27.55 → 23.25 | 1.29× | 7889.4 → 6191.3 | 8687.1 → 7214.4 | 21.47% | 0.00 → 0.00 |
| 40 | First | 50.58 → 46.44 | 59.42 → 55.23 | 1.09× | 7889.4 → 6191.3 | 8731.1 → 7233.3 | 21.47% | 0.00 → 0.00 |
| 40 | Including retries | 50.58 → 46.44 | 59.42 → 55.23 | 1.09× | 7889.4 → 6191.3 | 8731.1 → 7233.3 | 21.47% | 0.00 → 0.00 |

### Recordings in the paired means

- 10 updates, first (18). chess/seq-03, chess/seq-05, fire/seq-03, fire/seq-04, heads/seq-01, office/seq-02, office/seq-06, office/seq-07, office/seq-09, pumpkin/seq-01, pumpkin/seq-07, redkitchen/seq-03, redkitchen/seq-04, redkitchen/seq-06, redkitchen/seq-12, redkitchen/seq-14, stairs/seq-01, stairs/seq-04
- 10 updates, including retries (18). chess/seq-03, chess/seq-05, fire/seq-03, fire/seq-04, heads/seq-01, office/seq-02, office/seq-06, office/seq-07, office/seq-09, pumpkin/seq-01, pumpkin/seq-07, redkitchen/seq-03, redkitchen/seq-04, redkitchen/seq-06, redkitchen/seq-12, redkitchen/seq-14, stairs/seq-01, stairs/seq-04
- 40 updates, first (18). chess/seq-03, chess/seq-05, fire/seq-03, fire/seq-04, heads/seq-01, office/seq-02, office/seq-06, office/seq-07, office/seq-09, pumpkin/seq-01, pumpkin/seq-07, redkitchen/seq-03, redkitchen/seq-04, redkitchen/seq-06, redkitchen/seq-12, redkitchen/seq-14, stairs/seq-01, stairs/seq-04
- 40 updates, including retries (18). chess/seq-03, chess/seq-05, fire/seq-03, fire/seq-04, heads/seq-01, office/seq-02, office/seq-06, office/seq-07, office/seq-09, pumpkin/seq-01, pumpkin/seq-07, redkitchen/seq-03, redkitchen/seq-04, redkitchen/seq-06, redkitchen/seq-12, redkitchen/seq-14, stairs/seq-01, stairs/seq-04

## Strict upstream TCO40 controls

Runtime and peak ratios divide strict upstream TCO40 by TCO40 with retained taps. Distance changes are strict minus retained taps.

| Recording | Status | Accuracy change, mm | Completeness change, mm | Warm ratio | Peak ratio |
|---|---|---:|---:|---:|---:|
| office/seq-07 | completed | +0.7887 | +0.0472 | 0.992× | 1.467× |
| stairs/seq-01 | completed | -12.0912 | -69.5192 | 0.996× | 1.503× |

## Startup incident

The first Office seq-07 PackedStorage10 process exited during imports because its bundle omitted `configs/diagnostic_profiles.json`. The process reached no model stage and produced no GPU timing or prediction. The startup receipt is archived in the infrastructure ledger. Scientific coverage and timeout counts use the registered cases above.

## Per-case outcomes

| Recording | Arm | Attempt | Status | Accuracy, mm | Completeness, mm | Warm s | Cold s | Peak allocated MiB | Peak reserved MiB | Allocator retries | Crossed 210 s |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| chess/seq-03 | TCO10 | attempt01 | completed | 15.71 | 20.93 | 19.90 | 31.12 | 8021.7 | 8894.0 | 0 | No |
| chess/seq-03 | PackedStorage10 | attempt01 | completed | 14.80 | 19.64 | 15.66 | 25.20 | 6261.3 | 7418.0 | 0 | No |
| chess/seq-03 | TCO40 | attempt01 | completed | 12.80 | 17.07 | 53.03 | 61.66 | 8021.7 | 8896.0 | 0 | No |
| chess/seq-03 | PackedStorage40 | attempt01 | completed | 14.63 | 17.17 | 48.43 | 58.05 | 6261.3 | 7418.0 | 0 | No |
| chess/seq-05 | TCO10 | attempt01 | completed | 17.92 | 20.94 | 18.86 | 28.35 | 8021.7 | 8734.0 | 0 | No |
| chess/seq-05 | PackedStorage10 | attempt01 | completed | 17.65 | 20.56 | 14.94 | 23.71 | 6261.3 | 7418.0 | 0 | No |
| chess/seq-05 | TCO40 | attempt01 | completed | 18.58 | 20.50 | 52.88 | 61.50 | 8021.7 | 8876.0 | 0 | No |
| chess/seq-05 | PackedStorage40 | attempt01 | completed | 17.39 | 18.98 | 48.65 | 57.26 | 6261.3 | 7358.0 | 0 | No |
| fire/seq-03 | TCO10 | attempt01 | completed | 16.09 | 18.49 | 18.45 | 27.80 | 8021.7 | 8854.0 | 0 | No |
| fire/seq-03 | PackedStorage10 | attempt01 | completed | 15.98 | 18.29 | 14.97 | 24.21 | 6261.3 | 7338.0 | 0 | No |
| fire/seq-03 | TCO40 | attempt01 | completed | 14.76 | 16.50 | 52.42 | 61.11 | 8021.7 | 8856.0 | 0 | No |
| fire/seq-03 | PackedStorage40 | attempt01 | completed | 14.10 | 17.00 | 48.38 | 56.90 | 6261.3 | 7338.0 | 0 | No |
| fire/seq-04 | TCO10 | attempt01 | completed | 16.77 | 19.73 | 18.66 | 27.06 | 8021.7 | 8854.0 | 0 | No |
| fire/seq-04 | PackedStorage10 | attempt01 | completed | 16.52 | 19.07 | 14.95 | 25.56 | 6261.3 | 7358.0 | 0 | No |
| fire/seq-04 | TCO40 | attempt01 | completed | 21.21 | 21.96 | 52.52 | 61.59 | 8021.7 | 8856.0 | 0 | No |
| fire/seq-04 | PackedStorage40 | attempt01 | completed | 14.55 | 17.39 | 48.19 | 56.68 | 6261.3 | 7438.0 | 0 | No |
| heads/seq-01 | TCO10 | attempt01 | completed | 11.56 | 12.17 | 17.95 | 26.36 | 8021.7 | 8854.0 | 0 | No |
| heads/seq-01 | PackedStorage10 | attempt01 | completed | 12.01 | 12.34 | 15.13 | 24.03 | 6261.3 | 7318.0 | 0 | No |
| heads/seq-01 | TCO40 | attempt01 | completed | 10.34 | 11.60 | 52.23 | 60.87 | 8021.7 | 8896.0 | 0 | No |
| heads/seq-01 | PackedStorage40 | attempt01 | completed | 11.92 | 13.30 | 48.05 | 56.73 | 6261.3 | 7378.0 | 0 | No |
| office/seq-02 | TCO10 | attempt01 | completed | 22.57 | 25.57 | 20.31 | 28.78 | 8021.7 | 8734.0 | 0 | No |
| office/seq-02 | PackedStorage10 | attempt01 | completed | 20.97 | 26.83 | 15.38 | 23.84 | 6261.3 | 7338.0 | 0 | No |
| office/seq-02 | TCO40 | attempt01 | completed | 20.13 | 23.17 | 52.76 | 61.29 | 8021.7 | 8896.0 | 0 | No |
| office/seq-02 | PackedStorage40 | attempt01 | completed | 17.68 | 20.54 | 48.08 | 56.67 | 6261.3 | 7378.0 | 0 | No |
| office/seq-06 | TCO10 | attempt01 | completed | 108.63 | 138.24 | 19.56 | 29.23 | 8021.7 | 8734.0 | 0 | No |
| office/seq-06 | PackedStorage10 | attempt01 | completed | 175.34 | 340.11 | 14.53 | 23.81 | 6261.3 | 7318.0 | 0 | No |
| office/seq-06 | TCO40 | attempt01 | completed | 38.25 | 44.02 | 52.03 | 60.80 | 8021.7 | 8796.0 | 0 | No |
| office/seq-06 | PackedStorage40 | attempt01 | completed | 36.72 | 42.08 | 48.00 | 56.80 | 6261.3 | 7338.0 | 0 | No |
| office/seq-07 | TCO10 | attempt01 | completed | 21.31 | 27.41 | 18.43 | 27.49 | 8021.7 | 8894.0 | 0 | No |
| office/seq-07 | PackedStorage10 | attempt01 | completed | 48.26 | 41.37 | 14.55 | 23.04 | 6261.3 | 7398.0 | 0 | No |
| office/seq-07 | TCO40 | attempt01 | completed | 17.94 | 23.71 | 52.76 | 61.35 | 8021.7 | 8896.0 | 0 | No |
| office/seq-07 | PackedStorage40 | attempt01 | completed | 21.96 | 26.51 | 47.67 | 56.39 | 6261.3 | 7398.0 | 0 | No |
| office/seq-09 | TCO10 | attempt01 | completed | 34.49 | 34.46 | 18.60 | 27.34 | 8021.7 | 8854.0 | 0 | No |
| office/seq-09 | PackedStorage10 | attempt01 | completed | 33.52 | 35.05 | 14.43 | 23.09 | 6261.3 | 7318.0 | 0 | No |
| office/seq-09 | TCO40 | attempt01 | completed | 29.66 | 31.92 | 51.63 | 60.18 | 8021.7 | 8856.0 | 0 | No |
| office/seq-09 | PackedStorage40 | attempt01 | completed | 28.65 | 32.31 | 47.82 | 56.30 | 6261.3 | 7358.0 | 0 | No |
| pumpkin/seq-01 | TCO10 | attempt01 | completed | 25.68 | 29.50 | 19.42 | 28.07 | 8021.7 | 8874.0 | 0 | No |
| pumpkin/seq-01 | PackedStorage10 | attempt01 | completed | 27.24 | 30.54 | 14.39 | 22.96 | 6261.3 | 7338.0 | 0 | No |
| pumpkin/seq-01 | TCO40 | attempt01 | completed | 18.27 | 25.12 | 51.77 | 60.68 | 8021.7 | 8876.0 | 0 | No |
| pumpkin/seq-01 | PackedStorage40 | attempt01 | completed | 18.32 | 25.31 | 47.90 | 56.35 | 6261.3 | 7338.0 | 0 | No |
| pumpkin/seq-07 | TCO10 | attempt01 | completed | 29.65 | 22.33 | 18.50 | 27.09 | 8021.7 | 8854.0 | 0 | No |
| pumpkin/seq-07 | PackedStorage10 | attempt01 | completed | 26.56 | 19.71 | 14.60 | 23.44 | 6261.3 | 7338.0 | 0 | No |
| pumpkin/seq-07 | TCO40 | attempt01 | completed | 10.89 | 13.61 | 52.47 | 61.01 | 8021.7 | 8896.0 | 0 | No |
| pumpkin/seq-07 | PackedStorage40 | attempt01 | completed | 16.18 | 16.16 | 48.43 | 56.89 | 6261.3 | 7398.0 | 0 | No |
| redkitchen/seq-03 | TCO10 | attempt01 | completed | 42.37 | 39.43 | 18.52 | 26.97 | 8021.7 | 8894.0 | 0 | No |
| redkitchen/seq-03 | PackedStorage10 | attempt01 | completed | 35.87 | 29.90 | 14.49 | 23.21 | 6261.3 | 7338.0 | 0 | No |
| redkitchen/seq-03 | TCO40 | attempt01 | completed | 33.78 | 33.73 | 52.37 | 60.89 | 8021.7 | 8896.0 | 0 | No |
| redkitchen/seq-03 | PackedStorage40 | attempt01 | completed | 26.88 | 26.26 | 48.00 | 56.62 | 6261.3 | 7378.0 | 0 | No |
| redkitchen/seq-04 | TCO10 | attempt01 | completed | 20.41 | 25.22 | 18.15 | 27.49 | 8021.7 | 8734.0 | 0 | No |
| redkitchen/seq-04 | PackedStorage10 | attempt01 | completed | 22.98 | 28.10 | 14.35 | 23.46 | 6261.3 | 7378.0 | 0 | No |
| redkitchen/seq-04 | TCO40 | attempt01 | completed | 16.62 | 18.83 | 52.36 | 61.63 | 8021.7 | 8896.0 | 0 | No |
| redkitchen/seq-04 | PackedStorage40 | attempt01 | completed | 17.39 | 22.53 | 48.06 | 57.00 | 6261.3 | 7338.0 | 0 | No |
| redkitchen/seq-06 | TCO10 | attempt01 | completed | 19.42 | 26.11 | 18.20 | 27.63 | 8021.7 | 8854.0 | 0 | No |
| redkitchen/seq-06 | PackedStorage10 | attempt01 | completed | 21.06 | 25.60 | 14.37 | 23.49 | 6261.3 | 7358.0 | 0 | No |
| redkitchen/seq-06 | TCO40 | attempt01 | completed | 20.51 | 27.98 | 52.00 | 63.07 | 8021.7 | 8876.0 | 0 | No |
| redkitchen/seq-06 | PackedStorage40 | attempt01 | completed | 16.11 | 23.19 | 47.97 | 58.19 | 6261.3 | 7398.0 | 0 | No |
| redkitchen/seq-12 | TCO10 | attempt01 | completed | 24.64 | 33.16 | 18.56 | 27.98 | 8021.7 | 8814.0 | 0 | No |
| redkitchen/seq-12 | PackedStorage10 | attempt01 | completed | 25.49 | 33.52 | 14.30 | 23.39 | 6261.3 | 7398.0 | 0 | No |
| redkitchen/seq-12 | TCO40 | attempt01 | completed | 23.09 | 33.08 | 52.52 | 60.94 | 8021.7 | 8856.0 | 0 | No |
| redkitchen/seq-12 | PackedStorage40 | attempt01 | completed | 24.03 | 33.50 | 48.10 | 56.72 | 6261.3 | 7398.0 | 0 | No |
| redkitchen/seq-14 | TCO10 | attempt01 | completed | 22.79 | 33.05 | 19.13 | 27.80 | 8021.7 | 8894.0 | 0 | No |
| redkitchen/seq-14 | PackedStorage10 | attempt01 | completed | 25.08 | 35.43 | 14.41 | 23.03 | 6261.3 | 7358.0 | 0 | No |
| redkitchen/seq-14 | TCO40 | attempt01 | completed | 20.10 | 31.48 | 51.90 | 60.91 | 8021.7 | 8896.0 | 0 | No |
| redkitchen/seq-14 | PackedStorage40 | attempt01 | completed | 21.75 | 32.94 | 48.34 | 57.29 | 6261.3 | 7398.0 | 0 | No |
| stairs/seq-01 | TCO10 | attempt01 | completed | 45.10 | 72.03 | 15.31 | 25.13 | 6831.4 | 7512.0 | 0 | No |
| stairs/seq-01 | PackedStorage10 | attempt01 | completed | 99.78 | 136.02 | 11.07 | 19.77 | 5631.7 | 6076.0 | 0 | No |
| stairs/seq-01 | TCO40 | attempt01 | completed | 52.26 | 139.77 | 36.78 | 45.26 | 6831.4 | 7592.0 | 0 | No |
| stairs/seq-01 | PackedStorage40 | attempt01 | completed | 61.06 | 77.28 | 33.07 | 41.66 | 5631.7 | 6076.0 | 0 | No |
| stairs/seq-04 | TCO10 | attempt01 | completed | 35.99 | 62.84 | 15.28 | 24.12 | 6831.4 | 7532.0 | 0 | No |
| stairs/seq-04 | PackedStorage10 | attempt01 | completed | 32.85 | 58.38 | 10.61 | 19.29 | 5631.7 | 6056.0 | 0 | No |
| stairs/seq-04 | TCO40 | attempt01 | completed | 22.39 | 45.19 | 36.09 | 44.86 | 6831.4 | 7552.0 | 0 | No |
| stairs/seq-04 | PackedStorage40 | attempt01 | completed | 25.99 | 63.92 | 32.83 | 41.62 | 5631.7 | 6076.0 | 0 | No |
