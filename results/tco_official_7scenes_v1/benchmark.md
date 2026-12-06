# PackedStorage on all 18 official 7-Scenes recordings

The 18-recording panel covers seven rooms, 16 five-view inputs and two three-view Stairs inputs. Standard TCO and PackedStorage use identical frame sets and ten or forty optimizer updates on one RTX 3080 with an 8,960 MiB allocator cap. Each deployment has a 210-second limit. RunPod spend was $0.

[Protocol and capacity amendment](protocol.md) · [Input audit](input_audit.json) · [Official evaluator replay](evaluator.md) · [Per-deployment measurements](measurements.json)

## First-pass coverage

| Method | Completed | Scored | Timed out | Out of memory | Other terminal failures |
|---|---:|---:|---:|---:|---:|
| TCO10 | 11/18 | 11/18 | 7 | 0 | 0 |
| PackedStorage10 | 18/18 | 18/18 | 0 | 0 | 0 |
| TCO40 | 2/18 | 2/18 | 16 | 0 | 0 |
| PackedStorage40 | 18/18 | 18/18 | 0 | 0 | 0 |

Mean over each method’s own successful first-pass recordings. The paired table below uses the same recordings for both methods.

| Method | Scored | Accuracy, mm | Completeness, mm | Warm s | Peak allocated, MiB |
|---|---:|---:|---:|---:|---:|
| TCO10 | 11/18 | 25.95 | 33.23 | 57.54 | 7805 |
| PackedStorage10 | 18/18 | 40.07 | 54.05 | 22.15 | 6191 |
| TCO40 | 2/18 | 40.79 | 55.79 | 54.50 | 6831 |
| PackedStorage40 | 18/18 | 25.06 | 31.41 | 70.75 | 6191 |

## Paired reconstruction and efficiency

Distances use the authors’ predicted-camera point map and evaluator. Accuracy and completeness are averaged in millimetres over the same recordings, each weighted equally. Error deltas are percent changes in those arithmetic means. Warm time includes placement and packing from the CPU-resident checkpoint through host point-map export. Peak GPU memory is PyTorch allocated memory. Paired speedup and memory saving use geometric means of per-recording ratios.

| Updates | Pairs | Metric | Standard TCO | PackedStorage | Paired comparison |
|---:|---:|---|---:|---:|---:|
| 10 | 12 | Accuracy error, mm | 25.07 | 26.64 | +6.25% |
| 10 | 12 | Completeness error, mm | 31.98 | 33.34 | +4.25% |
| 10 | 12 | Normal consistency | 0.7660 | 0.7648 | -0.15% |
| 10 | 12 | Warm time, s | 55.09 | 22.00 | 2.018× speedup |
| 10 | 12 | Cold time, s | 76.51 | 43.56 | 1.578× speedup |
| 10 | 12 | Peak allocated, MiB | 7823.27 | 6156.33 | 21.23% saving |
| 10 | 12 | Peak reserved, MiB | 8516.67 | 7146.00 | 16.17% saving |
| 40 | 4 | Accuracy error, mm | 27.80 | 23.80 | -14.40% |
| 40 | 4 | Completeness error, mm | 36.89 | 34.10 | -7.56% |
| 40 | 4 | Normal consistency | 0.7842 | 0.7929 | +1.11% |
| 40 | 4 | Warm time, s | 65.93 | 59.88 | 1.097× speedup |
| 40 | 4 | Cold time, s | 86.08 | 80.39 | 1.068× speedup |
| 40 | 4 | Peak allocated, MiB | 7426.53 | 5946.48 | 19.78% saving |
| 40 | 4 | Peak reserved, MiB | 8228.50 | 6732.00 | 18.27% saving |

## Effect of the paired retries

| Updates | Pass | Scored pairs | Accuracy change | Completeness change | Both errors within +5% |
|---:|---|---:|---:|---:|---:|
| 10 | First pass | 11/18 | +6.57% | +4.49% | 7/11 |
| 10 | After paired retries | 12/18 | +6.25% | +4.25% | 8/12 |
| 40 | First pass | 2/18 | -19.00% | -7.77% | 2/2 |
| 40 | After paired retries | 4/18 | -14.40% | -7.56% | 4/4 |

## Per-recording comparison

Each cell gives standard TCO → PackedStorage. When a paired recovery was required, the table uses the earliest complete same-pass pair. Missing pairs remain in the coverage table. Speedup above 1× and positive memory saving favor PackedStorage.

| Recording | Views | Updates | Accuracy, mm | Completeness, mm | Speedup | Peak memory saving | Both errors ≤+5% |
|---|---:|---:|---:|---:|---:|---:|:---:|
| chess/seq-03 | 5 | 10 | 15.26 → 16.11 (+5.53%) | 19.85 → 21.67 (+9.20%) | 3.46× | 21.95% | No |
| chess/seq-05 | 5 | 10 | 17.04 → 17.24 (+1.16%) | 18.88 → 19.72 (+4.42%) | 1.21× | 21.95% | Yes |
| fire/seq-03 | 5 | 10 | 15.37 → 15.43 (+0.37%) | 18.23 → 18.13 (-0.53%) | 1.16× | 21.95% | Yes |
| fire/seq-04 | 5 | 10 | 15.66 → 16.07 (+2.65%) | 17.99 → 18.67 (+3.80%) | 4.00× | 21.95% | Yes |
| office/seq-02 | 5 | 10 | 22.07 → 20.09 (-8.99%) | 27.36 → 26.17 (-4.37%) | 4.77× | 21.95% | Yes |
| pumpkin/seq-01 | 5 | 10 | 23.72 → 21.74 (-8.35%) | 27.51 → 27.62 (+0.41%) | 1.19× | 21.95% | Yes |
| pumpkin/seq-07 | 5 | 10 | 22.66 → 22.23 (-1.91%) | 17.72 → 18.19 (+2.66%) | 1.14× | 21.95% | Yes |
| redkitchen/seq-03 | 5 | 10 | 36.34 → 38.74 (+6.59%) | 31.78 → 34.82 (+9.56%) | 4.19× | 21.95% | No |
| redkitchen/seq-04 | 5 | 10 | 21.50 → 17.52 (-18.50%) | 26.78 → 22.62 (-15.51%) | 4.53× | 21.95% | Yes |
| redkitchen/seq-12 | 5 | 10 | 25.23 → 28.91 (+14.60%) | 33.92 → 33.38 (-1.60%) | 1.21× | 21.95% | No |
| stairs/seq-01 | 3 | 10 | 52.16 → 71.56 (+37.18%) | 81.90 → 98.34 (+20.07%) | 1.22× | 17.56% | No |
| stairs/seq-04 | 3 | 10 | 33.81 → 34.00 (+0.55%) | 61.81 → 60.70 (-1.79%) | 1.30× | 17.56% | Yes |
| heads/seq-01 | 5 | 40 | 12.10 → 11.27 (-6.84%) | 12.79 → 12.20 (-4.65%) | 1.12× | 21.95% | Yes |
| office/seq-02 | 5 | 40 | 17.52 → 17.84 (+1.79%) | 23.18 → 21.28 (-8.21%) | 1.12× | 21.95% | Yes |
| stairs/seq-01 | 3 | 40 | 56.27 → 39.58 (-29.66%) | 52.41 → 49.41 (-5.72%) | 1.09× | 17.56% | Yes |
| stairs/seq-04 | 3 | 40 | 25.31 → 26.50 (+4.69%) | 59.17 → 53.50 (-9.58%) | 1.06× | 17.56% | Yes |

## Recordings without a standard TCO score

Each row gives the first-pass PackedStorage outcome on a recording where standard TCO exhausted both attempts. Accuracy and completeness are measured against ground truth. A relative speed or quality difference requires a completed standard run.

| Recording | Views | Updates | Packed accuracy, mm | Packed completeness, mm | Warm time, s | Peak allocated, MiB | Standard outcomes |
|---|---:|---:|---:|---:|---:|---:|---|
| heads/seq-01 | 5 | 10 | 11.15 | 11.87 | 22.42 | 6261 | timeout, timeout |
| office/seq-06 | 5 | 10 | 137.47 | 255.45 | 22.00 | 6261 | timeout, timeout |
| office/seq-07 | 5 | 10 | 175.90 | 210.88 | 23.52 | 6261 | timeout, timeout |
| office/seq-09 | 5 | 10 | 31.45 | 31.98 | 22.54 | 6261 | timeout, timeout |
| redkitchen/seq-06 | 5 | 10 | 20.42 | 26.13 | 22.55 | 6261 | timeout, timeout |
| redkitchen/seq-14 | 5 | 10 | 25.19 | 36.19 | 22.63 | 6261 | timeout, timeout |
| chess/seq-03 | 5 | 40 | 16.87 | 20.40 | 74.70 | 6261 | timeout, timeout |
| chess/seq-05 | 5 | 40 | 18.42 | 22.12 | 74.73 | 6261 | timeout, timeout |
| fire/seq-03 | 5 | 40 | 14.22 | 18.06 | 73.99 | 6261 | timeout, timeout |
| fire/seq-04 | 5 | 40 | 15.11 | 17.89 | 73.40 | 6261 | timeout, timeout |
| office/seq-06 | 5 | 40 | 61.27 | 77.08 | 73.47 | 6261 | timeout, timeout |
| office/seq-07 | 5 | 40 | 36.51 | 34.68 | 73.19 | 6261 | timeout, timeout |
| office/seq-09 | 5 | 40 | 47.94 | 46.25 | 72.84 | 6261 | timeout, timeout |
| pumpkin/seq-01 | 5 | 40 | 19.52 | 26.03 | 72.62 | 6261 | timeout, timeout |
| pumpkin/seq-07 | 5 | 40 | 11.28 | 13.19 | 72.36 | 6261 | timeout, timeout |
| redkitchen/seq-03 | 5 | 40 | 33.19 | 36.14 | 72.46 | 6261 | timeout, timeout |
| redkitchen/seq-04 | 5 | 40 | 16.50 | 20.21 | 73.12 | 6261 | timeout, timeout |
| redkitchen/seq-06 | 5 | 40 | 17.12 | 24.78 | 72.96 | 6261 | timeout, timeout |
| redkitchen/seq-12 | 5 | 40 | 27.44 | 38.77 | 73.12 | 6261 | timeout, timeout |
| redkitchen/seq-14 | 5 | 40 | 20.39 | 31.14 | 72.56 | 6261 | timeout, timeout |
