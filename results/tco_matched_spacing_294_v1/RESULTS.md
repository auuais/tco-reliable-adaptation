# Five-view spacing control on the RTX 3080 (224 × 294)

Physical GPU ledger — 36 completed. One frozen forward per window provides both readouts.

## Paired spacing effects

The primary TCO40 long-minus-short effect was 7.26 pp for accuracy (4/4 pairs) and 38.62 pp for completeness (4/4 pairs). TCO40 had higher accuracy and completeness errors on average at both spacings.

Positive values indicate a larger relative error reduction with wider spacing. Each recording contributes one long-minus-short difference in `100 × (1 − candidate error / reference error)`. Estimates average available recording pairs equally. An unavailable arm removes that recording from the relevant comparison. The primary comparison uses native TCO against frozen VGGT depth placed with the supplied cameras. Four fixed recordings and one seed make this an exploratory test. Each spacing changes the four source frames and the surfaces visible in them, so the five-view estimates together measure the spacing and source-content change.

| Candidate vs reference | Stride contrast | Endpoint | office/seq-07 | pumpkin/seq-01 | redkitchen/seq-03 | stairs/seq-01 | Mean pp | Pairs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| TCO10 vs FrozenSupplied | 20 − 4 | Accuracy | -73.15 | 1.90 | 7.47 | 10.61 | -13.29 | 4/4 |
| TCO10 vs FrozenSupplied | 80 − 4 | Accuracy | -29.70 | -75.93 | 5.46 | -25.29 | -31.37 | 4/4 |
| TCO10 vs FrozenSupplied | 20 − 4 | Completeness | 22.16 | -94.19 | 11.12 | 32.27 | -7.16 | 4/4 |
| TCO10 vs FrozenSupplied | 80 − 4 | Completeness | 158.01 | 3.73 | 85.67 | 38.64 | 71.52 | 4/4 |
| TCO10 vs FrozenSupplied | 20 − 4 | Center depth shape | -17.76 | 22.04 | 22.33 | 5.42 | 8.01 | 4/4 |
| TCO10 vs FrozenSupplied | 80 − 4 | Center depth shape | 41.71 | -8.04 | 14.49 | -32.06 | 4.02 | 4/4 |
| TCO40 vs FrozenSupplied | 20 − 4 | Accuracy | -102.37 | -18.60 | 40.57 | 26.03 | -13.59 | 4/4 |
| TCO40 vs FrozenSupplied | 80 − 4 | Accuracy | -36.19 | -3.72 | 34.91 | 34.07 | 7.26 | 4/4 |
| TCO40 vs FrozenSupplied | 20 − 4 | Completeness | -41.69 | -153.98 | 53.10 | 72.67 | -17.47 | 4/4 |
| TCO40 vs FrozenSupplied | 80 − 4 | Completeness | 29.12 | 19.40 | 38.17 | 67.79 | 38.62 | 4/4 |
| TCO40 vs FrozenSupplied | 20 − 4 | Center depth shape | -13.42 | 17.53 | 40.11 | -4.07 | 10.04 | 4/4 |
| TCO40 vs FrozenSupplied | 80 − 4 | Center depth shape | 14.69 | 25.65 | 28.19 | -37.02 | 7.88 | 4/4 |
| TCO10 vs FrozenVGGT | 20 − 4 | Accuracy | -4.54 | -14.34 | 3.84 | 1.71 | -3.33 | 4/4 |
| TCO10 vs FrozenVGGT | 80 − 4 | Accuracy | -1.14 | -29.11 | 12.39 | 1.13 | -4.18 | 4/4 |
| TCO10 vs FrozenVGGT | 20 − 4 | Completeness | 7.14 | -22.65 | 1.63 | -8.55 | -5.61 | 4/4 |
| TCO10 vs FrozenVGGT | 80 − 4 | Completeness | 15.42 | -34.54 | 15.25 | -1.48 | -1.34 | 4/4 |
| TCO10 vs FrozenVGGT | 20 − 4 | Center depth shape | -17.76 | 22.04 | 22.33 | 5.42 | 8.01 | 4/4 |
| TCO10 vs FrozenVGGT | 80 − 4 | Center depth shape | 41.71 | -8.04 | 14.49 | -32.06 | 4.02 | 4/4 |
| TCO40 vs FrozenVGGT | 20 − 4 | Accuracy | -22.20 | -26.39 | 30.02 | 13.15 | -1.36 | 4/4 |
| TCO40 vs FrozenVGGT | 80 − 4 | Accuracy | -7.53 | 6.70 | 33.44 | 41.69 | 18.58 | 4/4 |
| TCO40 vs FrozenVGGT | 20 − 4 | Completeness | -11.71 | -45.24 | 19.54 | 21.13 | -4.07 | 4/4 |
| TCO40 vs FrozenVGGT | 80 − 4 | Completeness | -17.48 | -16.23 | 0.31 | 19.62 | -3.44 | 4/4 |
| TCO40 vs FrozenVGGT | 20 − 4 | Center depth shape | -13.42 | 17.53 | 40.11 | -4.07 | 10.04 | 4/4 |
| TCO40 vs FrozenVGGT | 80 − 4 | Center depth shape | 14.69 | 25.65 | 28.19 | -37.02 | 7.88 | 4/4 |

## Frozen camera placement and adaptation gains

Values are mean paired relative error reductions across available recordings. Parentheses give the pair count and the count with more than 5% worsening, in that order. The JSON also records the range and each recording's gain. The TCO40 vs TCO10 rows measure the additional benefit of 30 optimizer updates.

| Candidate vs reference | Stride | Accuracy % | Completeness % | Center depth shape % |
|---|---:|---:|---:|---:|
| FrozenSupplied vs FrozenVGGT | 4 | 36.72 (4, 0) | 59.66 (4, 0) | 0.00 (4, 0) |
| FrozenSupplied vs FrozenVGGT | 20 | 34.82 (4, 0) | 56.43 (4, 0) | 0.00 (4, 0) |
| FrozenSupplied vs FrozenVGGT | 80 | 43.92 (4, 0) | 44.37 (4, 0) | 0.00 (4, 0) |
| TCO10 vs FrozenSupplied | 4 | -69.02 (4, 4) | -147.59 (4, 4) | 9.74 (4, 1) |
| TCO10 vs FrozenSupplied | 20 | -82.31 (4, 4) | -154.75 (4, 4) | 17.75 (4, 1) |
| TCO10 vs FrozenSupplied | 80 | -100.38 (4, 4) | -76.07 (4, 4) | 13.76 (4, 1) |
| TCO40 vs FrozenSupplied | 4 | -47.46 (4, 4) | -72.71 (4, 4) | 9.03 (4, 1) |
| TCO40 vs FrozenSupplied | 20 | -61.05 (4, 3) | -90.18 (4, 4) | 19.07 (4, 0) |
| TCO40 vs FrozenSupplied | 80 | -40.19 (4, 4) | -34.09 (4, 4) | 16.91 (4, 0) |
| TCO10 vs FrozenVGGT | 4 | -1.52 (4, 1) | 4.10 (4, 1) | 9.74 (4, 1) |
| TCO10 vs FrozenVGGT | 20 | -4.85 (4, 2) | -1.50 (4, 1) | 17.75 (4, 1) |
| TCO10 vs FrozenVGGT | 80 | -5.70 (4, 1) | 2.77 (4, 2) | 13.76 (4, 1) |
| TCO40 vs FrozenVGGT | 4 | 6.40 (4, 2) | 29.74 (4, 0) | 9.03 (4, 1) |
| TCO40 vs FrozenVGGT | 20 | 5.05 (4, 2) | 25.67 (4, 0) | 19.07 (4, 0) |
| TCO40 vs FrozenVGGT | 80 | 24.98 (4, 0) | 26.30 (4, 0) | 16.91 (4, 0) |
| TCO40 vs TCO10 | 4 | 8.31 (4, 1) | 27.14 (4, 0) | -1.16 (4, 1) |
| TCO40 vs TCO10 | 20 | 9.39 (4, 1) | 26.68 (4, 0) | -0.07 (4, 1) |
| TCO40 vs TCO10 | 80 | 28.59 (4, 0) | 23.34 (4, 0) | -2.49 (4, 2) |

## Absolute errors

| Recording | Stride | Method | Status | Accuracy mm | Completeness mm | Center depth shape |
|---|---:|---|---|---:|---:|---:|
| office/seq-07 | 4 | FrozenVGGT | completed | 103.93 | 158.21 | 0.0422 |
| office/seq-07 | 4 | FrozenSupplied | completed | 44.02 | 46.22 | 0.0422 |
| office/seq-07 | 4 | TCO10 | completed | 103.99 | 149.86 | 0.0423 |
| office/seq-07 | 4 | TCO40 | completed | 63.89 | 78.40 | 0.0387 |
| office/seq-07 | 20 | FrozenVGGT | completed | 156.16 | 141.85 | 0.0351 |
| office/seq-07 | 20 | FrozenSupplied | completed | 52.79 | 41.12 | 0.0351 |
| office/seq-07 | 20 | TCO40 | completed | 130.67 | 86.90 | 0.0369 |
| office/seq-07 | 20 | TCO10 | completed | 163.33 | 124.23 | 0.0414 |
| office/seq-07 | 80 | FrozenVGGT | completed | 146.04 | 102.61 | 0.0436 |
| office/seq-07 | 80 | FrozenSupplied | completed | 55.58 | 48.95 | 0.0436 |
| office/seq-07 | 80 | TCO10 | completed | 147.79 | 81.38 | 0.0255 |
| office/seq-07 | 80 | TCO40 | completed | 100.77 | 68.78 | 0.0335 |
| pumpkin/seq-01 | 20 | FrozenVGGT | completed | 81.09 | 93.08 | 0.0323 |
| pumpkin/seq-01 | 20 | FrozenSupplied | completed | 53.95 | 31.45 | 0.0323 |
| pumpkin/seq-01 | 20 | TCO40 | completed | 88.29 | 96.49 | 0.0292 |
| pumpkin/seq-01 | 20 | TCO10 | completed | 86.08 | 94.65 | 0.0281 |
| pumpkin/seq-01 | 80 | FrozenVGGT | completed | 130.50 | 111.95 | 0.0284 |
| pumpkin/seq-01 | 80 | FrozenSupplied | completed | 66.48 | 62.61 | 0.0284 |
| pumpkin/seq-01 | 80 | TCO10 | completed | 157.80 | 127.15 | 0.0333 |
| pumpkin/seq-01 | 80 | TCO40 | completed | 98.91 | 83.58 | 0.0234 |
| pumpkin/seq-01 | 4 | FrozenVGGT | completed | 82.18 | 137.29 | 0.0288 |
| pumpkin/seq-01 | 4 | FrozenSupplied | completed | 46.73 | 52.47 | 0.0288 |
| pumpkin/seq-01 | 4 | TCO40 | completed | 67.79 | 80.22 | 0.0311 |
| pumpkin/seq-01 | 4 | TCO10 | completed | 75.45 | 108.52 | 0.0314 |
| redkitchen/seq-03 | 80 | FrozenVGGT | completed | 80.88 | 65.36 | 0.0324 |
| redkitchen/seq-03 | 80 | FrozenSupplied | completed | 57.91 | 32.39 | 0.0324 |
| redkitchen/seq-03 | 80 | TCO10 | completed | 78.54 | 59.25 | 0.0213 |
| redkitchen/seq-03 | 80 | TCO40 | completed | 61.14 | 47.12 | 0.0239 |
| redkitchen/seq-03 | 4 | FrozenVGGT | completed | 46.85 | 105.61 | 0.0368 |
| redkitchen/seq-03 | 4 | FrozenSupplied | completed | 36.36 | 41.64 | 0.0368 |
| redkitchen/seq-03 | 4 | TCO40 | completed | 51.09 | 76.47 | 0.0376 |
| redkitchen/seq-03 | 4 | TCO10 | completed | 51.30 | 111.84 | 0.0295 |
| redkitchen/seq-03 | 20 | FrozenVGGT | completed | 54.07 | 85.74 | 0.0337 |
| redkitchen/seq-03 | 20 | FrozenSupplied | completed | 42.76 | 34.72 | 0.0337 |
| redkitchen/seq-03 | 20 | TCO10 | completed | 57.13 | 89.40 | 0.0195 |
| redkitchen/seq-03 | 20 | TCO40 | completed | 42.72 | 45.33 | 0.0209 |
| stairs/seq-01 | 4 | FrozenVGGT | completed | 33.07 | 76.30 | 0.0306 |
| stairs/seq-01 | 4 | FrozenSupplied | completed | 25.22 | 41.59 | 0.0306 |
| stairs/seq-01 | 4 | TCO40 | completed | 40.14 | 76.79 | 0.0191 |
| stairs/seq-01 | 4 | TCO10 | completed | 34.63 | 79.29 | 0.0220 |
| stairs/seq-01 | 20 | FrozenVGGT | completed | 37.87 | 69.27 | 0.0258 |
| stairs/seq-01 | 20 | FrozenSupplied | completed | 30.78 | 49.18 | 0.0258 |
| stairs/seq-01 | 20 | TCO10 | completed | 39.01 | 77.91 | 0.0171 |
| stairs/seq-01 | 20 | TCO40 | completed | 40.98 | 55.08 | 0.0172 |
| stairs/seq-01 | 80 | FrozenVGGT | completed | 87.01 | 114.30 | 0.0220 |
| stairs/seq-01 | 80 | FrozenSupplied | completed | 55.43 | 79.25 | 0.0220 |
| stairs/seq-01 | 80 | TCO40 | completed | 69.34 | 92.62 | 0.0218 |
| stairs/seq-01 | 80 | TCO10 | completed | 90.13 | 120.48 | 0.0228 |

## Capture geometry and prediction diagnostics

Depth-consistent overlap is a reference-only diagnostic. Frozen rotation disagreement is the mean angular error of the four predicted cameras relative to the center camera, compared with the supplied relative rotations. Center depth shape is the median absolute log-depth residual from the median log ratio on identical GT-valid positive-depth center pixels. The median removes scalar depth differences. This endpoint requires every pixel in the fixed mask to have a positive prediction. It uses the exported depth before any surface alignment.

| Recording | Stride | Span frames | Mean center baseline m | Mean center rotation ° | Mean overlap % | Frozen rotation error ° | Center coverage % (frozen / 10 / 40) |
|---|---:|---:|---:|---:|---:|---:|---:|
| office/seq-07 | 4 | 16 | 0.026 | 5.16 | 76.11 | 0.95 | 100.000 / 100.000 / 100.000 |
| office/seq-07 | 20 | 80 | 0.141 | 21.24 | 45.31 | 4.59 | 100.000 / 100.000 / 100.000 |
| office/seq-07 | 80 | 320 | 0.541 | 51.22 | 17.15 | 8.58 | 100.000 / 100.000 / 100.000 |
| pumpkin/seq-01 | 4 | 16 | 0.024 | 4.14 | 87.96 | 0.39 | 100.000 / 100.000 / 100.000 |
| pumpkin/seq-01 | 20 | 80 | 0.086 | 15.55 | 66.69 | 0.76 | 100.000 / 100.000 / 100.000 |
| pumpkin/seq-01 | 80 | 320 | 0.579 | 43.31 | 39.05 | 4.91 | 100.000 / 100.000 / 100.000 |
| redkitchen/seq-03 | 4 | 16 | 0.033 | 1.50 | 91.40 | 0.83 | 100.000 / 100.000 / 100.000 |
| redkitchen/seq-03 | 20 | 80 | 0.149 | 8.07 | 75.07 | 1.80 | 100.000 / 100.000 / 100.000 |
| redkitchen/seq-03 | 80 | 320 | 0.668 | 25.02 | 45.08 | 4.93 | 100.000 / 100.000 / 100.000 |
| stairs/seq-01 | 4 | 16 | 0.055 | 1.32 | 92.22 | 0.41 | 100.000 / 100.000 / 100.000 |
| stairs/seq-01 | 20 | 80 | 0.198 | 3.54 | 72.79 | 0.62 | 100.000 / 100.000 / 100.000 |
| stairs/seq-01 | 80 | 320 | 0.834 | 14.19 | 31.86 | 3.33 | 100.000 / 100.000 / 100.000 |

## GPU time, memory and censoring

Time and memory medians use completed physical jobs. Scene time excludes checkpoint loading and cold time includes it. Torch allocator peaks are in GiB. Frozen supplied resource values include the shared forward and its own readout. The physical attempt ledger counts the frozen job once. Watchdog timeouts are right-censored deployment observations with no geometry score. The last logged step is zero-based and records a loss printed before backward and Adam. CPU scoring time is separate.

| Method | Stride | Completed | Scene s | Cold s | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| FrozenVGGT | 4 | 4/4 | 2.28 | 23.27 | 5.12 | 5.21 |
| FrozenSupplied | 4 | 4/4 | 2.34 | 23.33 | 5.12 | 5.21 |
| TCO10 | 4 | 4/4 | 17.91 | 38.74 | 6.29 | 6.42 |
| TCO40 | 4 | 4/4 | 44.44 | 65.18 | 6.29 | 6.44 |
| FrozenVGGT | 20 | 4/4 | 2.33 | 23.75 | 5.12 | 5.21 |
| FrozenSupplied | 20 | 4/4 | 2.41 | 23.82 | 5.12 | 5.21 |
| TCO10 | 20 | 4/4 | 17.84 | 38.82 | 6.29 | 6.42 |
| TCO40 | 20 | 4/4 | 45.02 | 65.90 | 6.29 | 6.44 |
| FrozenVGGT | 80 | 4/4 | 2.74 | 23.56 | 5.12 | 5.21 |
| FrozenSupplied | 80 | 4/4 | 2.81 | 23.63 | 5.12 | 5.21 |
| TCO10 | 80 | 4/4 | 18.07 | 39.36 | 6.29 | 6.42 |
| TCO40 | 80 | 4/4 | 44.50 | 65.32 | 6.29 | 6.44 |

| Recording | Stride | Physical method | Attempt | Outcome | Occupied budget s | Worker attached s | Occupied s | Last logged step on timeout |
|---|---:|---|---|---|---:|---:|---:|---:|
| office/seq-07 | 4 | FrozenVGGT | attempt01 | completed | 210 | 36.54 | 36.98 | — |
| office/seq-07 | 4 | TCO10 | attempt01 | completed | 210 | 49.86 | 50.29 | — |
| office/seq-07 | 4 | TCO40 | attempt01 | completed | 210 | 76.89 | 77.83 | — |
| office/seq-07 | 20 | FrozenVGGT | attempt01 | completed | 210 | 33.98 | 35.71 | — |
| office/seq-07 | 20 | TCO40 | attempt01 | completed | 210 | 77.14 | 77.60 | — |
| office/seq-07 | 20 | TCO10 | attempt01 | completed | 210 | 52.59 | 53.17 | — |
| office/seq-07 | 80 | FrozenVGGT | attempt01 | completed | 210 | 34.87 | 35.29 | — |
| office/seq-07 | 80 | TCO10 | attempt01 | completed | 210 | 52.97 | 53.41 | — |
| office/seq-07 | 80 | TCO40 | attempt01 | completed | 210 | 80.03 | 80.45 | — |
| pumpkin/seq-01 | 20 | FrozenVGGT | attempt01 | completed | 210 | 34.85 | 35.33 | — |
| pumpkin/seq-01 | 20 | TCO40 | attempt01 | completed | 210 | 80.14 | 80.62 | — |
| pumpkin/seq-01 | 20 | TCO10 | attempt01 | completed | 210 | 49.13 | 49.64 | — |
| pumpkin/seq-01 | 80 | FrozenVGGT | attempt01 | completed | 210 | 33.58 | 34.50 | — |
| pumpkin/seq-01 | 80 | TCO10 | attempt01 | completed | 210 | 49.16 | 49.55 | — |
| pumpkin/seq-01 | 80 | TCO40 | attempt01 | completed | 210 | 76.79 | 77.19 | — |
| pumpkin/seq-01 | 4 | FrozenVGGT | attempt01 | completed | 210 | 32.29 | 32.73 | — |
| pumpkin/seq-01 | 4 | TCO40 | attempt01 | completed | 210 | 76.62 | 77.05 | — |
| pumpkin/seq-01 | 4 | TCO10 | attempt01 | completed | 210 | 50.78 | 51.18 | — |
| redkitchen/seq-03 | 80 | FrozenVGGT | attempt01 | completed | 210 | 32.80 | 33.22 | — |
| redkitchen/seq-03 | 80 | TCO10 | attempt01 | completed | 210 | 50.13 | 50.56 | — |
| redkitchen/seq-03 | 80 | TCO40 | attempt01 | completed | 210 | 76.46 | 76.86 | — |
| redkitchen/seq-03 | 4 | FrozenVGGT | attempt01 | completed | 210 | 33.54 | 33.93 | — |
| redkitchen/seq-03 | 4 | TCO40 | attempt01 | completed | 210 | 76.13 | 76.61 | — |
| redkitchen/seq-03 | 4 | TCO10 | attempt01 | completed | 210 | 50.26 | 50.64 | — |
| redkitchen/seq-03 | 20 | FrozenVGGT | attempt01 | completed | 210 | 34.18 | 34.61 | — |
| redkitchen/seq-03 | 20 | TCO10 | attempt01 | completed | 210 | 49.66 | 50.06 | — |
| redkitchen/seq-03 | 20 | TCO40 | attempt01 | completed | 210 | 74.93 | 75.33 | — |
| stairs/seq-01 | 4 | FrozenVGGT | attempt01 | completed | 210 | 33.18 | 33.63 | — |
| stairs/seq-01 | 4 | TCO40 | attempt01 | completed | 210 | 75.94 | 76.38 | — |
| stairs/seq-01 | 4 | TCO10 | attempt01 | completed | 210 | 49.37 | 49.85 | — |
| stairs/seq-01 | 20 | FrozenVGGT | attempt01 | completed | 210 | 34.33 | 34.82 | — |
| stairs/seq-01 | 20 | TCO10 | attempt01 | completed | 210 | 49.68 | 50.07 | — |
| stairs/seq-01 | 20 | TCO40 | attempt01 | completed | 210 | 75.88 | 76.30 | — |
| stairs/seq-01 | 80 | FrozenVGGT | attempt01 | completed | 210 | 32.88 | 33.27 | — |
| stairs/seq-01 | 80 | TCO40 | attempt01 | completed | 210 | 76.17 | 76.55 | — |
| stairs/seq-01 | 80 | TCO10 | attempt01 | completed | 210 | 49.84 | 50.25 | — |

The sealed model predictions were scored on CPU using the existing five-view benchmark evaluator. It applies Umeyama similarity alignment, then rigid point-to-point ICP with a 0.1 m correspondence threshold. Accuracy and completeness are directed mean nearest-neighbor distances over the registered reference mask. The CPU scorer verifies the input, reference and prediction hashes before evaluating. The GPU jobs receive RGB, camera extrinsics and intrinsics as their data packet. Reference surface and mask are available in the CPU scoring pass.

[Paired spacing gains by recording](paired_spacing_gains.png)

[Post-hoc frozen camera diagnostic](CAMERA_DIAGNOSTIC.md)
