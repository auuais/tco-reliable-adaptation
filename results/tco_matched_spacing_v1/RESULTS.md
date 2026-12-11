# Five-view spacing control on the RTX 3080 (392 × 518)

Physical GPU ledger — 22 completed, 14 timeout. One frozen forward per window provides both readouts.

## Paired spacing effects

The primary TCO40 long-minus-short effect is unavailable because there are no complete recording pairs.

Positive values indicate a larger relative error reduction with wider spacing. Each recording contributes one long-minus-short difference in `100 × (1 − candidate error / reference error)`. Estimates average available recording pairs equally. An unavailable arm removes that recording from the relevant comparison. The primary comparison uses native TCO against frozen VGGT depth placed with the supplied cameras. Four fixed recordings and one seed make this an exploratory test. Each spacing changes the four source frames and the surfaces visible in them, so the five-view estimates together measure the spacing and source-content change.

| Candidate vs reference | Stride contrast | Endpoint | office/seq-07 | pumpkin/seq-01 | redkitchen/seq-03 | stairs/seq-01 | Mean pp | Pairs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| TCO10 vs FrozenSupplied | 20 − 4 | Accuracy | — | 1.97 | -0.25 | -2.36 | -0.21 | 3/4 |
| TCO10 vs FrozenSupplied | 80 − 4 | Accuracy | — | — | — | 0.90 | 0.90 | 1/4 |
| TCO10 vs FrozenSupplied | 20 − 4 | Completeness | — | -7.49 | 3.04 | 5.34 | 0.30 | 3/4 |
| TCO10 vs FrozenSupplied | 80 − 4 | Completeness | — | — | — | 4.41 | 4.41 | 1/4 |
| TCO10 vs FrozenSupplied | 20 − 4 | Center depth shape | — | 0.78 | -10.25 | 9.33 | -0.05 | 3/4 |
| TCO10 vs FrozenSupplied | 80 − 4 | Center depth shape | — | — | — | -0.59 | -0.59 | 1/4 |
| TCO40 vs FrozenSupplied | 20 − 4 | Accuracy | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenSupplied | 80 − 4 | Accuracy | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenSupplied | 20 − 4 | Completeness | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenSupplied | 80 − 4 | Completeness | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenSupplied | 20 − 4 | Center depth shape | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenSupplied | 80 − 4 | Center depth shape | — | — | — | — | — | 0/4 |
| TCO10 vs FrozenVGGT | 20 − 4 | Accuracy | — | 8.47 | -7.54 | 1.55 | 0.82 | 3/4 |
| TCO10 vs FrozenVGGT | 80 − 4 | Accuracy | — | — | — | 6.07 | 6.07 | 1/4 |
| TCO10 vs FrozenVGGT | 20 − 4 | Completeness | — | 16.49 | 10.17 | 0.85 | 9.17 | 3/4 |
| TCO10 vs FrozenVGGT | 80 − 4 | Completeness | — | — | — | 0.05 | 0.05 | 1/4 |
| TCO10 vs FrozenVGGT | 20 − 4 | Center depth shape | — | 0.78 | -10.25 | 9.33 | -0.05 | 3/4 |
| TCO10 vs FrozenVGGT | 80 − 4 | Center depth shape | — | — | — | -0.59 | -0.59 | 1/4 |
| TCO40 vs FrozenVGGT | 20 − 4 | Accuracy | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenVGGT | 80 − 4 | Accuracy | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenVGGT | 20 − 4 | Completeness | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenVGGT | 80 − 4 | Completeness | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenVGGT | 20 − 4 | Center depth shape | — | — | — | — | — | 0/4 |
| TCO40 vs FrozenVGGT | 80 − 4 | Center depth shape | — | — | — | — | — | 0/4 |

## Frozen camera placement and adaptation gains

Values are mean paired relative error reductions across available recordings. Parentheses give the pair count and the count with more than 5% worsening, in that order. The JSON also records the range and each recording's gain. The TCO40 vs TCO10 rows measure the additional benefit of 30 optimizer updates.

| Candidate vs reference | Stride | Accuracy % | Completeness % | Center depth shape % |
|---|---:|---:|---:|---:|
| FrozenSupplied vs FrozenVGGT | 4 | -4.23 (4, 2) | 2.37 (4, 1) | 0.00 (4, 0) |
| FrozenSupplied vs FrozenVGGT | 20 | -0.34 (4, 0) | 14.25 (4, 0) | 0.00 (4, 0) |
| FrozenSupplied vs FrozenVGGT | 80 | -7.59 (4, 2) | 3.68 (4, 0) | 0.00 (4, 0) |
| TCO10 vs FrozenSupplied | 4 | 1.56 (3, 0) | -2.72 (3, 2) | 5.29 (3, 0) |
| TCO10 vs FrozenSupplied | 20 | 1.36 (3, 0) | -2.42 (3, 0) | 5.24 (3, 1) |
| TCO10 vs FrozenSupplied | 80 | 3.51 (1, 0) | -0.68 (1, 0) | 4.25 (1, 0) |
| TCO40 vs FrozenSupplied | 4 | — (0, 0) | — (0, 0) | — (0, 0) |
| TCO40 vs FrozenSupplied | 20 | 1.85 (2, 0) | 0.18 (2, 0) | 21.99 (2, 0) |
| TCO40 vs FrozenSupplied | 80 | -0.84 (1, 0) | -0.80 (1, 0) | 17.28 (1, 0) |
| TCO10 vs FrozenVGGT | 4 | -0.94 (3, 0) | -0.50 (3, 0) | 5.29 (3, 0) |
| TCO10 vs FrozenVGGT | 20 | -0.12 (3, 1) | 8.67 (3, 0) | 5.24 (3, 1) |
| TCO10 vs FrozenVGGT | 80 | 4.06 (1, 0) | 1.22 (1, 0) | 4.25 (1, 0) |
| TCO40 vs FrozenVGGT | 4 | — (0, 0) | — (0, 0) | — (0, 0) |
| TCO40 vs FrozenVGGT | 20 | -0.83 (2, 0) | 8.11 (2, 0) | 21.99 (2, 0) |
| TCO40 vs FrozenVGGT | 80 | -0.26 (1, 0) | 1.11 (1, 0) | 17.28 (1, 0) |
| TCO40 vs TCO10 | 4 | — (0, 0) | — (0, 0) | — (0, 0) |
| TCO40 vs TCO10 | 20 | 3.14 (2, 0) | 1.58 (2, 0) | 18.34 (2, 0) |
| TCO40 vs TCO10 | 80 | -4.50 (1, 0) | -0.12 (1, 0) | 13.61 (1, 0) |

## Absolute errors

| Recording | Stride | Method | Status | Accuracy mm | Completeness mm | Center depth shape |
|---|---:|---|---|---:|---:|---:|
| office/seq-07 | 4 | FrozenVGGT | completed | 22.18 | 31.28 | 0.0269 |
| office/seq-07 | 4 | FrozenSupplied | completed | 24.17 | 30.09 | 0.0269 |
| office/seq-07 | 4 | TCO10 | timeout | — | — | — |
| office/seq-07 | 4 | TCO40 | timeout | — | — | — |
| office/seq-07 | 20 | FrozenVGGT | completed | 22.57 | 32.27 | 0.0209 |
| office/seq-07 | 20 | FrozenSupplied | completed | 21.93 | 24.23 | 0.0209 |
| office/seq-07 | 20 | TCO40 | timeout | — | — | — |
| office/seq-07 | 20 | TCO10 | timeout | — | — | — |
| office/seq-07 | 80 | FrozenVGGT | completed | 32.05 | 39.73 | 0.0283 |
| office/seq-07 | 80 | FrozenSupplied | completed | 33.46 | 37.23 | 0.0283 |
| office/seq-07 | 80 | TCO10 | timeout | — | — | — |
| office/seq-07 | 80 | TCO40 | timeout | — | — | — |
| pumpkin/seq-01 | 20 | FrozenVGGT | completed | 32.99 | 25.14 | 0.0144 |
| pumpkin/seq-01 | 20 | FrozenSupplied | completed | 32.56 | 21.06 | 0.0144 |
| pumpkin/seq-01 | 20 | TCO40 | timeout | — | — | — |
| pumpkin/seq-01 | 20 | TCO10 | completed | 30.34 | 21.97 | 0.0129 |
| pumpkin/seq-01 | 80 | FrozenVGGT | completed | 36.09 | 30.60 | 0.0133 |
| pumpkin/seq-01 | 80 | FrozenSupplied | completed | 42.53 | 29.71 | 0.0133 |
| pumpkin/seq-01 | 80 | TCO10 | timeout | — | — | — |
| pumpkin/seq-01 | 80 | TCO40 | timeout | — | — | — |
| pumpkin/seq-01 | 4 | FrozenVGGT | completed | 24.19 | 18.16 | 0.0231 |
| pumpkin/seq-01 | 4 | FrozenSupplied | completed | 25.52 | 19.48 | 0.0231 |
| pumpkin/seq-01 | 4 | TCO40 | timeout | — | — | — |
| pumpkin/seq-01 | 4 | TCO10 | completed | 24.29 | 18.87 | 0.0210 |
| redkitchen/seq-03 | 80 | FrozenVGGT | completed | 48.37 | 29.74 | 0.0128 |
| redkitchen/seq-03 | 80 | FrozenSupplied | completed | 52.57 | 28.65 | 0.0128 |
| redkitchen/seq-03 | 80 | TCO10 | timeout | — | — | — |
| redkitchen/seq-03 | 80 | TCO40 | timeout | — | — | — |
| redkitchen/seq-03 | 4 | FrozenVGGT | completed | 25.23 | 22.30 | 0.0129 |
| redkitchen/seq-03 | 4 | FrozenSupplied | completed | 24.65 | 20.74 | 0.0129 |
| redkitchen/seq-03 | 4 | TCO40 | timeout | — | — | — |
| redkitchen/seq-03 | 4 | TCO10 | completed | 25.33 | 22.03 | 0.0127 |
| redkitchen/seq-03 | 20 | FrozenVGGT | completed | 23.61 | 19.95 | 0.0122 |
| redkitchen/seq-03 | 20 | FrozenSupplied | completed | 24.74 | 17.14 | 0.0122 |
| redkitchen/seq-03 | 20 | TCO10 | completed | 25.48 | 17.68 | 0.0132 |
| redkitchen/seq-03 | 20 | TCO40 | completed | 24.06 | 17.10 | 0.0093 |
| stairs/seq-01 | 4 | FrozenVGGT | completed | 15.66 | 35.59 | 0.0140 |
| stairs/seq-01 | 4 | FrozenSupplied | completed | 16.41 | 33.47 | 0.0140 |
| stairs/seq-01 | 4 | TCO40 | timeout | — | — | — |
| stairs/seq-01 | 4 | TCO10 | completed | 15.98 | 35.17 | 0.0133 |
| stairs/seq-01 | 20 | FrozenVGGT | completed | 19.63 | 45.78 | 0.0126 |
| stairs/seq-01 | 20 | FrozenSupplied | completed | 19.77 | 44.97 | 0.0126 |
| stairs/seq-01 | 20 | TCO10 | completed | 19.72 | 44.86 | 0.0108 |
| stairs/seq-01 | 20 | TCO40 | completed | 19.58 | 44.91 | 0.0101 |
| stairs/seq-01 | 80 | FrozenVGGT | completed | 35.08 | 54.80 | 0.0135 |
| stairs/seq-01 | 80 | FrozenSupplied | completed | 34.87 | 53.76 | 0.0135 |
| stairs/seq-01 | 80 | TCO40 | completed | 35.17 | 54.19 | 0.0111 |
| stairs/seq-01 | 80 | TCO10 | completed | 33.65 | 54.13 | 0.0129 |

## Capture geometry and prediction diagnostics

Depth-consistent overlap is a reference-only diagnostic. Frozen rotation disagreement is the mean angular error of the four predicted cameras relative to the center camera, compared with the supplied relative rotations. Center depth shape is the median absolute log-depth residual from the median log ratio on identical GT-valid positive-depth center pixels. The median removes scalar depth differences. This endpoint requires every pixel in the fixed mask to have a positive prediction. It uses the exported depth before any surface alignment.

| Recording | Stride | Span frames | Mean center baseline m | Mean center rotation ° | Mean overlap % | Frozen rotation error ° | Center coverage % (frozen / 10 / 40) |
|---|---:|---:|---:|---:|---:|---:|---:|
| office/seq-07 | 4 | 16 | 0.026 | 5.16 | 76.11 | 0.47 | 100.000 / — / — |
| office/seq-07 | 20 | 80 | 0.141 | 21.24 | 45.31 | 2.15 | 100.000 / — / — |
| office/seq-07 | 80 | 320 | 0.541 | 51.22 | 17.15 | 4.94 | 100.000 / — / — |
| pumpkin/seq-01 | 4 | 16 | 0.024 | 4.14 | 87.96 | 0.27 | 100.000 / 100.000 / — |
| pumpkin/seq-01 | 20 | 80 | 0.086 | 15.55 | 66.69 | 1.49 | 100.000 / 100.000 / — |
| pumpkin/seq-01 | 80 | 320 | 0.579 | 43.31 | 39.05 | 4.65 | 100.000 / — / — |
| redkitchen/seq-03 | 4 | 16 | 0.033 | 1.50 | 91.40 | 0.32 | 100.000 / 100.000 / — |
| redkitchen/seq-03 | 20 | 80 | 0.149 | 8.07 | 75.07 | 1.19 | 100.000 / 100.000 / 100.000 |
| redkitchen/seq-03 | 80 | 320 | 0.668 | 25.02 | 45.08 | 3.18 | 100.000 / — / — |
| stairs/seq-01 | 4 | 16 | 0.055 | 1.32 | 92.22 | 0.21 | 100.000 / 100.000 / — |
| stairs/seq-01 | 20 | 80 | 0.198 | 3.54 | 72.79 | 0.70 | 100.000 / 100.000 / 100.000 |
| stairs/seq-01 | 80 | 320 | 0.834 | 14.19 | 31.86 | 1.86 | 100.000 / 100.000 / 100.000 |

## GPU time, memory and censoring

Time and memory medians use completed physical jobs. Scene time excludes checkpoint loading and cold time includes it. Torch allocator peaks are in GiB. Frozen supplied resource values include the shared forward and its own readout. The physical attempt ledger counts the frozen job once. Watchdog timeouts are right-censored deployment observations with no geometry score. The last logged step is zero-based and records a loss printed before backward and Adam. CPU scoring time is separate.

| Method | Stride | Completed | Scene s | Cold s | Peak allocated GiB | Peak reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| FrozenVGGT | 4 | 4/4 | 2.78 | 24.06 | 6.51 | 6.75 |
| FrozenSupplied | 4 | 4/4 | 2.91 | 24.19 | 6.51 | 6.75 |
| TCO10 | 4 | 3/4 | 44.63 | 66.18 | 7.82 | 8.55 |
| TCO40 | 4 | 0/4 | — | — | — | — |
| FrozenVGGT | 20 | 4/4 | 2.79 | 24.70 | 6.51 | 6.75 |
| FrozenSupplied | 20 | 4/4 | 2.87 | 24.77 | 6.51 | 6.75 |
| TCO10 | 20 | 3/4 | 26.47 | 47.60 | 7.82 | 8.55 |
| TCO40 | 20 | 2/4 | 78.41 | 99.30 | 7.82 | 8.71 |
| FrozenVGGT | 80 | 4/4 | 2.73 | 24.06 | 6.51 | 6.75 |
| FrozenSupplied | 80 | 4/4 | 2.80 | 24.13 | 6.51 | 6.75 |
| TCO10 | 80 | 1/4 | 25.10 | 45.24 | 7.82 | 8.51 |
| TCO40 | 80 | 1/4 | 77.40 | 98.05 | 7.82 | 8.73 |

| Recording | Stride | Physical method | Attempt | Outcome | Occupied budget s | Worker attached s | Occupied s | Last logged step on timeout |
|---|---:|---|---|---|---:|---:|---:|---:|
| office/seq-07 | 4 | FrozenVGGT | attempt01 | completed | 210 | 38.62 | 39.03 | — |
| office/seq-07 | 4 | TCO10 | attempt01 | timeout | 210 | 179.81 | 180.62 | 7 |
| office/seq-07 | 4 | TCO40 | attempt01 | timeout | 210 | 179.71 | 180.60 | 10 |
| office/seq-07 | 20 | FrozenVGGT | attempt01 | completed | 210 | 38.71 | 39.16 | — |
| office/seq-07 | 20 | TCO40 | attempt01 | timeout | 210 | 179.42 | 180.60 | 3 |
| office/seq-07 | 20 | TCO10 | attempt01 | timeout | 210 | 179.74 | 180.67 | 7 |
| office/seq-07 | 80 | FrozenVGGT | attempt01 | completed | 210 | 36.98 | 38.78 | — |
| office/seq-07 | 80 | TCO10 | attempt01 | timeout | 210 | 179.75 | 180.73 | 3 |
| office/seq-07 | 80 | TCO40 | attempt01 | timeout | 210 | 179.05 | 181.20 | 3 |
| pumpkin/seq-01 | 20 | FrozenVGGT | attempt01 | completed | 210 | 35.67 | 36.12 | — |
| pumpkin/seq-01 | 20 | TCO40 | attempt01 | timeout | 210 | 179.79 | 180.58 | 12 |
| pumpkin/seq-01 | 20 | TCO10 | attempt01 | completed | 210 | 69.81 | 70.25 | — |
| pumpkin/seq-01 | 80 | FrozenVGGT | attempt01 | completed | 210 | 35.70 | 36.62 | — |
| pumpkin/seq-01 | 80 | TCO10 | attempt01 | timeout | 210 | 179.42 | 180.63 | 3 |
| pumpkin/seq-01 | 80 | TCO40 | attempt01 | timeout | 210 | 179.77 | 180.62 | 3 |
| pumpkin/seq-01 | 4 | FrozenVGGT | attempt01 | completed | 210 | 35.68 | 36.09 | — |
| pumpkin/seq-01 | 4 | TCO40 | attempt01 | timeout | 210 | 179.80 | 180.62 | 16 |
| pumpkin/seq-01 | 4 | TCO10 | attempt01 | completed | 210 | 70.62 | 71.03 | — |
| redkitchen/seq-03 | 80 | FrozenVGGT | attempt01 | completed | 210 | 36.22 | 36.62 | — |
| redkitchen/seq-03 | 80 | TCO10 | attempt01 | timeout | 210 | 179.73 | 180.62 | 6 |
| redkitchen/seq-03 | 80 | TCO40 | attempt01 | timeout | 210 | 179.77 | 180.59 | 6 |
| redkitchen/seq-03 | 4 | FrozenVGGT | attempt01 | completed | 210 | 36.16 | 36.64 | — |
| redkitchen/seq-03 | 4 | TCO40 | attempt01 | timeout | 210 | 179.81 | 180.64 | 7 |
| redkitchen/seq-03 | 4 | TCO10 | attempt01 | completed | 210 | 129.28 | 129.71 | — |
| redkitchen/seq-03 | 20 | FrozenVGGT | attempt01 | completed | 210 | 35.23 | 35.70 | — |
| redkitchen/seq-03 | 20 | TCO10 | attempt01 | completed | 210 | 61.59 | 62.10 | — |
| redkitchen/seq-03 | 20 | TCO40 | attempt01 | completed | 210 | 111.76 | 112.15 | — |
| stairs/seq-01 | 4 | FrozenVGGT | attempt01 | completed | 210 | 35.93 | 36.51 | — |
| stairs/seq-01 | 4 | TCO40 | attempt01 | timeout | 210 | 179.72 | 180.67 | 27 |
| stairs/seq-01 | 4 | TCO10 | attempt01 | completed | 210 | 79.53 | 79.94 | — |
| stairs/seq-01 | 20 | FrozenVGGT | attempt01 | completed | 210 | 35.54 | 35.94 | — |
| stairs/seq-01 | 20 | TCO10 | attempt01 | completed | 210 | 59.83 | 60.21 | — |
| stairs/seq-01 | 20 | TCO40 | attempt01 | completed | 210 | 111.60 | 112.01 | — |
| stairs/seq-01 | 80 | FrozenVGGT | attempt01 | completed | 210 | 35.19 | 35.62 | — |
| stairs/seq-01 | 80 | TCO40 | attempt01 | completed | 210 | 111.68 | 112.07 | — |
| stairs/seq-01 | 80 | TCO10 | attempt01 | completed | 210 | 57.89 | 58.29 | — |

The sealed model predictions were scored on CPU using the existing five-view benchmark evaluator. It applies Umeyama similarity alignment, then rigid point-to-point ICP with a 0.1 m correspondence threshold. Accuracy and completeness are directed mean nearest-neighbor distances over the registered reference mask. The CPU scorer verifies the input, reference and prediction hashes before evaluating. The GPU jobs receive RGB, camera extrinsics and intrinsics as their data packet. Reference surface and mask are available in the CPU scoring pass.

[Paired spacing gains by recording](paired_spacing_gains.png)

[Post-hoc frozen camera diagnostic](../tco_matched_spacing_294_v1/CAMERA_DIAGNOSTIC.md)
