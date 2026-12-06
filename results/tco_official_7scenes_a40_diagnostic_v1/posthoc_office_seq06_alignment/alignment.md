# Post-hoc A40 alignment diagnostic for Office seq-06

Office seq-06 was selected after observing the complete 10-update panel because both errors had their largest absolute increase on this recording. The GPU model optimized using RGB and camera priors. Ground-truth depth and points were loaded after prediction export for evaluation. The before-ICP stage uses the official sequence-wide Umeyama transform and the same reference-valid pixels as the benchmark. The after-ICP stage reuses each score’s recorded ICP transform and reproduces both official distance directions.

| Recording | Arm | Accuracy before → after ICP, mm | Completeness before → after ICP, mm | Corresponding-pixel RMS global Sim(3) → global Sim(3)+ICP → separate Sim(3), mm |
|---|---|---:|---:|---:|
| office/seq-06 | TCO10 | 111.00 → 108.63 | 128.06 → 138.24 | 389.04 → 402.76 → 104.46 |
| office/seq-06 | PackedStorage10 | 217.45 → 175.34 | 351.85 → 340.11 | 826.07 → 848.80 → 96.87 |

## Where the 10-update gap appears

- office/seq-06, frame 800. Global RMS rises from 285.15 to 1082.57 mm. Separate-fit RMS changes from 83.30 to 83.50 mm.

## Per-view corresponding-pixel residuals

Separate fits use one similarity transform per view and minimize squared point residuals. A reduction indicates variation across views that a sequence-wide similarity cannot absorb. The separate fits are diagnostic only. Their differences can reflect predicted camera, depth, or both. The point maps alone cannot distinguish those sources.

| Recording | Arm | Frame | Valid pixels | Global RMS / median / p90, mm | Post-ICP RMS / median / p90, mm | Separate-fit RMS / median / p90, mm | Separate/global scale |
|---|---|---:|---:|---:|---:|---:|---:|
| office/seq-06 | TCO10 | 0 | 146744 | 181.53 / 166.77 / 216.71 | 161.45 / 144.43 / 188.36 | 73.42 / 26.32 / 66.97 | 1.074 |
| office/seq-06 | TCO10 | 200 | 158257 | 388.83 / 383.88 / 477.09 | 450.94 / 442.73 / 546.48 | 62.06 / 35.07 / 96.33 | 1.056 |
| office/seq-06 | TCO10 | 400 | 123239 | 498.29 / 476.84 / 689.05 | 473.30 / 442.39 / 670.82 | 85.64 / 33.77 / 86.39 | 1.081 |
| office/seq-06 | TCO10 | 600 | 131236 | 523.34 / 510.46 / 687.48 | 544.50 / 543.07 / 699.84 | 183.17 / 44.91 / 189.06 | 1.067 |
| office/seq-06 | TCO10 | 800 | 151762 | 285.15 / 263.91 / 396.24 | 290.99 / 256.60 / 454.52 | 83.30 / 46.63 / 93.27 | 1.118 |
| office/seq-06 | PackedStorage10 | 0 | 146744 | 585.26 / 570.60 / 777.68 | 487.35 / 467.69 / 660.33 | 69.79 / 21.26 / 53.00 | 1.510 |
| office/seq-06 | PackedStorage10 | 200 | 158257 | 723.59 / 709.18 / 908.80 | 843.06 / 819.14 / 1048.48 | 54.39 / 29.18 / 82.37 | 1.545 |
| office/seq-06 | PackedStorage10 | 400 | 123239 | 654.03 / 656.62 / 747.19 | 638.07 / 641.00 / 738.35 | 79.75 / 30.63 / 77.20 | 1.408 |
| office/seq-06 | PackedStorage10 | 600 | 131236 | 962.76 / 810.98 / 1375.29 | 936.24 / 751.67 / 1381.46 | 166.77 / 49.95 / 173.51 | 1.423 |
| office/seq-06 | PackedStorage10 | 800 | 151762 | 1082.57 / 1002.72 / 1570.73 | 1147.64 / 1060.17 / 1587.75 | 83.50 / 42.93 / 103.98 | 1.375 |
