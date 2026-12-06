# A40 pilot alignment diagnostic

These CPU measurements use the eight sealed pilot predictions. The GPU model optimized using RGB and camera priors. Ground-truth depth and points were loaded after prediction export for evaluation. The before-ICP stage uses the official sequence-wide Umeyama transform and the same reference-valid pixels as the benchmark. The after-ICP stage reuses each score’s recorded ICP transform and reproduces both official distance directions.

| Recording | Arm | Accuracy before → after ICP, mm | Completeness before → after ICP, mm | Corresponding-pixel RMS global Sim(3) → global Sim(3)+ICP → separate Sim(3), mm |
|---|---|---:|---:|---:|
| office/seq-07 | TCO10 | 23.27 → 21.31 | 29.73 → 27.41 | 152.45 → 154.98 → 137.19 |
| office/seq-07 | PackedStorage10 | 55.64 → 48.26 | 56.93 → 41.37 | 197.09 → 243.58 → 138.76 |
| office/seq-07 | TCO40 | 18.49 → 17.94 | 24.59 → 23.71 | 134.68 → 135.27 → 127.85 |
| office/seq-07 | PackedStorage40 | 22.99 → 21.96 | 27.75 → 26.51 | 139.80 → 141.27 → 124.88 |
| stairs/seq-01 | TCO10 | 66.86 → 45.10 | 86.67 → 72.03 | 395.91 → 407.02 → 373.59 |
| stairs/seq-01 | PackedStorage10 | 105.23 → 99.78 | 131.94 → 136.02 | 463.49 → 490.67 → 374.42 |
| stairs/seq-01 | TCO40 | 73.85 → 52.26 | 154.01 → 139.77 | 414.35 → 425.66 → 345.85 |
| stairs/seq-01 | PackedStorage40 | 80.27 → 61.06 | 95.04 → 77.28 | 384.79 → 394.47 → 356.00 |

## Where the 10-update gap appears

PackedStorage’s error is already higher after the global similarity fit on both recordings. ICP narrows the gap in Office and widens it in Stairs. Independent view fits remove most of the PackedStorage increase in corresponding-pixel RMS on both recordings.

- office/seq-07, frame 800. Global RMS rises from 101.31 to 218.24 mm. Separate-fit RMS changes from 83.76 to 81.55 mm.
- stairs/seq-01, frame 0. Global RMS rises from 118.96 to 327.27 mm. Separate-fit RMS changes from 97.69 to 104.01 mm.

## Per-view corresponding-pixel residuals

Separate fits use one similarity transform per view and minimize squared point residuals. A reduction indicates variation across views that a sequence-wide similarity cannot absorb. The separate fits are diagnostic only. Their differences can reflect predicted camera, depth, or both. The point maps alone cannot distinguish those sources.

| Recording | Arm | Frame | Valid pixels | Global RMS / median / p90, mm | Post-ICP RMS / median / p90, mm | Separate-fit RMS / median / p90, mm | Separate/global scale |
|---|---|---:|---:|---:|---:|---:|---:|
| office/seq-07 | TCO10 | 0 | 133045 | 241.69 / 62.39 / 152.34 | 240.14 / 62.55 / 143.32 | 233.91 / 65.68 / 125.99 | 0.993 |
| office/seq-07 | TCO10 | 200 | 150821 | 121.75 / 86.80 / 130.87 | 130.10 / 103.69 / 135.82 | 80.99 / 24.38 / 74.09 | 0.998 |
| office/seq-07 | TCO10 | 400 | 148076 | 116.58 / 43.86 / 124.05 | 118.11 / 49.85 / 127.55 | 106.95 / 40.41 / 96.10 | 1.003 |
| office/seq-07 | TCO10 | 600 | 149611 | 150.05 / 70.60 / 134.22 | 148.88 / 68.49 / 130.16 | 134.05 / 44.38 / 98.74 | 1.025 |
| office/seq-07 | TCO10 | 800 | 144345 | 101.31 / 61.13 / 112.47 | 112.55 / 76.31 / 122.34 | 83.76 / 26.03 / 71.87 | 0.978 |
| office/seq-07 | PackedStorage10 | 0 | 133045 | 264.36 / 121.33 / 216.47 | 247.18 / 90.73 / 143.07 | 234.67 / 66.65 / 127.77 | 0.958 |
| office/seq-07 | PackedStorage10 | 200 | 150821 | 155.47 / 133.85 / 179.57 | 124.47 / 101.24 / 125.97 | 86.11 / 30.70 / 89.00 | 0.969 |
| office/seq-07 | PackedStorage10 | 400 | 148076 | 134.94 / 88.37 / 166.14 | 131.60 / 89.34 / 138.57 | 109.95 / 51.20 / 113.71 | 0.968 |
| office/seq-07 | PackedStorage10 | 600 | 149611 | 194.89 / 129.35 / 230.31 | 151.57 / 60.48 / 134.82 | 136.33 / 49.30 / 110.63 | 0.998 |
| office/seq-07 | PackedStorage10 | 800 | 144345 | 218.24 / 181.97 / 302.84 | 429.28 / 427.22 / 583.13 | 81.55 / 31.59 / 71.29 | 0.913 |
| office/seq-07 | TCO40 | 0 | 133045 | 231.02 / 60.37 / 144.57 | 231.27 / 62.82 / 142.19 | 225.00 / 60.40 / 116.37 | 0.994 |
| office/seq-07 | TCO40 | 200 | 150821 | 84.38 / 46.30 / 89.75 | 83.88 / 49.02 / 85.77 | 68.89 / 18.45 / 62.04 | 1.007 |
| office/seq-07 | TCO40 | 400 | 148076 | 102.50 / 36.06 / 99.30 | 102.93 / 32.39 / 105.40 | 96.66 / 34.75 / 79.95 | 0.998 |
| office/seq-07 | TCO40 | 600 | 149611 | 125.87 / 45.84 / 103.95 | 126.05 / 46.25 / 102.30 | 121.00 / 38.38 / 84.08 | 1.015 |
| office/seq-07 | TCO40 | 800 | 144345 | 85.96 / 44.00 / 78.86 | 89.59 / 51.23 / 83.67 | 76.30 / 23.73 / 60.56 | 0.970 |
| office/seq-07 | PackedStorage40 | 0 | 133045 | 235.82 / 107.74 / 157.33 | 238.87 / 111.37 / 172.92 | 220.21 / 55.96 / 110.25 | 1.024 |
| office/seq-07 | PackedStorage40 | 200 | 150821 | 91.41 / 56.58 / 118.95 | 91.22 / 58.58 / 112.43 | 69.16 / 18.93 / 59.29 | 1.031 |
| office/seq-07 | PackedStorage40 | 400 | 148076 | 107.74 / 55.40 / 125.38 | 108.70 / 51.55 / 129.94 | 93.30 / 34.17 / 77.24 | 1.026 |
| office/seq-07 | PackedStorage40 | 600 | 149611 | 129.18 / 56.60 / 121.91 | 125.53 / 60.01 / 107.32 | 115.27 / 36.82 / 78.82 | 1.036 |
| office/seq-07 | PackedStorage40 | 800 | 144345 | 95.37 / 64.62 / 93.80 | 103.06 / 74.23 / 104.19 | 77.66 / 26.72 / 66.46 | 0.972 |
| stairs/seq-01 | TCO10 | 0 | 150453 | 118.96 / 80.39 / 118.66 | 119.31 / 74.13 / 126.74 | 97.69 / 37.57 / 86.33 | 0.955 |
| stairs/seq-01 | TCO10 | 200 | 131680 | 253.99 / 169.92 / 321.19 | 259.36 / 182.16 / 313.82 | 185.89 / 32.49 / 83.44 | 0.878 |
| stairs/seq-01 | TCO10 | 400 | 148944 | 618.32 / 137.34 / 1172.48 | 636.88 / 110.34 / 1142.34 | 603.12 / 220.56 / 1159.13 | 1.032 |
| stairs/seq-01 | PackedStorage10 | 0 | 150453 | 327.27 / 291.75 / 445.86 | 399.69 / 388.19 / 516.93 | 104.01 / 46.40 / 107.27 | 0.733 |
| stairs/seq-01 | PackedStorage10 | 200 | 131680 | 306.12 / 255.13 / 312.07 | 321.81 / 279.29 / 310.94 | 180.45 / 25.82 / 98.77 | 1.054 |
| stairs/seq-01 | PackedStorage10 | 400 | 148944 | 656.28 / 130.22 / 1260.50 | 666.24 / 48.18 / 1312.22 | 605.00 / 222.49 / 1169.94 | 1.268 |
| stairs/seq-01 | TCO40 | 0 | 150453 | 207.41 / 138.56 / 355.62 | 209.32 / 123.56 / 373.86 | 105.68 / 44.60 / 116.47 | 1.218 |
| stairs/seq-01 | TCO40 | 200 | 131680 | 253.09 / 157.42 / 293.58 | 238.79 / 131.69 / 258.78 | 186.71 / 38.84 / 104.63 | 1.238 |
| stairs/seq-01 | TCO40 | 400 | 148944 | 629.93 / 318.16 / 1185.55 | 655.53 / 283.66 / 1284.67 | 551.44 / 210.52 / 878.10 | 1.606 |
| stairs/seq-01 | PackedStorage40 | 0 | 150453 | 157.68 / 127.39 / 203.64 | 150.13 / 120.99 / 191.05 | 85.80 / 37.18 / 84.06 | 0.876 |
| stairs/seq-01 | PackedStorage40 | 200 | 131680 | 245.13 / 158.96 / 277.82 | 245.26 / 152.93 / 272.59 | 189.12 / 34.49 / 91.23 | 0.851 |
| stairs/seq-01 | PackedStorage40 | 400 | 148944 | 591.85 / 152.27 / 1033.16 | 611.88 / 152.18 / 1077.21 | 572.50 / 217.29 / 891.67 | 1.018 |
