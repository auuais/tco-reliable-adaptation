# Camera-only swaps on the matched five-view spacing panels

The CPU re-readout holds each archived TCO depth map fixed. The four arms use its native cameras, supplied intrinsics only, supplied world-to-camera extrinsics only, or both supplied camera components. The pose swap uses the full supplied rotations and translations and scales axial depth by a median supplied-to-predicted camera-center distance ratio. The intrinsics swap includes focal lengths and principal point. FrozenSupplied uses frozen model depth with supplied camera matrices. The same registered reference surface and mask, similarity alignment and rigid ICP scorer are used for every arm. The scorer uses seed 7 and a 0.1 m ICP correspondence threshold.

Accuracy and completeness are directed mean nearest-neighbor errors in millimeters. Each gain is `100 × (1 − candidate error / reference error)`, calculated within a window. Positive values favor the candidate. Each stride gives equal weight to its available recordings. The complete 224 × 294 aggregate gives equal weight to all 12 recording–stride windows. The 392 × 518 aggregate averages available windows and describes only completed jobs. A missing score removes the window from the comparison. Counts use strict thresholds and check both surface endpoints within the same window.

The primary contrast compares both-supplied TCO to FrozenSupplied. These readouts share the supplied cameras and each uses a scale from its own predicted camera trajectory. The contrast assesses the value of the adapted depth at readout, including this scale estimate.

The camera swaps measure effects at readout for the archived depths and these five-view windows. Stride changes both the baseline and the four source images. This is a post-hoc analysis of the earlier spacing panels, with the swap analysis defined before running the CPU rescoring. The analysis uses four historically exposed recordings and one seed. The replay used CPU and $0 in rented compute.

[Registered analysis plan](../../docs/TCO_SPACING_CAMERA_SWAPS.md)

## 224 × 294

**TCO10, both supplied vs FrozenSupplied.** Mean accuracy gain 3.51% and completeness gain 13.30%. Both errors improved in 9/12 scored windows (12/12 available).

**TCO40, both supplied vs FrozenSupplied.** Mean accuracy gain 19.17% and completeness gain 24.18%. Both errors improved in 10/12 scored windows (12/12 available).

Each error pair is accuracy / completeness. “Either >5% worse” and “both >5% worse” are counts relative to the named reference. The interaction is the both-supplied gain minus the two single-swap gains plus the native gain, all measured relative to FrozenSupplied. A positive interaction means the joint improvement exceeds the sum of the single-swap improvements on that endpoint.

| Method | Candidate | Reference | Windows | Mean gain % | Both improved | Accuracy / completeness >5% worse | Either >5% worse | Both >5% worse | Change in FrozenSupplied gain vs native pp | Interaction pp |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TCO10 | Native | FrozenSupplied | 12/12 | -83.90 / -126.14 | 0 | 12 / 12 | 12 | 12 | — | — |
| TCO10 | Supplied K | FrozenSupplied | 12/12 | -1.55 / 10.67 | 8 | 3 / 2 | 3 | 2 | — | — |
| TCO10 | Supplied poses | FrozenSupplied | 12/12 | -79.28 / -124.78 | 0 | 12 / 12 | 12 | 12 | — | — |
| TCO10 | Both supplied | FrozenSupplied | 12/12 | 3.51 / 13.30 | 9 | 2 / 2 | 2 | 2 | — | 0.43 / 1.27 |
| TCO10 | Supplied K | Native | 12/12 | 42.86 / 57.48 | 12 | 0 / 0 | 0 | 0 | 82.35 / 136.80 | — |
| TCO10 | Supplied poses | Native | 12/12 | 1.87 / 0.60 | 6 | 0 / 1 | 1 | 0 | 4.62 / 1.36 | — |
| TCO10 | Both supplied | Native | 12/12 | 45.14 / 58.98 | 12 | 0 / 0 | 0 | 0 | 87.41 / 139.44 | — |
| TCO10 | Both supplied | Supplied K | 12/12 | 4.35 / 2.74 | 6 | 0 / 0 | 0 | 0 | — | — |
| TCO10 | Both supplied | Supplied poses | 12/12 | 44.20 / 58.74 | 12 | 0 / 0 | 0 | 0 | — | — |
| TCO40 | Native | FrozenSupplied | 12/12 | -49.57 / -65.66 | 0 | 11 / 12 | 12 | 11 | — | — |
| TCO40 | Supplied K | FrozenSupplied | 12/12 | 18.15 / 24.04 | 11 | 1 / 0 | 1 | 0 | — | — |
| TCO40 | Supplied poses | FrozenSupplied | 12/12 | -48.80 / -64.46 | 0 | 10 / 12 | 12 | 10 | — | — |
| TCO40 | Both supplied | FrozenSupplied | 12/12 | 19.17 / 24.18 | 10 | 1 / 0 | 1 | 0 | — | 0.25 / -1.05 |
| TCO40 | Supplied K | Native | 12/12 | 44.96 / 51.81 | 12 | 0 / 0 | 0 | 0 | 67.72 / 89.70 | — |
| TCO40 | Supplied poses | Native | 12/12 | 0.57 / 0.74 | 6 | 0 / 0 | 0 | 0 | 0.76 / 1.20 | — |
| TCO40 | Both supplied | Native | 12/12 | 45.83 / 52.06 | 12 | 0 / 0 | 0 | 0 | 68.73 / 89.84 | — |
| TCO40 | Both supplied | Supplied K | 12/12 | 2.00 / 0.13 | 5 | 2 / 1 | 2 | 1 | — | — |
| TCO40 | Both supplied | Supplied poses | 12/12 | 45.57 / 51.69 | 12 | 0 / 0 | 0 | 0 | — | — |

### 224x294 gains by stride and recording

Values are mean accuracy / completeness gain percentages versus FrozenSupplied. Available / expected windows are shared by all four arms in each row.

| Stratum | Method | Windows | Native | Supplied K | Supplied poses | Both supplied |
|---|---|---:|---:|---:|---:|---:|
| Stride 4 | TCO10 | 4/4 | -69.02 / -147.59 | 11.11 / 21.19 | -69.24 / -148.25 | 11.06 / 20.70 |
| Stride 20 | TCO10 | 4/4 | -82.31 / -154.75 | -9.66 / 6.86 | -80.15 / -153.34 | -6.43 / 7.03 |
| Stride 80 | TCO10 | 4/4 | -100.38 / -76.07 | -6.10 / 3.96 | -88.45 / -72.74 | 5.88 / 12.17 |
| office/seq-07 | TCO10 | 3/3 | -170.51 / -164.21 | -32.38 / -7.33 | -163.49 / -164.50 | -20.99 / -4.73 |
| pumpkin/seq-01 | TCO10 | 3/3 | -86.12 / -136.96 | 1.85 / 17.70 | -76.97 / -135.27 | 6.67 / 21.01 |
| redkitchen/seq-03 | TCO10 | 3/3 | -36.77 / -136.34 | 17.33 / 27.45 | -34.74 / -134.69 | 20.49 / 29.99 |
| stairs/seq-01 | TCO10 | 3/3 | -42.21 / -67.03 | 7.00 / 4.85 | -41.91 / -64.64 | 7.86 / 6.92 |
| Stride 4 | TCO40 | 4/4 | -47.46 / -72.71 | 14.05 / 24.63 | -47.78 / -72.04 | 12.15 / 25.27 |
| Stride 20 | TCO40 | 4/4 | -61.05 / -90.18 | 12.07 / 23.91 | -60.71 / -89.29 | 11.62 / 21.56 |
| Stride 80 | TCO40 | 4/4 | -40.19 / -34.09 | 28.32 / 23.58 | -37.91 / -32.06 | 33.73 / 25.72 |
| office/seq-07 | TCO40 | 3/3 | -91.32 / -73.83 | 1.24 / 10.50 | -91.21 / -73.56 | 0.64 / 11.27 |
| pumpkin/seq-01 | TCO40 | 3/3 | -52.50 / -97.74 | 16.36 / 26.78 | -52.29 / -97.62 | 18.28 / 26.81 |
| redkitchen/seq-03 | TCO40 | 3/3 | -15.33 / -53.23 | 44.82 / 41.33 | -13.82 / -50.34 | 47.34 / 41.47 |
| stairs/seq-01 | TCO40 | 3/3 | -39.13 / -37.84 | 10.18 / 17.54 | -37.89 / -36.33 | 10.41 / 17.20 |

### 224x294 paired spacing changes

Each recording contributes the wider-minus-short difference in gain relative to FrozenSupplied. Means give equal weight to recordings scored at both spacings. Values are in percentage points.

| Method | Stride contrast | Arm | Room pairs | Mean delta pp |
|---|---|---|---:|---:|
| TCO10 | 20 − 4 | Native | 4/4 | -13.29 / -7.16 |
| TCO10 | 20 − 4 | Supplied K | 4/4 | -20.77 / -14.33 |
| TCO10 | 20 − 4 | Supplied poses | 4/4 | -10.91 / -5.08 |
| TCO10 | 20 − 4 | Both supplied | 4/4 | -17.49 / -13.67 |
| TCO10 | 80 − 4 | Native | 4/4 | -31.37 / 71.52 |
| TCO10 | 80 − 4 | Supplied K | 4/4 | -17.21 / -17.23 |
| TCO10 | 80 − 4 | Supplied poses | 4/4 | -19.21 / 75.52 |
| TCO10 | 80 − 4 | Both supplied | 4/4 | -5.18 / -8.53 |
| TCO40 | 20 − 4 | Native | 4/4 | -13.59 / -17.47 |
| TCO40 | 20 − 4 | Supplied K | 4/4 | -1.98 / -0.71 |
| TCO40 | 20 − 4 | Supplied poses | 4/4 | -12.93 / -17.25 |
| TCO40 | 20 − 4 | Both supplied | 4/4 | -0.52 / -3.71 |
| TCO40 | 80 − 4 | Native | 4/4 | 7.26 / 38.62 |
| TCO40 | 80 − 4 | Supplied K | 4/4 | 14.27 / -1.05 |
| TCO40 | 80 − 4 | Supplied poses | 4/4 | 9.87 / 39.98 |
| TCO40 | 80 − 4 | Both supplied | 4/4 | 21.58 / 0.45 |

### 224x294 native and FrozenSupplied replay

The CPU unprojection of each adapted native and both-supplied corner was checked against its archived point map. The scorer used the verified archived maps for those two corners. The JSON records the reconstruction differences, per-source scale and source identities.

| Method | Scored windows | Maximum absolute accuracy / completeness difference from archive (mm) | Maximum absolute native / both-supplied point-map difference |
|---|---:|---:|---:|
| FrozenSupplied | 12 | 2.43e-12 / 3.78e-12 | — |
| TCO10 | 12 | 3.17e-12 / 9.29e-12 | 2.38e-07 / 4.77e-07 |
| TCO40 | 12 | 2.00e-12 / 9.95e-12 | 2.38e-07 / 4.77e-07 |

### 224x294 window gains and censoring

Values are paired accuracy / completeness gain percentages versus FrozenSupplied. Absolute errors for every available arm are in the accompanying JSON.

| Recording | Stride | Method | Outcome | Native | Supplied K | Supplied poses | Both supplied |
|---|---:|---|---|---:|---:|---:|---:|
| office/seq-07 | 4 | TCO10 | completed | -136.23 / -224.26 | -3.16 / 8.83 | -137.31 / -229.02 | 1.26 / 6.39 |
| office/seq-07 | 4 | TCO40 | completed | -45.13 / -69.64 | 5.92 / 11.83 | -46.81 / -70.16 | 0.17 / 12.25 |
| office/seq-07 | 20 | TCO10 | completed | -209.37 / -202.10 | -62.43 / -15.72 | -197.68 / -186.84 | -53.80 / -13.89 |
| office/seq-07 | 20 | TCO40 | completed | -147.50 / -111.33 | -21.85 / -0.54 | -141.28 / -107.83 | -20.13 / 2.37 |
| office/seq-07 | 80 | TCO10 | completed | -165.93 / -66.25 | -31.56 / -15.09 | -155.48 / -77.65 | -10.45 / -6.67 |
| office/seq-07 | 80 | TCO40 | completed | -81.32 / -40.52 | 19.65 / 20.21 | -85.52 / -42.69 | 21.89 / 19.18 |
| pumpkin/seq-01 | 4 | TCO10 | completed | -61.45 / -106.81 | 18.80 / 41.79 | -63.86 / -109.65 | 18.79 / 41.08 |
| pumpkin/seq-01 | 4 | TCO40 | completed | -45.06 / -52.88 | 18.75 / 43.62 | -45.51 / -54.15 | 19.08 / 43.65 |
| pumpkin/seq-01 | 20 | TCO10 | completed | -59.55 / -201.00 | 1.92 / 4.30 | -63.91 / -208.08 | 2.83 / 3.28 |
| pumpkin/seq-01 | 20 | TCO40 | completed | -63.65 / -206.86 | 9.31 / 9.90 | -67.65 / -206.87 | 3.64 / 2.16 |
| pumpkin/seq-01 | 80 | TCO10 | completed | -137.38 / -103.08 | -15.17 / 7.01 | -103.13 / -88.08 | -1.62 / 18.67 |
| pumpkin/seq-01 | 80 | TCO40 | completed | -48.78 / -33.49 | 21.02 / 26.82 | -43.72 / -31.84 | 32.10 / 34.62 |
| redkitchen/seq-03 | 4 | TCO10 | completed | -41.08 / -168.61 | 17.82 / 26.63 | -38.72 / -169.23 | 17.53 / 26.47 |
| redkitchen/seq-03 | 4 | TCO40 | completed | -40.49 / -83.65 | 31.02 / 33.92 | -40.34 / -82.49 | 30.80 / 34.95 |
| redkitchen/seq-03 | 20 | TCO10 | completed | -33.61 / -157.49 | 17.29 / 35.27 | -32.61 / -157.00 | 18.50 / 36.31 |
| redkitchen/seq-03 | 20 | TCO40 | completed | 0.08 / -30.55 | 47.31 / 53.31 | -0.14 / -28.78 | 49.51 / 51.87 |
| redkitchen/seq-03 | 80 | TCO10 | completed | -35.62 / -82.93 | 16.88 / 20.45 | -32.90 / -77.83 | 25.45 / 27.20 |
| redkitchen/seq-03 | 80 | TCO40 | completed | -5.58 / -45.49 | 56.15 / 36.78 | -0.98 / -39.76 | 61.72 / 37.57 |
| stairs/seq-01 | 4 | TCO10 | completed | -37.31 / -90.67 | 10.99 / 7.49 | -37.05 / -85.11 | 6.67 / 8.86 |
| stairs/seq-01 | 4 | TCO40 | completed | -59.16 / -84.66 | 0.53 / 9.14 | -58.48 / -81.37 | -1.46 / 10.24 |
| stairs/seq-01 | 20 | TCO10 | completed | -26.71 / -58.40 | 4.58 / 3.59 | -26.40 / -61.42 | 6.75 / 2.43 |
| stairs/seq-01 | 20 | TCO40 | completed | -33.13 / -11.99 | 13.53 / 32.98 | -33.77 / -13.68 | 13.47 / 29.85 |
| stairs/seq-01 | 80 | TCO10 | completed | -62.60 / -52.03 | 5.45 / 3.47 | -62.29 / -47.39 | 10.15 / 9.47 |
| stairs/seq-01 | 80 | TCO40 | completed | -25.09 / -16.87 | 16.48 / 10.49 | -21.42 / -13.95 | 19.21 / 11.52 |

The original GPU ledger has no timeouts.

## 392 × 518

**TCO10, both supplied vs FrozenSupplied.** Mean accuracy gain 1.98% and completeness gain -0.64%. Both errors improved in 2/7 scored windows (7/12 available).

**TCO40, both supplied vs FrozenSupplied.** Mean accuracy gain 2.48% and completeness gain 0.42%. Both errors improved in 2/3 scored windows (3/12 available).

TCO10 pooled available windows include pumpkin/seq-01 at stride 4, pumpkin/seq-01 at stride 20, redkitchen/seq-03 at stride 4, redkitchen/seq-03 at stride 20, stairs/seq-01 at stride 4, stairs/seq-01 at stride 20, stairs/seq-01 at stride 80.

TCO40 pooled available windows include redkitchen/seq-03 at stride 20, stairs/seq-01 at stride 20, stairs/seq-01 at stride 80.

Each error pair is accuracy / completeness. “Either >5% worse” and “both >5% worse” are counts relative to the named reference. The interaction is the both-supplied gain minus the two single-swap gains plus the native gain, all measured relative to FrozenSupplied. A positive interaction means the joint improvement exceeds the sum of the single-swap improvements on that endpoint.

| Method | Candidate | Reference | Windows | Mean gain % | Both improved | Accuracy / completeness >5% worse | Either >5% worse | Both >5% worse | Change in FrozenSupplied gain vs native pp | Interaction pp |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TCO10 | Native | FrozenSupplied | 7/12 | 1.75 / -2.30 | 2 | 0 / 2 | 2 | 0 | — | — |
| TCO10 | Supplied K | FrozenSupplied | 7/12 | 1.72 / -2.21 | 1 | 0 / 2 | 2 | 0 | — | — |
| TCO10 | Supplied poses | FrozenSupplied | 7/12 | 2.02 / -0.58 | 2 | 0 / 1 | 1 | 0 | — | — |
| TCO10 | Both supplied | FrozenSupplied | 7/12 | 1.98 / -0.64 | 2 | 0 / 2 | 2 | 0 | — | -0.01 / -0.14 |
| TCO10 | Supplied K | Native | 7/12 | -0.03 / 0.09 | 1 | 0 / 0 | 0 | 0 | -0.03 / 0.08 | — |
| TCO10 | Supplied poses | Native | 7/12 | 0.29 / 1.67 | 2 | 0 / 0 | 0 | 0 | 0.27 / 1.72 | — |
| TCO10 | Both supplied | Native | 7/12 | 0.25 / 1.62 | 4 | 0 / 0 | 0 | 0 | 0.23 / 1.66 | — |
| TCO10 | Both supplied | Supplied K | 7/12 | 0.28 / 1.55 | 4 | 0 / 0 | 0 | 0 | — | — |
| TCO10 | Both supplied | Supplied poses | 7/12 | -0.04 / -0.05 | 2 | 0 / 0 | 0 | 0 | — | — |
| TCO40 | Native | FrozenSupplied | 3/12 | 0.95 / -0.14 | 2 | 0 / 0 | 0 | 0 | — | — |
| TCO40 | Supplied K | FrozenSupplied | 3/12 | 1.03 / 0.12 | 2 | 0 / 0 | 0 | 0 | — | — |
| TCO40 | Supplied poses | FrozenSupplied | 3/12 | 2.41 / 0.08 | 2 | 0 / 0 | 0 | 0 | — | — |
| TCO40 | Both supplied | FrozenSupplied | 3/12 | 2.48 / 0.42 | 2 | 0 / 0 | 0 | 0 | — | 0.00 / 0.07 |
| TCO40 | Supplied K | Native | 3/12 | 0.07 / 0.27 | 1 | 0 / 0 | 0 | 0 | 0.07 / 0.27 | — |
| TCO40 | Supplied poses | Native | 3/12 | 1.44 / 0.24 | 1 | 0 / 0 | 0 | 0 | 1.45 / 0.23 | — |
| TCO40 | Both supplied | Native | 3/12 | 1.51 / 0.57 | 1 | 0 / 0 | 0 | 0 | 1.53 / 0.56 | — |
| TCO40 | Both supplied | Supplied K | 3/12 | 1.44 / 0.31 | 1 | 0 / 0 | 0 | 0 | — | — |
| TCO40 | Both supplied | Supplied poses | 3/12 | 0.07 / 0.34 | 2 | 0 / 0 | 0 | 0 | — | — |

### 392x518 gains by stride and recording

Values are mean accuracy / completeness gain percentages versus FrozenSupplied. Available / expected windows are shared by all four arms in each row.

| Stratum | Method | Windows | Native | Supplied K | Supplied poses | Both supplied |
|---|---|---:|---:|---:|---:|---:|
| Stride 4 | TCO10 | 3/4 | 1.56 / -2.72 | 1.70 / -3.01 | 1.51 / -2.00 | 1.63 / -1.89 |
| Stride 20 | TCO10 | 3/4 | 1.36 / -2.42 | 1.25 / -1.88 | 1.30 / 0.69 | 1.17 / 0.58 |
| Stride 80 | TCO10 | 1/4 | 3.51 / -0.68 | 3.21 / -0.83 | 5.76 / -0.11 | 5.47 / -0.53 |
| office/seq-07 | TCO10 | 0/3 | — / — | — / — | — / — | — / — |
| pumpkin/seq-01 | TCO10 | 2/3 | 5.83 / -0.60 | 5.92 / 1.02 | 5.97 / 3.40 | 5.97 / 4.19 |
| redkitchen/seq-03 | TCO10 | 2/3 | -2.88 / -4.68 | -2.71 / -5.96 | -3.09 / -4.07 | -3.02 / -5.25 |
| stairs/seq-01 | TCO10 | 3/3 | 2.12 / -1.84 | 1.88 / -1.87 | 2.81 / -0.90 | 2.66 / -0.78 |
| Stride 4 | TCO40 | 0/4 | — / — | — / — | — / — | — / — |
| Stride 20 | TCO40 | 2/4 | 1.85 / 0.18 | 2.07 / 0.52 | 1.87 / 1.78 | 2.12 / 2.13 |
| Stride 80 | TCO40 | 1/4 | -0.84 / -0.80 | -1.07 / -0.67 | 3.49 / -3.32 | 3.21 / -3.01 |
| office/seq-07 | TCO40 | 0/3 | — / — | — / — | — / — | — / — |
| pumpkin/seq-01 | TCO40 | 0/3 | — / — | — / — | — / — | — / — |
| redkitchen/seq-03 | TCO40 | 1/3 | 2.74 / 0.23 | 2.71 / 0.63 | 2.16 / 2.26 | 2.18 / 2.66 |
| stairs/seq-01 | TCO40 | 2/3 | 0.06 / -0.33 | 0.18 / -0.13 | 2.53 / -1.01 | 2.63 / -0.70 |

### 392x518 paired spacing changes

Each recording contributes the wider-minus-short difference in gain relative to FrozenSupplied. Means give equal weight to recordings scored at both spacings. Values are in percentage points.

| Method | Stride contrast | Arm | Room pairs | Mean delta pp |
|---|---|---|---:|---:|
| TCO10 | 20 − 4 | Native | 3/4 | -0.21 / 0.30 |
| TCO10 | 20 − 4 | Supplied K | 3/4 | -0.45 / 1.12 |
| TCO10 | 20 − 4 | Supplied poses | 3/4 | -0.21 / 2.69 |
| TCO10 | 20 − 4 | Both supplied | 3/4 | -0.46 / 2.47 |
| TCO10 | 80 − 4 | Native | 1/4 | 0.90 / 4.41 |
| TCO10 | 80 − 4 | Supplied K | 1/4 | 0.33 / 4.68 |
| TCO10 | 80 − 4 | Supplied poses | 1/4 | 2.89 / 5.62 |
| TCO10 | 80 − 4 | Both supplied | 1/4 | 2.38 / 4.30 |
| TCO40 | 20 − 4 | Native | 0/4 | — / — |
| TCO40 | 20 − 4 | Supplied K | 0/4 | — / — |
| TCO40 | 20 − 4 | Supplied poses | 0/4 | — / — |
| TCO40 | 20 − 4 | Both supplied | 0/4 | — / — |
| TCO40 | 80 − 4 | Native | 0/4 | — / — |
| TCO40 | 80 − 4 | Supplied K | 0/4 | — / — |
| TCO40 | 80 − 4 | Supplied poses | 0/4 | — / — |
| TCO40 | 80 − 4 | Both supplied | 0/4 | — / — |

### 392x518 native and FrozenSupplied replay

The CPU unprojection of each adapted native and both-supplied corner was checked against its archived point map. The scorer used the verified archived maps for those two corners. The JSON records the reconstruction differences, per-source scale and source identities.

| Method | Scored windows | Maximum absolute accuracy / completeness difference from archive (mm) | Maximum absolute native / both-supplied point-map difference |
|---|---:|---:|---:|
| FrozenSupplied | 12 | 2.03e-12 / 1.08e-11 | — |
| TCO10 | 7 | 1.00e-12 / 5.90e-13 | 1.79e-07 / 4.77e-07 |
| TCO40 | 3 | 5.76e-13 / 7.96e-13 | 2.38e-07 / 4.77e-07 |

### 392x518 window gains and censoring

Values are paired accuracy / completeness gain percentages versus FrozenSupplied. Absolute errors for every available arm are in the accompanying JSON.

| Recording | Stride | Method | Outcome | Native | Supplied K | Supplied poses | Both supplied |
|---|---:|---|---|---:|---:|---:|---:|
| office/seq-07 | 4 | TCO10 | timeout | — | — | — | — |
| office/seq-07 | 4 | TCO40 | timeout | — | — | — | — |
| office/seq-07 | 20 | TCO10 | timeout | — | — | — | — |
| office/seq-07 | 20 | TCO40 | timeout | — | — | — | — |
| office/seq-07 | 80 | TCO10 | timeout | — | — | — | — |
| office/seq-07 | 80 | TCO40 | timeout | — | — | — | — |
| pumpkin/seq-01 | 4 | TCO10 | completed | 4.84 / 3.14 | 4.69 / 3.47 | 4.41 / 3.98 | 4.26 / 4.47 |
| pumpkin/seq-01 | 4 | TCO40 | timeout | — | — | — | — |
| pumpkin/seq-01 | 20 | TCO10 | completed | 6.81 / -4.34 | 7.16 / -1.43 | 7.53 / 2.82 | 7.68 / 3.92 |
| pumpkin/seq-01 | 20 | TCO40 | timeout | — | — | — | — |
| pumpkin/seq-01 | 80 | TCO10 | timeout | — | — | — | — |
| pumpkin/seq-01 | 80 | TCO40 | timeout | — | — | — | — |
| redkitchen/seq-03 | 4 | TCO10 | completed | -2.75 / -6.20 | -2.47 / -6.98 | -2.76 / -4.25 | -2.46 / -5.29 |
| redkitchen/seq-03 | 4 | TCO40 | timeout | — | — | — | — |
| redkitchen/seq-03 | 20 | TCO10 | completed | -3.00 / -3.16 | -2.95 / -4.94 | -3.42 / -3.89 | -3.58 / -5.21 |
| redkitchen/seq-03 | 20 | TCO40 | completed | 2.74 / 0.23 | 2.71 / 0.63 | 2.16 / 2.26 | 2.18 / 2.66 |
| redkitchen/seq-03 | 80 | TCO10 | timeout | — | — | — | — |
| redkitchen/seq-03 | 80 | TCO40 | timeout | — | — | — | — |
| stairs/seq-01 | 4 | TCO10 | completed | 2.61 / -5.09 | 2.88 / -5.51 | 2.87 / -5.74 | 3.09 / -4.84 |
| stairs/seq-01 | 4 | TCO40 | timeout | — | — | — | — |
| stairs/seq-01 | 20 | TCO10 | completed | 0.25 / 0.25 | -0.46 / 0.72 | -0.21 / 3.14 | -0.58 / 3.02 |
| stairs/seq-01 | 20 | TCO40 | completed | 0.96 / 0.13 | 1.43 / 0.41 | 1.57 / 1.30 | 2.06 / 1.60 |
| stairs/seq-01 | 80 | TCO10 | completed | 3.51 / -0.68 | 3.21 / -0.83 | 5.76 / -0.11 | 5.47 / -0.53 |
| stairs/seq-01 | 80 | TCO40 | completed | -0.84 / -0.80 | -1.07 / -0.67 | 3.49 / -3.32 | 3.21 / -3.01 |

14 original GPU watchdog timeout attempts across 14 physical jobs. A timeout carries no geometry score. The last logged step is zero-based and was printed before backward and Adam. A later completion, if any, remains eligible.

| Recording | Stride | Method | Attempt | Budget s | Last logged step |
|---|---:|---|---|---:|---:|
| office/seq-07 | 4 | TCO10 | attempt01 | 210 | 7 |
| office/seq-07 | 4 | TCO40 | attempt01 | 210 | 10 |
| office/seq-07 | 20 | TCO40 | attempt01 | 210 | 3 |
| office/seq-07 | 20 | TCO10 | attempt01 | 210 | 7 |
| office/seq-07 | 80 | TCO10 | attempt01 | 210 | 3 |
| office/seq-07 | 80 | TCO40 | attempt01 | 210 | 3 |
| pumpkin/seq-01 | 20 | TCO40 | attempt01 | 210 | 12 |
| pumpkin/seq-01 | 80 | TCO10 | attempt01 | 210 | 3 |
| pumpkin/seq-01 | 80 | TCO40 | attempt01 | 210 | 3 |
| pumpkin/seq-01 | 4 | TCO40 | attempt01 | 210 | 16 |
| redkitchen/seq-03 | 80 | TCO10 | attempt01 | 210 | 6 |
| redkitchen/seq-03 | 80 | TCO40 | attempt01 | 210 | 6 |
| redkitchen/seq-03 | 4 | TCO40 | attempt01 | 210 | 7 |
| stairs/seq-01 | 4 | TCO40 | attempt01 | 210 | 27 |

[Per-window scores, pairwise contrasts, and source hashes](results.json)

[Pooled camera-swap gains](paired_camera_swap_gains.png)
