# 7-Scenes calibration and cached camera readouts

All 12 fresh low-raster windows completed. Accuracy and completeness are given in that order throughout. The replay ran zero additional neural forwards.

## Reference and camera closure

- **224x294** verified 60 raw RGB/depth/pose triplets and their packet hashes. Maximum valid-pixel reprojection residual 0.000057 px. Independent axis scaling gives 241.172 / 245.000 px for 525 and 254.611 / 258.653 px for the upstream loader's nominal 554.256 native px. Its uniform max-scale convention increases horizontal focal by 1.59% and shifts the horizontal principal point by 2.34 px relative to axis-aware 554.256.
- **392x518** verified 60 raw RGB/depth/pose triplets and their packet hashes. Maximum valid-pixel reprojection residual 0.000109 px. Independent axis scaling gives 424.922 / 428.750 px for 525 and 448.601 / 452.643 px for the upstream loader's nominal 554.256 native px. Its uniform max-scale convention increases horizontal focal by 0.90% and shifts the horizontal principal point by 2.34 px relative to axis-aware 554.256.

The two focal hypotheses share the original 525-based registered depth and metric world reference. The closure verifies resize and projection conventions. Physical RGB focal calibration remains unresolved. The common scoring yardstick favors interpretations relative to its own calibration assumptions.
The maximum absolute difference from the historical low-raster native, focal-only and frozen/supplied errors is 0.000274 mm.

## Focal-only placement on adapted depth

Both native extrinsics and the decoder principal point remain identical across focal readouts. Positive paired gain means lower error. The mean absolute errors and the mean of the paired percentage gains answer different questions.

| Readout | Mean error (mm) | Gain vs frozen/supplied (%) | Gain vs adapted native (%) | Both improve vs frozen/supplied | Either >5% worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 59.43 / 59.66 | -14.53 / -18.56 | — | 3/12 | 8/12 |
| 525 horizontal | 38.19 / 42.27 | 28.24 / 19.61 | 36.17 / 30.77 | 10/12 | 2/12 |
| 525 vertical | 59.35 / 59.45 | -14.39 / -18.08 | 0.09 / 0.38 | 3/12 | 8/12 |
| 525 both | 38.22 / 42.25 | 28.11 / 19.56 | 35.98 / 30.70 | 10/12 | 2/12 |
| 554.256 horizontal | 37.59 / 41.44 | 29.72 / 21.40 | 37.71 / 32.42 | 10/12 | 2/12 |
| 554.256 vertical | 60.24 / 61.59 | -16.16 / -22.80 | -1.34 / -3.57 | 3/12 | 8/12 |
| 554.256 both | 37.18 / 41.01 | 30.48 / 22.43 | 38.62 / 33.52 | 10/12 | 2/12 |
| Vertical + resize aspect | 37.99 / 42.07 | 28.71 / 20.06 | 36.57 / 31.13 | 10/12 | 2/12 |
| High-raster frozen focal | 37.88 / 41.58 | 28.97 / 21.14 | 37.01 / 32.05 | 10/12 | 2/12 |

The frozen/supplied mean reference errors are 52.09 / 50.29 mm.
Native low-raster focal divided by supplied focal averaged 0.690 / 1.282 for frozen and 0.722 / 1.007 for adapted.
Subtracting the sum of the single-axis gains from the both-axis gain yielded -0.28 / -0.45 percentage points for the 525 hypothesis and 2.25 / 4.67 points for 554.256. These interactions use the native error as the common denominator.

| Readout | Improves both mean errors vs native | Improves both vs frozen/supplied | Within 5% on both vs 525 both |
| --- | --- | --- | --- |
| Vertical + resize aspect | Yes | Yes | Yes |
| High-raster frozen focal | Yes | Yes | Yes |

With square source pixels, the vertical/aspect readout sets `fx = fy × (294/640) / (224/480) = 0.984375 × fy` and leaves the adapted vertical focal intact. The higher-resolution readout transports frozen focal by `294/518` horizontally and `224/392` vertically, the scale factors from the exact half-pixel map into 224 × 294. Compared with the low-raster frozen focal, its mean paired horizontal / vertical change is 51.17 / -19.37%. All 12 historical high frozen outputs exist. Historical high adapted coverage is 1/12. The transported readout combines the high frozen focal with low adapted depth and poses.

## Same-camera depth comparison

For each target camera and each depth source, median target/native camera-center baseline ratio over finite pairs longer than 1e-6 in their respective units. Scale places depth in the target trajectory units before reconstruction.
Each point cloud undergoes original Umeyama similarity and 0.1 m rigid ICP.

| Target rig and units | Frozen error (mm) | Adapted error (mm) | Paired gain (%) | Both improve | Either >5% worse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Metric supplied W2C and complete 525-derived K. | 52.09 / 50.29 | 37.55 / 42.26 | 30.13 / 20.26 | 11/12 | 1/12 |
| Frozen native W2C and native K; frozen trajectory/model units. | 73.95 / 81.68 | 75.24 / 76.88 | -3.34 / 5.54 | 3/12 | 6/12 |
| Adapted native W2C and native K; adapted trajectory/model units. | 68.27 / 66.04 | 59.43 / 59.66 | 14.41 / 11.06 | 8/12 | 1/12 |

## Cost of obtaining the focal

Warm cached K manipulation and one CPU five-view FP32 unprojection, 11 timed repeats per window; excludes disk reads, evaluator and all neural forwards. This CPU evidence was collected while other local study jobs could be active.

| Readout | Median window CPU latency (ms) | Extra neural pass at deployment |
| --- | ---: | --- |
| Native | 7.559 | None |
| Vertical + resize aspect | 7.722 | None |
| High-raster frozen focal | 6.729 | 2.77 s mean scene, 23.68 s cold, 35.48 s occupied on the local RTX 3080 |

Observed fresh full-raster local frozen timings use Lanczos packets. Scene time is a warm-path proxy; cold/occupied time represents standalone cost.

## Office and Stairs visibility

Office and Stairs center GT-valid pixels, with no alignment of axial residuals. Support requires positive in-raster nearest projected neighbor with valid GT depth within max(0.05 m, 0.03 projected depth).

| Window | Supported (%) | Frozen / adapted median error with zero neighbors (mm) | Frozen / adapted median error with ≥1 neighbor (mm) | 525 both completeness gain (%) | Same supplied cameras completeness gain (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| office_seq-09_c000335_s020 | 92.6 | 228.60 / 110.70 | 195.03 / 69.51 | 14.29 | 11.61 |
| office_seq-09_c000165_s080 | 89.9 | 216.81 / 74.12 | 217.86 / 41.68 | -8.09 | 7.30 |
| stairs_seq-04_c000335_s020 | 96.5 | 195.38 / 169.71 | 273.70 / 203.00 | 16.32 | 12.66 |
| stairs_seq-04_c000165_s080 | 46.7 | 226.05 / 368.97 | 242.69 / 405.89 | -25.03 | -26.86 |

These descriptive residuals combine axial depth and pose-derived scale. Neighbor support is an association observed under the fixed reference geometry.

## Per-window focal results

Absolute accuracy / completeness errors are in mm. Room and stride summaries, every paired contrast and endpoint-level harm count are in [readouts.json](readouts.json).

| Window | Frozen/supplied | Native | 525 horizontal | 525 vertical | 525 both | 554.256 horizontal | 554.256 vertical | 554.256 both | Vertical + resize aspect | High-raster frozen focal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| chess_seq-05_c000165_s020 | 72.61 / 80.84 | 77.70 / 65.31 | 50.03 / 57.06 | 77.61 / 65.24 | 50.11 / 57.01 | 48.16 / 55.83 | 78.85 / 66.26 | 47.05 / 54.42 | 49.71 / 56.88 | 49.31 / 56.51 |
| chess_seq-05_c000335_s080 | 70.01 / 66.85 | 60.64 / 59.86 | 38.57 / 41.43 | 60.58 / 60.05 | 38.39 / 41.00 | 37.43 / 40.53 | 61.44 / 63.08 | 34.96 / 37.91 | 38.60 / 41.66 | 37.37 / 39.57 |
| fire_seq-04_c000335_s020 | 38.73 / 30.91 | 37.39 / 46.84 | 21.80 / 22.86 | 37.14 / 46.49 | 21.81 / 22.92 | 20.44 / 19.72 | 38.71 / 49.36 | 20.64 / 19.67 | 21.51 / 22.32 | 20.55 / 19.66 |
| fire_seq-04_c000165_s080 | 55.10 / 36.00 | 40.54 / 34.23 | 34.47 / 29.46 | 40.64 / 34.28 | 34.59 / 29.55 | 33.84 / 28.23 | 40.65 / 35.20 | 33.34 / 28.99 | 34.43 / 29.36 | 33.83 / 28.92 |
| heads_seq-01_c000165_s020 | 27.65 / 21.80 | 22.28 / 16.34 | 11.63 / 10.75 | 22.27 / 16.27 | 11.67 / 10.82 | 10.59 / 10.34 | 22.59 / 17.30 | 10.03 / 9.69 | 11.58 / 10.73 | 11.65 / 10.78 |
| heads_seq-01_c000335_s080 | 22.41 / 20.83 | 22.92 / 22.56 | 14.11 / 12.26 | 23.02 / 22.20 | 14.50 / 12.49 | 13.61 / 11.95 | 22.96 / 23.08 | 13.25 / 11.61 | 13.84 / 12.15 | 13.36 / 11.81 |
| office_seq-09_c000335_s020 | 59.27 / 39.71 | 73.94 / 51.24 | 50.27 / 33.98 | 73.95 / 51.16 | 50.37 / 34.04 | 50.97 / 34.96 | 74.39 / 54.15 | 48.72 / 33.37 | 50.28 / 33.97 | 51.04 / 34.68 |
| office_seq-09_c000165_s080 | 40.88 / 40.16 | 76.68 / 63.85 | 40.86 / 43.61 | 76.61 / 63.68 | 40.84 / 43.40 | 41.66 / 45.11 | 78.20 / 67.38 | 41.03 / 44.23 | 40.68 / 43.32 | 42.08 / 44.13 |
| redkitchen_seq-14_c000165_s020 | 55.25 / 52.46 | 81.15 / 88.27 | 40.26 / 46.00 | 80.83 / 87.99 | 39.89 / 45.77 | 39.90 / 45.79 | 82.98 / 89.96 | 41.05 / 46.46 | 40.06 / 46.01 | 40.55 / 46.24 |
| redkitchen_seq-14_c000335_s080 | 59.16 / 48.86 | 57.90 / 50.19 | 40.93 / 37.92 | 58.05 / 50.08 | 41.79 / 38.01 | 40.09 / 36.40 | 58.17 / 51.22 | 39.26 / 36.03 | 40.66 / 37.35 | 41.08 / 37.22 |
| stairs_seq-04_c000335_s020 | 42.32 / 83.18 | 63.51 / 100.74 | 39.71 / 69.55 | 63.21 / 99.66 | 39.18 / 69.60 | 37.17 / 68.37 | 64.51 / 103.78 | 38.64 / 68.70 | 38.95 / 68.92 | 38.28 / 68.66 |
| stairs_seq-04_c000165_s080 | 81.66 / 81.88 | 98.44 / 116.49 | 75.58 / 102.36 | 98.29 / 116.35 | 75.52 / 102.37 | 77.25 / 100.00 | 99.48 / 118.26 | 78.21 / 101.04 | 75.56 / 102.21 | 75.48 / 100.75 |

## Per-window same-camera results

These are paired adapted-over-frozen percent gains. Both depth sources use the stated cameras.

| Window | Supplied cameras | Frozen native cameras | Adapted native cameras |
| --- | ---: | ---: | ---: |
| chess_seq-05_c000165_s020 | 28.88 / 26.45 | 1.15 / 30.78 | 14.60 / 34.35 |
| chess_seq-05_c000335_s080 | 45.93 / 40.00 | 5.53 / 23.91 | 25.07 / 23.39 |
| fire_seq-04_c000335_s020 | 42.92 / 28.22 | -8.42 / 6.42 | 20.96 / -4.05 |
| fire_seq-04_c000165_s080 | 40.32 / 16.40 | -0.62 / 12.51 | 25.07 / 13.44 |
| heads_seq-01_c000165_s020 | 58.36 / 50.26 | -15.87 / 1.11 | 29.18 / 30.94 |
| heads_seq-01_c000335_s080 | 38.70 / 40.95 | -2.91 / 2.45 | 15.14 / 17.81 |
| office_seq-09_c000335_s020 | 16.87 / 11.61 | -9.65 / 1.53 | -1.66 / 6.12 |
| office_seq-09_c000165_s080 | 18.88 / 7.30 | 4.07 / -2.28 | 10.42 / 3.74 |
| redkitchen_seq-14_c000165_s020 | 27.56 / 11.02 | 3.04 / 15.49 | 8.80 / 4.09 |
| redkitchen_seq-14_c000335_s080 | 35.75 / 25.13 | -7.94 / -11.64 | 19.96 / 15.22 |
| stairs_seq-04_c000335_s020 | 6.38 / 12.66 | -11.17 / 6.05 | -0.43 / 9.52 |
| stairs_seq-04_c000165_s080 | 0.99 / -26.86 | 2.77 / -19.82 | 5.85 / -21.79 |

[Study registration](../../../docs/TCO_CAMERA_RELIABILITY.md) · [Historical fresh-panel evidence](../../tco_fresh_focal_v1/README.md)
