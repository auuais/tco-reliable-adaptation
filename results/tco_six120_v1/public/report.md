# Six-dataset five-view TCO comparison

The plan fixes 120 five-view windows across six datasets and three serial RTX 3080 deployments per window. Five datasets use 20 separate physical locations each. TUM RGB-D contributes 20 disjoint windows from shared environments. The study uses an 8.75 GiB allocator cap and one 210-second occupied opportunity per deployment, including a 30-second teardown reserve. Rental compute cost is $0.

Accuracy and completeness are directed mean nearest-neighbor errors on each dataset's registered support, after the Phase 1 similarity fit and 0.1 m rigid ICP. Supplied-camera readouts use each method's final depth scale. Lower errors, time and memory are better. Paired effects are percent changes from geometric means of within-window ratios. TUM windows are averaged within recording and recordings within physical site. Brackets show descriptive 95% intervals from resampling physical sites with their recordings and windows intact. Dataset tables also give the control and candidate medians on the reported matched subset.

Warm starts from a CPU-resident checkpoint and ends at exported geometry. Cold includes checkpoint load. Occupied includes Docker setup, model and diagnostic export and teardown. The adaptive timings include its live gate. Endpoints requiring predictions are conditional on delivery and scoring. All allocated cases appear in the coverage counts. All-three intersections and one-sided bounds are in `summary.json`.

## ARKitScenes intake amendment

Blinded RGB intake review started before the first original model attempt ended. That attempt used 180.7 seconds and was archived separately. The revised windows use the same 20 original sites. The original attempt lies outside the 360 scheduled deployments and no original geometry was scored.

## Equal-dataset paired estimates

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 | AdaptiveStep8 vs PackedStorage10 |
|---|---:|---:|---:|
| Supplied accuracy | -0.15% [-3.86, +3.12] (n=77) | +0.52% [-1.12, +2.34] (n=77) | +1.82% [-0.49, +4.63] (n=120) |
| Supplied completeness | -0.17% [-3.49, +3.13] (n=77) | -0.22% [-2.27, +1.95] (n=77) | +1.02% [-0.94, +3.25] (n=120) |
| Native accuracy | -0.13% [-3.87, +3.14] (n=77) | +0.31% [-1.33, +2.14] (n=77) | +1.74% [-0.49, +4.50] (n=120) |
| Native completeness | -0.69% [-3.91, +2.31] (n=77) | -0.18% [-2.05, +1.75] (n=77) | +1.31% [-0.61, +3.58] (n=120) |
| Warm supplied | -51.38% [-56.45, -45.66] (n=77) | -52.53% [-57.23, -47.39] (n=77) | -1.18% [-2.93, +0.53] (n=120) |
| Cold supplied | -37.04% [-41.92, -31.70] (n=77) | -37.76% [-42.38, -32.82] (n=77) | -0.59% [-1.51, +0.27] (n=120) |
| Warm native | -51.39% [-56.46, -45.66] (n=77) | -52.53% [-57.23, -47.39] (n=77) | -1.18% [-2.93, +0.54] (n=120) |
| Cold native | -37.04% [-41.92, -31.70] (n=77) | -37.75% [-42.38, -32.81] (n=77) | -0.59% [-1.51, +0.27] (n=120) |
| Peak allocated supplied | -21.28% [-21.28, -21.28] (n=77) | -21.28% [-21.28, -21.28] (n=77) | -0.00% [-0.00, -0.00] (n=120) |
| Peak reserved supplied | -16.04% [-16.16, -15.92] (n=77) | -15.88% [-16.05, -15.71] (n=77) | +0.32% [+0.19, +0.44] (n=120) |
| Peak allocated native | -21.28% [-21.28, -21.28] (n=77) | -21.28% [-21.28, -21.28] (n=77) | -0.00% [-0.00, -0.00] (n=120) |
| Peak reserved native | -16.04% [-16.16, -15.92] (n=77) | -15.88% [-16.05, -15.71] (n=77) | +0.32% [+0.19, +0.44] (n=120) |
| Occupied, delivered | -31.31% [-35.89, -26.36] (n=77) | -32.23% [-36.58, -27.63] (n=77) | -0.95% [-1.78, -0.17] (n=120) |
| Occupied, all observed attempts | -47.23% [-50.29, -43.87] (n=120) | -47.73% [-50.83, -44.38] (n=120) | -0.95% [-1.78, -0.17] (n=120) |

## argoverse2

AV2 Sensor official validation split. Sparse measured LiDAR in the publisher's ego frame at sweep timestamp, mapped via interpolated city poses into undistorted front-left RGB within 25 ms. For each 518×392 RGB lattice pixel, retain the nearest valid sample in 0.5–80 m camera axial range. No depth completion. Reference world coordinates use city axes and the first camera center as origin. Dynamic objects remain within the sensor timing limit.

20 windows across 20 physical site groups.

Valid reference fraction per view ranges from 5.3% to 8.8%, with a median of 7.7%.

| Method | Scheduled | Delivered | Scored | Timeout | OOM | Method error | Infrastructure | Late | Occupied min, observed attempts | Adaptive stopped at 8 / gate observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full10 | 20 | 14 | 14 | 6 | 0 | 0 | 0 | 0 | 40.6 | — |
| PackedStorage10 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.2 | — |
| AdaptiveStep8 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.4 | 0 / 20 |

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 | AdaptiveStep8 vs PackedStorage10 |
|---|---:|---:|---:|
| Supplied accuracy | +0.82% [-4.77, +6.09] (n=14); 771.73 → 756.02 mm | -1.27% [-6.78, +3.40] (n=14); 771.73 → 743.43 mm | -0.91% [-4.10, +1.93] (n=20); 754.04 → 743.43 mm |
| Supplied completeness | -0.29% [-7.08, +5.51] (n=14); 910.66 → 851.62 mm | -0.18% [-7.49, +6.19] (n=14); 910.66 → 834.43 mm | +0.61% [-2.84, +4.45] (n=20); 764.89 → 773.14 mm |
| Native accuracy | +0.98% [-4.78, +6.19] (n=14); 771.54 → 755.10 mm | -1.10% [-6.59, +3.52] (n=14); 771.54 → 744.42 mm | -0.63% [-3.77, +2.22] (n=20); 748.19 → 744.42 mm |
| Native completeness | -0.10% [-7.02, +5.62] (n=14); 907.43 → 846.69 mm | -0.01% [-7.33, +6.43] (n=14); 907.43 → 830.16 mm | +0.78% [-2.59, +4.49] (n=20); 755.94 → 770.51 mm |
| Warm supplied | -60.25% [-68.16, -50.91] (n=14); 56.12 → 22.43 s | -58.93% [-67.08, -49.26] (n=14); 56.12 → 23.11 s | +3.24% [+1.85, +4.77] (n=20); 22.57 → 23.22 s |
| Cold supplied | -44.83% [-53.28, -35.64] (n=14); 76.97 → 43.47 s | -43.64% [-52.26, -34.17] (n=14); 76.97 → 44.37 s | +1.91% [+0.99, +2.82] (n=20); 43.52 → 44.45 s |
| Warm native | -60.26% [-68.18, -50.92] (n=14); 56.07 → 22.41 s | -58.94% [-67.09, -49.26] (n=14); 56.07 → 23.10 s | +3.24% [+1.85, +4.77] (n=20); 22.56 → 23.20 s |
| Cold native | -44.83% [-53.29, -35.64] (n=14); 76.92 → 43.44 s | -43.64% [-52.27, -34.17] (n=14); 76.92 → 44.35 s | +1.90% [+0.99, +2.81] (n=20); 43.50 → 44.44 s |
| Peak allocated supplied | -21.98% [-21.98, -21.98] (n=14); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=14); 8009.66 → 6249.26 MiB | +0.00% [+0.00, +0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved supplied | -15.89% [-16.10, -15.64] (n=14); 8714.00 → 7318.00 MiB | -15.57% [-15.96, -15.08] (n=14); 8714.00 → 7328.00 MiB | +0.42% [+0.11, +0.76] (n=20); 7318.00 → 7318.00 MiB |
| Peak allocated native | -21.98% [-21.98, -21.98] (n=14); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=14); 8009.66 → 6249.26 MiB | +0.00% [+0.00, +0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved native | -15.89% [-16.10, -15.64] (n=14); 8714.00 → 7318.00 MiB | -15.57% [-15.96, -15.08] (n=14); 8714.00 → 7328.00 MiB | +0.42% [+0.11, +0.76] (n=20); 7318.00 → 7318.00 MiB |
| Occupied, delivered | -38.16% [-46.26, -29.54] (n=14); 90.18 → 57.75 s | -37.56% [-45.74, -28.95] (n=14); 90.18 → 57.77 s | +0.88% [+0.06, +1.68] (n=20); 57.75 → 58.04 s |
| Occupied, all observed attempts | -49.19% [-56.76, -40.01] (n=20); 102.61 → 57.75 s | -48.75% [-56.37, -39.47] (n=20); 102.61 → 58.04 s | +0.88% [+0.06, +1.68] (n=20); 57.75 → 58.04 s |

## arkitscenes

ARKitScenes Validation publisher synchronized RGB, per-frame pinhole, metric axial LiDAR depth and timestamped six-DoF poses. Foremost source sample per resized RGB pixel, world XYZ in metres. Published visit, explicit site and laser-scan keys identify groups; the panel uses one window per group.

20 windows across 20 physical site groups.

Valid reference fraction per view ranges from 23.8% to 24.2%, with a median of 24.2%.

| Method | Scheduled | Delivered | Scored | Timeout | OOM | Method error | Infrastructure | Late | Occupied min, observed attempts | Adaptive stopped at 8 / gate observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full10 | 20 | 9 | 9 | 11 | 0 | 0 | 0 | 0 | 49.0 | — |
| PackedStorage10 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.3 | — |
| AdaptiveStep8 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.0 | 6 / 20 |

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 | AdaptiveStep8 vs PackedStorage10 |
|---|---:|---:|---:|
| Supplied accuracy | -0.07% [-2.80, +3.56] (n=9); 17.59 → 16.74 mm | -0.16% [-2.40, +1.50] (n=9); 17.59 → 17.78 mm | -0.05% [-2.51, +1.83] (n=20); 15.17 → 15.10 mm |
| Supplied completeness | +0.40% [-2.08, +4.22] (n=9); 20.86 → 22.13 mm | -0.79% [-2.89, +0.92] (n=9); 20.86 → 19.38 mm | -0.37% [-2.87, +1.34] (n=20); 20.73 → 19.92 mm |
| Native accuracy | -0.24% [-3.02, +3.16] (n=9); 17.11 → 16.59 mm | -0.75% [-3.31, +1.28] (n=9); 17.11 → 17.59 mm | -0.31% [-2.63, +1.45] (n=20); 15.08 → 15.04 mm |
| Native completeness | +0.05% [-2.92, +3.67] (n=9); 21.83 → 22.38 mm | -0.22% [-3.08, +2.20] (n=9); 21.83 → 20.06 mm | +0.24% [-2.31, +2.14] (n=20); 21.11 → 20.11 mm |
| Warm supplied | -62.64% [-74.35, -45.88] (n=9); 64.18 → 22.50 s | -64.47% [-75.09, -49.41] (n=9); 64.18 → 22.65 s | -2.42% [-5.95, +0.91] (n=20); 22.53 → 22.88 s |
| Cold supplied | -47.95% [-60.55, -31.96] (n=9); 85.46 → 43.91 s | -49.38% [-61.29, -34.40] (n=9); 85.46 → 43.90 s | -1.40% [-3.21, +0.28] (n=20); 43.91 → 44.16 s |
| Warm native | -62.65% [-74.36, -45.88] (n=9); 64.16 → 22.48 s | -64.48% [-75.10, -49.41] (n=9); 64.16 → 22.64 s | -2.43% [-5.96, +0.91] (n=20); 22.51 → 22.86 s |
| Cold native | -47.95% [-60.55, -31.96] (n=9); 85.43 → 43.89 s | -49.38% [-61.29, -34.40] (n=9); 85.43 → 43.88 s | -1.41% [-3.21, +0.28] (n=20); 43.89 → 44.15 s |
| Peak allocated supplied | -21.98% [-21.98, -21.98] (n=9); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=9); 8009.66 → 6249.26 MiB | -0.00% [-0.00, -0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved supplied | -15.73% [-16.17, -15.28] (n=9); 8754.00 → 7358.00 MiB | -15.81% [-16.29, -15.38] (n=9); 8754.00 → 7358.00 MiB | +0.17% [-0.16, +0.54] (n=20); 7358.00 → 7358.00 MiB |
| Peak allocated native | -21.98% [-21.98, -21.98] (n=9); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=9); 8009.66 → 6249.26 MiB | -0.00% [-0.00, -0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved native | -15.73% [-16.17, -15.28] (n=9); 8754.00 → 7358.00 MiB | -15.81% [-16.29, -15.38] (n=9); 8754.00 → 7358.00 MiB | +0.17% [-0.16, +0.54] (n=20); 7358.00 → 7358.00 MiB |
| Occupied, delivered | -41.30% [-53.84, -26.08] (n=9); 99.34 → 58.21 s | -43.00% [-54.66, -29.05] (n=9); 99.34 → 57.41 s | -1.54% [-3.12, -0.00] (n=20); 57.99 → 57.54 s |
| Occupied, all observed attempts | -57.97% [-64.13, -49.72] (n=20); 180.68 → 57.99 s | -58.62% [-64.47, -50.90] (n=20); 180.68 → 57.54 s | -1.54% [-3.12, -0.00] (n=20); 57.99 → 57.54 s |

## kitti

KITTI raw synchronized rectified left color (image_02) plus measured Velodyne HDL-64E. Released calibrated transforms project direct scan returns to the patch-aligned RGB lattice. Pixels retain the nearest camera-axis metric depth and measured 3D hit, limited to 0.5–100 m; rays lacking returns are unscored. Released OXTS GPS/IMU and calibrated lever arm give W2C, re-expressed relative to the first RGB camera. Sparse coverage, rolling scan timing, viewpoint occlusion, dynamic motion and pose uncertainty affect comparisons. The sparse reference directly supports valid-pixel depth metrics. Dense normal or visible surface completeness claims require separate validation. Sites are distinct local road segments, one window per drive and ≥250 m between all inter-window GPS sample pairs.

20 windows across 20 physical site groups.

Valid reference fraction per view ranges from 19.2% to 23.8%, with a median of 22.7%.

| Method | Scheduled | Delivered | Scored | Timeout | OOM | Method error | Infrastructure | Late | Occupied min, observed attempts | Adaptive stopped at 8 / gate observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full10 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 17.5 | — |
| PackedStorage10 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 16.0 | — |
| AdaptiveStep8 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 16.0 | 0 / 20 |

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 | AdaptiveStep8 vs PackedStorage10 |
|---|---:|---:|---:|
| Supplied accuracy | +0.48% [-2.32, +3.73] (n=20); 304.44 → 309.26 mm | +0.33% [-1.16, +2.01] (n=20); 304.44 → 306.76 mm | -0.15% [-3.83, +3.48] (n=20); 309.26 → 306.76 mm |
| Supplied completeness | -0.01% [-2.78, +3.10] (n=20); 315.35 → 317.64 mm | +0.25% [-1.46, +1.94] (n=20); 315.35 → 316.82 mm | +0.26% [-3.40, +4.17] (n=20); 317.64 → 316.82 mm |
| Native accuracy | -0.28% [-3.97, +3.57] (n=20); 316.35 → 313.36 mm | -0.07% [-1.79, +2.01] (n=20); 316.35 → 306.71 mm | +0.21% [-3.49, +3.65] (n=20); 313.36 → 306.71 mm |
| Native completeness | -0.75% [-4.10, +2.67] (n=20); 322.11 → 314.19 mm | +0.07% [-1.71, +1.91] (n=20); 322.11 → 315.16 mm | +0.82% [-2.95, +4.74] (n=20); 314.19 → 315.16 mm |
| Warm supplied | -21.92% [-24.19, -19.00] (n=20); 18.67 → 14.59 s | -20.36% [-22.55, -17.81] (n=20); 18.67 → 14.86 s | +2.00% [-2.45, +6.15] (n=20); 14.59 → 14.86 s |
| Cold supplied | -10.91% [-13.29, -8.11] (n=20); 39.48 → 35.60 s | -10.94% [-12.63, -9.43] (n=20); 39.48 → 35.57 s | -0.03% [-2.97, +2.18] (n=20); 35.60 → 35.57 s |
| Warm native | -21.89% [-24.16, -18.97] (n=20); 18.64 → 14.56 s | -20.32% [-22.52, -17.77] (n=20); 18.64 → 14.84 s | +2.02% [-2.45, +6.16] (n=20); 14.56 → 14.84 s |
| Cold native | -10.89% [-13.27, -8.08] (n=20); 39.45 → 35.57 s | -10.92% [-12.61, -9.39] (n=20); 39.45 → 35.56 s | -0.03% [-2.97, +2.18] (n=20); 35.57 → 35.56 s |
| Peak allocated supplied | -17.66% [-17.66, -17.66] (n=20); 6526.81 → 5373.96 MiB | -17.66% [-17.66, -17.66] (n=20); 6526.81 → 5373.96 MiB | +0.00% [+0.00, +0.00] (n=20); 5373.96 → 5373.96 MiB |
| Peak reserved supplied | -17.43% [-17.52, -17.35] (n=20); 6660.00 → 5500.00 MiB | -17.46% [-17.54, -17.40] (n=20); 6660.00 → 5500.00 MiB | -0.04% [-0.11, +0.04] (n=20); 5500.00 → 5500.00 MiB |
| Peak allocated native | -17.66% [-17.66, -17.66] (n=20); 6526.81 → 5373.96 MiB | -17.66% [-17.66, -17.66] (n=20); 6526.81 → 5373.96 MiB | +0.00% [+0.00, +0.00] (n=20); 5373.96 → 5373.96 MiB |
| Peak reserved native | -17.43% [-17.52, -17.35] (n=20); 6660.00 → 5500.00 MiB | -17.46% [-17.54, -17.40] (n=20); 6660.00 → 5500.00 MiB | -0.04% [-0.11, +0.04] (n=20); 5500.00 → 5500.00 MiB |
| Occupied, delivered | -8.39% [-10.73, -5.89] (n=20); 50.75 → 46.94 s | -8.64% [-10.34, -7.21] (n=20); 50.75 → 47.01 s | -0.27% [-2.86, +1.54] (n=20); 46.94 → 47.01 s |
| Occupied, all observed attempts | -8.39% [-10.73, -5.89] (n=20); 50.75 → 46.94 s | -8.64% [-10.34, -7.21] (n=20); 50.75 → 47.01 s | -0.27% [-2.86, +1.54] (n=20); 46.94 → 47.01 s |

## scenenn

Measured Asus Xtion PRO RGB-D from the published SceneNN ONI streams and registered trajectories. Use publisher synchronized RGB/depth indices (33 ms tolerance), released checkerboard-derived pinhole calibration and camera-to-world alignments from the published RGB-D reconstruction. Depth is 16-bit axial millimeters captured on the registered color grid, with valid range 0.4–2.5 m. Points are direct measured depth unprojected into the case world using those published poses. The poses are RGB-D registration estimates and can drift. Raw missing returns remain unscored. Each case is one distinct named physical room evidenced by the publisher's scene supplement.

20 windows across 20 physical site groups.

Valid reference fraction per view ranges from 65.6% to 89.6%, with a median of 87.5%.

| Method | Scheduled | Delivered | Scored | Timeout | OOM | Method error | Infrastructure | Late | Occupied min, observed attempts | Adaptive stopped at 8 / gate observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full10 | 20 | 11 | 11 | 9 | 0 | 0 | 0 | 0 | 46.3 | — |
| PackedStorage10 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.3 | — |
| AdaptiveStep8 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 18.9 | 7 / 20 |

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 | AdaptiveStep8 vs PackedStorage10 |
|---|---:|---:|---:|
| Supplied accuracy | -9.06% [-24.46, +0.87] (n=11); 9.24 → 8.19 mm | -0.99% [-2.87, +0.85] (n=11); 9.24 → 8.73 mm | +8.88% [-1.38, +25.59] (n=20); 6.80 → 7.64 mm |
| Supplied completeness | -8.59% [-20.68, +1.04] (n=11); 10.00 → 9.31 mm | -3.80% [-8.78, -0.24] (n=11); 10.00 → 10.07 mm | +6.27% [-1.65, +18.26] (n=20); 8.38 → 8.23 mm |
| Native accuracy | -8.85% [-24.39, +1.03] (n=11); 8.98 → 8.42 mm | -0.58% [-2.59, +1.18] (n=11); 8.98 → 8.52 mm | +9.08% [-1.17, +25.93] (n=20); 6.72 → 7.58 mm |
| Native completeness | -8.91% [-21.87, +1.27] (n=11); 10.49 → 8.77 mm | -3.17% [-8.05, +0.72] (n=11); 10.49 → 10.48 mm | +7.02% [-1.18, +19.94] (n=20); 8.69 → 8.60 mm |
| Warm supplied | -61.21% [-72.72, -44.42] (n=11); 71.79 → 23.00 s | -62.64% [-73.54, -46.95] (n=11); 71.79 → 22.98 s | -4.75% [-8.86, -0.64] (n=20); 23.02 → 23.03 s |
| Cold supplied | -47.18% [-59.21, -31.70] (n=11); 93.35 → 43.97 s | -48.13% [-59.88, -33.02] (n=11); 93.35 → 43.72 s | -2.42% [-4.45, -0.44] (n=20); 43.93 → 43.71 s |
| Warm native | -61.22% [-72.74, -44.43] (n=11); 71.76 → 22.99 s | -62.65% [-73.55, -46.95] (n=11); 71.76 → 22.96 s | -4.74% [-8.86, -0.63] (n=20); 23.00 → 23.01 s |
| Cold native | -47.19% [-59.21, -31.69] (n=11); 93.33 → 43.95 s | -48.13% [-59.88, -33.02] (n=11); 93.33 → 43.71 s | -2.41% [-4.44, -0.43] (n=20); 43.92 → 43.69 s |
| Peak allocated supplied | -21.98% [-21.98, -21.98] (n=11); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=11); 8009.66 → 6249.26 MiB | -0.00% [-0.00, -0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved supplied | -15.91% [-16.17, -15.65] (n=11); 8716.00 → 7358.00 MiB | -15.76% [-16.09, -15.44] (n=11); 8716.00 → 7358.00 MiB | +0.30% [+0.07, +0.57] (n=20); 7338.00 → 7358.00 MiB |
| Peak allocated native | -21.98% [-21.98, -21.98] (n=11); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=11); 8009.66 → 6249.26 MiB | -0.00% [-0.00, -0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved native | -15.91% [-16.17, -15.65] (n=11); 8716.00 → 7358.00 MiB | -15.76% [-16.09, -15.44] (n=11); 8716.00 → 7358.00 MiB | +0.30% [+0.07, +0.57] (n=20); 7338.00 → 7358.00 MiB |
| Occupied, delivered | -40.66% [-52.52, -26.11] (n=11); 106.93 → 58.11 s | -41.43% [-52.98, -27.20] (n=11); 106.93 → 58.04 s | -2.12% [-3.97, -0.28] (n=20); 57.96 → 58.07 s |
| Occupied, all observed attempts | -55.03% [-62.01, -45.58] (n=20); 163.68 → 57.96 s | -55.99% [-62.90, -46.56] (n=20); 163.68 → 58.07 s | -2.12% [-3.97, -0.28] (n=20); 57.96 → 58.07 s |

## sun3d

Real SUN3D RGB-D indoor spaces. Princeton 3DMatch packages synchronized 24-bit RGB and aligned 16-bit Kinect axial depth in millimetres, calibrated intrinsics and per-frame camera-to-world poses from RGB-D registration. Positive released measurements are unprojected into metric world XYZ. Registration poses are estimates.

20 windows across 20 physical site groups.

Valid reference fraction per view ranges from 47.5% to 88.8%, with a median of 84.1%.

| Method | Scheduled | Delivered | Scored | Timeout | OOM | Method error | Infrastructure | Late | Occupied min, observed attempts | Adaptive stopped at 8 / gate observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full10 | 20 | 8 | 8 | 12 | 0 | 0 | 0 | 0 | 47.1 | — |
| PackedStorage10 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.3 | — |
| AdaptiveStep8 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.2 | 3 / 20 |

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 | AdaptiveStep8 vs PackedStorage10 |
|---|---:|---:|---:|
| Supplied accuracy | +0.44% [-1.24, +2.16] (n=8); 18.11 → 18.14 mm | -0.95% [-4.61, +2.14] (n=8); 18.11 → 18.19 mm | +3.96% [-0.83, +10.34] (n=20); 23.93 → 24.24 mm |
| Supplied completeness | +0.17% [-1.23, +1.76] (n=8); 27.72 → 28.53 mm | -2.10% [-5.70, +0.99] (n=8); 27.72 → 27.10 mm | +1.08% [-2.05, +4.88] (n=20); 30.94 → 31.20 mm |
| Native accuracy | +1.19% [-0.40, +2.82] (n=8); 16.53 → 17.00 mm | -1.70% [-4.78, +0.81] (n=8); 16.53 → 16.59 mm | +2.95% [-1.36, +8.10] (n=20); 22.61 → 23.23 mm |
| Native completeness | +0.47% [-0.71, +1.89] (n=8); 28.79 → 29.24 mm | -1.92% [-5.09, +0.75] (n=8); 28.79 → 27.05 mm | +0.10% [-2.53, +2.92] (n=20); 31.46 → 31.16 mm |
| Warm supplied | -48.42% [-59.27, -36.24] (n=8); 41.81 → 22.77 s | -50.60% [-61.58, -38.77] (n=8); 41.81 → 23.41 s | -0.40% [-3.86, +2.58] (n=20); 22.74 → 23.40 s |
| Cold supplied | -33.79% [-44.01, -23.26] (n=8); 62.82 → 43.73 s | -34.50% [-45.08, -23.98] (n=8); 62.82 → 44.19 s | +0.65% [-0.71, +1.85] (n=20); 43.76 → 44.41 s |
| Warm native | -48.42% [-59.28, -36.23] (n=8); 41.79 → 22.75 s | -50.60% [-61.59, -38.75] (n=8); 41.79 → 23.40 s | -0.40% [-3.86, +2.58] (n=20); 22.72 → 23.38 s |
| Cold native | -33.78% [-44.01, -23.25] (n=8); 62.79 → 43.71 s | -34.49% [-45.08, -23.97] (n=8); 62.79 → 44.17 s | +0.65% [-0.71, +1.85] (n=20); 43.74 → 44.40 s |
| Peak allocated supplied | -21.98% [-21.98, -21.98] (n=8); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=8); 8009.66 → 6249.26 MiB | -0.00% [-0.00, +0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved supplied | -15.52% [-15.74, -15.29] (n=8); 8716.00 → 7378.00 MiB | -15.24% [-15.61, -14.81] (n=8); 8716.00 → 7388.00 MiB | +0.57% [+0.13, +1.03] (n=20); 7338.00 → 7348.00 MiB |
| Peak allocated native | -21.98% [-21.98, -21.98] (n=8); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=8); 8009.66 → 6249.26 MiB | -0.00% [-0.00, +0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved native | -15.52% [-15.74, -15.29] (n=8); 8716.00 → 7378.00 MiB | -15.24% [-15.61, -14.81] (n=8); 8716.00 → 7388.00 MiB | +0.57% [+0.13, +1.03] (n=20); 7338.00 → 7348.00 MiB |
| Occupied, delivered | -27.61% [-37.11, -18.09] (n=8); 76.39 → 58.03 s | -29.18% [-38.78, -20.14] (n=8); 76.39 → 57.94 s | -0.49% [-1.85, +0.71] (n=20); 57.80 → 58.05 s |
| Occupied, all observed attempts | -55.76% [-62.90, -46.26] (n=20); 180.69 → 57.80 s | -55.98% [-62.90, -46.88] (n=20); 180.69 → 58.05 s | -0.49% [-1.85, +0.71] (n=20); 57.80 → 58.05 s |

## tum_rgbd

Real registered TUM RGB-D 16-bit axial RGB-camera depth divided by 5,000. TUM publishes its depth-scale corrections in the existing images. Use common pinhole output with publisher color intrinsics and lens model; Freiburg3 is already undistorted. Use one-to-one RGB/depth association within 20 ms and supplied mocap C2W orientation/translation interpolated to each timestamp. Transform actual depth returns into the RGB camera with both poses, keep nearest measured positive-z points on that RGB lattice (0.4–5 m) and mask missing returns. Room windows share sites; apply site/recording-aware uncertainty rather than treating them as independent physical sites.

20 windows across 3 physical site groups.

Valid reference fraction per view ranges from 30.0% to 83.0%, with a median of 70.4%.

- freiburg3_location_unresolved contains freiburg3_large_cabinet (5 windows), freiburg3_teddy (5 windows).
- freiburg1_office contains freiburg1_room (5 windows).
- freiburg2_industrial_hall contains freiburg2_desk (5 windows).

| Method | Scheduled | Delivered | Scored | Timeout | OOM | Method error | Infrastructure | Late | Occupied min, observed attempts | Adaptive stopped at 8 / gate observed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Full10 | 20 | 15 | 15 | 5 | 0 | 0 | 0 | 0 | 38.3 | — |
| PackedStorage10 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.4 | — |
| AdaptiveStep8 | 20 | 20 | 20 | 0 | 0 | 0 | 0 | 0 | 19.0 | 5 / 20 |

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 | AdaptiveStep8 vs PackedStorage10 |
|---|---:|---:|---:|
| Supplied accuracy | +7.17% [-1.40, +22.71] (n=15); 19.36 → 20.45 mm | +6.34% [+1.29, +17.19] (n=15); 19.36 → 20.87 mm | -0.46% [-4.92, +3.44] (n=20); 20.99 → 20.92 mm |
| Supplied completeness | +8.00% [-3.39, +26.87] (n=15); 22.63 → 23.58 mm | +5.52% [-0.67, +17.54] (n=15); 22.63 → 22.23 mm | -1.54% [-6.57, +3.72] (n=20); 23.97 → 22.41 mm |
| Native accuracy | +7.11% [-1.28, +22.08] (n=15); 19.69 → 20.71 mm | +6.30% [+0.87, +17.62] (n=15); 19.69 → 20.12 mm | -0.54% [-4.13, +2.98] (n=20); 21.09 → 20.65 mm |
| Native completeness | +5.67% [-3.68, +19.53] (n=15); 23.47 → 23.67 mm | +4.34% [-0.37, +13.42] (n=15); 23.47 → 22.42 mm | -0.89% [-4.74, +3.61] (n=20); 24.82 → 22.97 mm |
| Warm supplied | -43.10% [-57.75, -18.01] (n=15); 31.76 → 22.65 s | -46.63% [-57.01, -30.94] (n=15); 31.76 → 22.86 s | -4.50% [-12.63, +1.48] (n=20); 22.68 → 22.74 s |
| Cold supplied | -30.40% [-43.82, -9.00] (n=15); 52.09 → 43.65 s | -32.62% [-43.62, -17.16] (n=15); 52.09 → 44.19 s | -2.17% [-6.56, +0.30] (n=20); 43.57 → 43.77 s |
| Warm native | -43.11% [-57.76, -18.00] (n=15); 31.73 → 22.60 s | -46.63% [-57.02, -30.94] (n=15); 31.73 → 22.83 s | -4.50% [-12.65, +1.49] (n=20); 22.66 → 22.73 s |
| Cold native | -30.40% [-43.83, -8.99] (n=15); 52.07 → 43.60 s | -32.62% [-43.62, -17.15] (n=15); 52.07 → 44.17 s | -2.17% [-6.57, +0.30] (n=20); 43.55 → 43.74 s |
| Peak allocated supplied | -21.98% [-21.98, -21.98] (n=15); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=15); 8009.66 → 6249.26 MiB | -0.00% [-0.00, +0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved supplied | -15.75% [-16.20, -15.42] (n=15); 8716.00 → 7358.00 MiB | -15.41% [-16.20, -14.84] (n=15); 8716.00 → 7378.00 MiB | +0.48% [+0.27, +0.84] (n=20); 7348.00 → 7378.00 MiB |
| Peak allocated native | -21.98% [-21.98, -21.98] (n=15); 8009.66 → 6249.26 MiB | -21.98% [-21.98, -21.98] (n=15); 8009.66 → 6249.26 MiB | -0.00% [-0.00, +0.00] (n=20); 6249.26 → 6249.26 MiB |
| Peak reserved native | -15.75% [-16.20, -15.42] (n=15); 8716.00 → 7358.00 MiB | -15.41% [-16.20, -14.84] (n=15); 8716.00 → 7378.00 MiB | +0.48% [+0.27, +0.84] (n=20); 7348.00 → 7378.00 MiB |
| Occupied, delivered | -26.44% [-38.23, -6.65] (n=15); 70.44 → 57.49 s | -28.16% [-38.26, -12.66] (n=15); 70.44 → 57.67 s | -2.14% [-6.05, -0.08] (n=20); 57.77 → 57.44 s |
| Occupied, all observed attempts | -44.49% [-50.36, -40.82] (n=20); 96.77 → 57.77 s | -45.68% [-53.37, -40.87] (n=20); 96.77 → 57.44 s | -2.14% [-6.05, -0.08] (n=20); 57.77 → 57.44 s |

