# PackedStorage40 versus NativeTCO40 on six120

Both methods have a 40-Adam-update horizon on the same 120 registered five-view windows. Each RTX 3080 attempt uses an allocator cap of 8,960 MiB and a 210-second occupied limit including 30 seconds reserved for teardown. Each timeout-qualified window has at most one reversed-order retry of both methods. The recovery view selects the earliest pass where both methods completed on a window. Geometry requires both scores on that pass.

Accuracy is the mean nearest-neighbor error from prediction to ground truth and completeness reverses that direction. Both use the registered valid reference support, the Phase 1 similarity fit and 0.1 m rigid ICP. Supplied and native camera errors are reported separately. Lower is better for error, time and memory.

Paired percentage changes use geometric means of within-window PackedStorage40/NativeTCO40 ratios. Windows receive equal weight within a recording, recordings within a site, and sites within a dataset. Across datasets each dataset receives equal weight. The absolute all-dataset error means use the same hierarchy, and dataset tables give medians over their matched windows. Descriptive percentile intervals and one-sided 95% upper bounds resample sites within each dataset while retaining their recordings and windows. An upper bound at or below +5% supports that threshold for the reported endpoint and matched subset. Intervals require at least two represented sites in each contributing dataset.

Warm seconds are from a CPU-resident checkpoint to exported geometry. Occupied seconds include setup, execution, diagnostic export and teardown. Paired occupied ratios use completed pairs. The attempt ledger includes all scheduled work and sums recorded occupancy, including failed runs and retries. The zero-retry warm ratios condition on both completed arms recording zero allocator retries. Delivery and scoring exclusions can change the mix of windows represented in the matched effects.

## Coverage and occupied time

| Dataset | Planned windows | First completed pairs | First scored pairs | Retry windows | Retry completed pairs | Earliest completed pairs | Earliest scored pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| argoverse2 | 20 | 0 | 0 | 20 | 20 | 20 | 20 |
| arkitscenes | 20 | 0 | 0 | 20 | 1 | 1 | 1 |
| kitti | 20 | 20 | 20 | 0 | 0 | 20 | 20 |
| scenenn | 20 | 11 | 11 | 9 | 0 | 11 | 11 |
| sun3d | 20 | 0 | 0 | 20 | 20 | 20 | 20 |
| tum_rgbd | 20 | 20 | 20 | 0 | 0 | 20 | 20 |

| Dataset | Pass | Method | Scheduled | Pending | Model outcomes | Occupied min | Failed occupied min |
|---|---|---|---:|---:|---|---:|---:|
| argoverse2 | first | NativeTCO40 | 20 | 0 | timeout 20 | 60.3 (20 attempts) | 60.3 |
| argoverse2 | first | PackedStorage40 | 20 | 0 | completed 20 | 35.9 (20 attempts) | 0.0 |
| argoverse2 | retry | NativeTCO40 | 20 | 0 | completed 20 | 35.9 (20 attempts) | 0.0 |
| argoverse2 | retry | PackedStorage40 | 20 | 0 | completed 20 | 33.9 (20 attempts) | 0.0 |
| arkitscenes | first | NativeTCO40 | 20 | 0 | timeout 20 | 60.2 (20 attempts) | 60.2 |
| arkitscenes | first | PackedStorage40 | 20 | 0 | completed 20 | 36.3 (20 attempts) | 0.0 |
| arkitscenes | retry | NativeTCO40 | 20 | 0 | completed 1, timeout 19 | 59.8 (20 attempts) | 57.3 |
| arkitscenes | retry | PackedStorage40 | 20 | 0 | completed 20 | 35.6 (20 attempts) | 0.0 |
| kitti | first | NativeTCO40 | 20 | 0 | completed 20 | 26.1 (20 attempts) | 0.0 |
| kitti | first | PackedStorage40 | 20 | 0 | completed 20 | 24.8 (20 attempts) | 0.0 |
| kitti | retry | NativeTCO40 | 0 | 0 | — | 0.0 (0 attempts) | 0.0 |
| kitti | retry | PackedStorage40 | 0 | 0 | — | 0.0 (0 attempts) | 0.0 |
| scenenn | first | NativeTCO40 | 20 | 0 | completed 11, timeout 9 | 47.3 (20 attempts) | 27.1 |
| scenenn | first | PackedStorage40 | 20 | 0 | completed 20 | 35.0 (20 attempts) | 0.0 |
| scenenn | retry | NativeTCO40 | 9 | 0 | timeout 9 | 27.1 (9 attempts) | 27.1 |
| scenenn | retry | PackedStorage40 | 9 | 0 | completed 9 | 15.9 (9 attempts) | 0.0 |
| sun3d | first | NativeTCO40 | 20 | 0 | timeout 20 | 60.3 (20 attempts) | 60.3 |
| sun3d | first | PackedStorage40 | 20 | 0 | completed 20 | 36.3 (20 attempts) | 0.0 |
| sun3d | retry | NativeTCO40 | 20 | 0 | completed 20 | 36.3 (20 attempts) | 0.0 |
| sun3d | retry | PackedStorage40 | 20 | 0 | completed 20 | 33.7 (20 attempts) | 0.0 |
| tum_rgbd | first | NativeTCO40 | 20 | 0 | completed 20 | 36.1 (20 attempts) | 0.0 |
| tum_rgbd | first | PackedStorage40 | 20 | 0 | completed 20 | 33.8 (20 attempts) | 0.0 |
| tum_rgbd | retry | NativeTCO40 | 0 | 0 | — | 0.0 (0 attempts) | 0.0 |
| tum_rgbd | retry | PackedStorage40 | 0 | 0 | — | 0.0 (0 attempts) | 0.0 |
| **All datasets** | both | NativeTCO40 | 189 | 0 | completed 92, timeout 97 | 449.4 (189 attempts) | 292.3 |
| **All datasets** | both | PackedStorage40 | 189 | 0 | completed 189 | 321.3 (189 attempts) | 0.0 |

## Equal-dataset estimates for first pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | — | — | — | — | — | — |
| Supplied completeness | — | — | — | — | — | — |
| Native accuracy | — | — | — | — | — | — |
| Native completeness | — | — | — | — | — | — |
| Warm supplied | — | — | — | — | — | — |
| Warm native | — | — | — | — | — | — |
| Peak allocated supplied | — | — | — | — | — | — |
| Peak reserved supplied | — | — | — | — | — | — |
| Peak allocated native | — | — | — | — | — | — |
| Peak reserved native | — | — | — | — | — | — |
| Occupied, completed pairs | — | — | — | — | — | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

## Equal-dataset estimates for earliest complete same-pass pairs

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 92 | 212.94 mm | 213.36 mm | +0.35% | — | — |
| Supplied completeness | 92 | 242.79 mm | 249.85 mm | +0.11% | — | — |
| Native accuracy | 92 | 213.73 mm | 213.02 mm | +0.13% | — | — |
| Native completeness | 92 | 245.10 mm | 250.93 mm | +0.29% | — | — |
| Warm supplied | 92 | — | — | -15.07% | — | — |
| Warm native | 92 | — | — | -15.06% | — | — |
| Peak allocated supplied | 92 | — | — | -21.28% | — | — |
| Peak reserved supplied | 92 | — | — | -17.28% | — | — |
| Peak allocated native | 92 | — | — | -21.28% | — | — |
| Peak reserved native | 92 | — | — | -17.28% | — | — |
| Occupied, completed pairs | 92 | — | — | -10.46% | — | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

## argoverse2

AV2 Sensor official validation split. Sparse measured LiDAR in the publisher's ego frame at sweep timestamp, mapped via interpolated city poses into undistorted front-left RGB within 25 ms. For each 518×392 RGB lattice pixel, retain the nearest valid sample in 0.5–80 m camera axial range. No depth completion. Reference world coordinates use city axes and the first camera center as origin. Dynamic objects remain within the sensor timing limit.

Valid ground-truth support spans 5.3%–8.8% of the raster per view with median 7.7%. The roster spans 20 physical site groups.

### First pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | — | — | — | — | — | — |
| Supplied completeness | — | — | — | — | — | — |
| Native accuracy | — | — | — | — | — | — |
| Native completeness | — | — | — | — | — | — |
| Warm supplied | — | — | — | — | — | — |
| Warm native | — | — | — | — | — | — |
| Peak allocated supplied | — | — | — | — | — | — |
| Peak reserved supplied | — | — | — | — | — | — |
| Peak allocated native | — | — | — | — | — | — |
| Peak reserved native | — | — | — | — | — | — |
| Occupied, completed pairs | — | — | — | — | — | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

### Earliest complete same-pass pairs

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 20 | 726.37 mm | 718.06 mm | -0.47% | [-5.99%, +6.00%] | +4.82% (≤ +5%) |
| Supplied completeness | 20 | 812.48 mm | 788.81 mm | -1.11% | [-7.16%, +6.01%] | +4.72% (≤ +5%) |
| Native accuracy | 20 | 730.22 mm | 711.24 mm | -0.55% | [-6.14%, +5.90%] | +4.66% (≤ +5%) |
| Native completeness | 20 | 808.88 mm | 791.63 mm | -1.32% | [-7.14%, +5.40%] | +4.29% (≤ +5%) |
| Warm supplied | 20 | 74.03 s | 68.48 s | -7.74% | [-8.59%, -6.97%] | — |
| Warm native | 20 | 74.00 s | 68.46 s | -7.72% | [-8.58%, -6.95%] | — |
| Peak allocated supplied | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 20 | 8916.00 MiB | 7368.00 MiB | -17.28% | [-17.49%, -17.06%] | — |
| Peak allocated native | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 20 | 8916.00 MiB | 7368.00 MiB | -17.28% | [-17.49%, -17.06%] | — |
| Occupied, completed pairs | 20 | 107.09 s | 101.54 s | -5.43% | [-6.13%, -4.78%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

- Supplied accuracy ranged from -22.6% (`av2__0bae3b5e_417d_3b03_abaa_806b433233b8`, -192.3 mm) to +50.6% (`av2__92b900b1_ac4a_3d41_b118_e42c66382c91`, +275.7 mm). 5 of 20 pairs exceeded +5%.
- Supplied completeness ranged from -23.0% (`av2__d1395998_7e8a_417d_91e9_5ca6ec045ee1`, -181.0 mm) to +47.8% (`av2__92b900b1_ac4a_3d41_b118_e42c66382c91`, +284.7 mm). 3 of 20 pairs exceeded +5%.
- Native accuracy ranged from -23.0% (`av2__0bae3b5e_417d_3b03_abaa_806b433233b8`, -195.7 mm) to +49.4% (`av2__92b900b1_ac4a_3d41_b118_e42c66382c91`, +270.0 mm). 6 of 20 pairs exceeded +5%.
- Native completeness ranged from -23.3% (`av2__d1395998_7e8a_417d_91e9_5ca6ec045ee1`, -184.4 mm) to +46.6% (`av2__92b900b1_ac4a_3d41_b118_e42c66382c91`, +278.1 mm). 4 of 20 pairs exceeded +5%.

## arkitscenes

ARKitScenes Validation publisher synchronized RGB, per-frame pinhole, metric axial LiDAR depth and timestamped six-DoF poses. Foremost source sample per resized RGB pixel, world XYZ in metres. Published visit, explicit site and laser-scan keys identify groups; the panel uses one window per group.

Valid ground-truth support spans 23.8%–24.2% of the raster per view with median 24.2%. The roster spans 20 physical site groups.

### First pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | — | — | — | — | — | — |
| Supplied completeness | — | — | — | — | — | — |
| Native accuracy | — | — | — | — | — | — |
| Native completeness | — | — | — | — | — | — |
| Warm supplied | — | — | — | — | — | — |
| Warm native | — | — | — | — | — | — |
| Peak allocated supplied | — | — | — | — | — | — |
| Peak reserved supplied | — | — | — | — | — | — |
| Peak allocated native | — | — | — | — | — | — |
| Peak reserved native | — | — | — | — | — | — |
| Occupied, completed pairs | — | — | — | — | — | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

### Earliest complete same-pass pairs

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 1 | 47.16 mm | 47.31 mm | +0.31% | — | — |
| Supplied completeness | 1 | 57.78 mm | 57.23 mm | -0.96% | — | — |
| Native accuracy | 1 | 44.43 mm | 44.38 mm | -0.12% | — | — |
| Native completeness | 1 | 60.85 mm | 61.06 mm | +0.34% | — | — |
| Warm supplied | 1 | 120.82 s | 72.84 s | -39.72% | — | — |
| Warm native | 1 | 120.75 s | 72.82 s | -39.70% | — | — |
| Peak allocated supplied | 1 | 8009.69 MiB | 6249.29 MiB | -21.98% | — | — |
| Peak reserved supplied | 1 | 8796.00 MiB | 7318.00 MiB | -16.80% | — | — |
| Peak allocated native | 1 | 8009.69 MiB | 6249.29 MiB | -21.98% | — | — |
| Peak reserved native | 1 | 8796.00 MiB | 7318.00 MiB | -16.80% | — | — |
| Occupied, completed pairs | 1 | 153.39 s | 108.15 s | -29.49% | — | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

- Supplied accuracy ranged from +0.3% (`arkit__422018__42446137__79080011`, +0.1 mm) to +0.3% (`arkit__422018__42446137__79080011`, +0.1 mm). 0 of 1 pairs exceeded +5%.
- Supplied completeness ranged from -1.0% (`arkit__422018__42446137__79080011`, -0.6 mm) to -1.0% (`arkit__422018__42446137__79080011`, -0.6 mm). 0 of 1 pairs exceeded +5%.
- Native accuracy ranged from -0.1% (`arkit__422018__42446137__79080011`, -0.1 mm) to -0.1% (`arkit__422018__42446137__79080011`, -0.1 mm). 0 of 1 pairs exceeded +5%.
- Native completeness ranged from +0.3% (`arkit__422018__42446137__79080011`, +0.2 mm) to +0.3% (`arkit__422018__42446137__79080011`, +0.2 mm). 0 of 1 pairs exceeded +5%.

## kitti

KITTI raw synchronized rectified left color (image_02) plus measured Velodyne HDL-64E. Released calibrated transforms project direct scan returns to the patch-aligned RGB lattice. Pixels retain the nearest camera-axis metric depth and measured 3D hit, limited to 0.5–100 m; rays lacking returns are unscored. Released OXTS GPS/IMU and calibrated lever arm give W2C, re-expressed relative to the first RGB camera. Sparse coverage, rolling scan timing, viewpoint occlusion, dynamic motion and pose uncertainty affect comparisons. The sparse reference directly supports valid-pixel depth metrics. Dense normal or visible surface completeness claims require separate validation. Sites are distinct local road segments, one window per drive and ≥250 m between all inter-window GPS sample pairs.

Valid ground-truth support spans 19.2%–23.8% of the raster per view with median 22.7%. The roster spans 20 physical site groups.

### First pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 20 | 282.80 mm | 268.61 mm | -2.56% | [-5.13%, -0.22%] | -0.56% (≤ +5%) |
| Supplied completeness | 20 | 328.77 mm | 318.13 mm | -0.10% | [-2.89%, +3.25%] | +2.62% (≤ +5%) |
| Native accuracy | 20 | 281.12 mm | 269.84 mm | -2.41% | [-5.05%, -0.04%] | -0.38% (≤ +5%) |
| Native completeness | 20 | 331.83 mm | 329.89 mm | +0.02% | [-2.80%, +3.43%] | +2.78% (≤ +5%) |
| Warm supplied | 20 | 45.47 s | 41.55 s | -8.29% | [-9.21%, -7.38%] | — |
| Warm native | 20 | 45.44 s | 41.53 s | -8.28% | [-9.19%, -7.37%] | — |
| Peak allocated supplied | 20 | 6526.84 MiB | 5373.99 MiB | -17.66% | [-17.66%, -17.66%] | — |
| Peak reserved supplied | 20 | 6680.00 MiB | 5520.00 MiB | -17.55% | [-17.82%, -17.35%] | — |
| Peak allocated native | 20 | 6526.84 MiB | 5373.99 MiB | -17.66% | [-17.66%, -17.66%] | — |
| Peak reserved native | 20 | 6680.00 MiB | 5520.00 MiB | -17.55% | [-17.82%, -17.35%] | — |
| Occupied, completed pairs | 20 | 78.11 s | 74.09 s | -5.07% | [-5.81%, -4.22%] | — |
| Warm supplied, zero retries in both arms | 20 | 45.47 s | 41.55 s | -8.29% | [-9.21%, -7.38%] | — |
| Warm native, zero retries in both arms | 20 | 45.44 s | 41.53 s | -8.28% | [-9.19%, -7.37%] | — |

- Supplied accuracy ranged from -16.2% (`kitti__2011_10_03_drive_0042`, -71.0 mm) to +4.6% (`kitti__2011_09_26_drive_0051`, +24.0 mm). 0 of 20 pairs exceeded +5%.
- Supplied completeness ranged from -12.6% (`kitti__2011_09_26_drive_0028`, -79.1 mm) to +26.9% (`kitti__2011_10_03_drive_0042`, +431.6 mm). 1 of 20 pairs exceeded +5%.
- Native accuracy ranged from -16.4% (`kitti__2011_10_03_drive_0042`, -72.3 mm) to +4.5% (`kitti__2011_09_26_drive_0051`, +23.1 mm). 0 of 20 pairs exceeded +5%.
- Native completeness ranged from -13.0% (`kitti__2011_09_26_drive_0028`, -81.5 mm) to +27.5% (`kitti__2011_10_03_drive_0042`, +430.7 mm). 2 of 20 pairs exceeded +5%.

### Earliest complete same-pass pairs

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 20 | 282.80 mm | 268.61 mm | -2.56% | [-5.13%, -0.22%] | -0.56% (≤ +5%) |
| Supplied completeness | 20 | 328.77 mm | 318.13 mm | -0.10% | [-2.89%, +3.25%] | +2.62% (≤ +5%) |
| Native accuracy | 20 | 281.12 mm | 269.84 mm | -2.41% | [-5.05%, -0.04%] | -0.38% (≤ +5%) |
| Native completeness | 20 | 331.83 mm | 329.89 mm | +0.02% | [-2.80%, +3.43%] | +2.78% (≤ +5%) |
| Warm supplied | 20 | 45.47 s | 41.55 s | -8.29% | [-9.21%, -7.38%] | — |
| Warm native | 20 | 45.44 s | 41.53 s | -8.28% | [-9.19%, -7.37%] | — |
| Peak allocated supplied | 20 | 6526.84 MiB | 5373.99 MiB | -17.66% | [-17.66%, -17.66%] | — |
| Peak reserved supplied | 20 | 6680.00 MiB | 5520.00 MiB | -17.55% | [-17.82%, -17.35%] | — |
| Peak allocated native | 20 | 6526.84 MiB | 5373.99 MiB | -17.66% | [-17.66%, -17.66%] | — |
| Peak reserved native | 20 | 6680.00 MiB | 5520.00 MiB | -17.55% | [-17.82%, -17.35%] | — |
| Occupied, completed pairs | 20 | 78.11 s | 74.09 s | -5.07% | [-5.81%, -4.22%] | — |
| Warm supplied, zero retries in both arms | 20 | 45.47 s | 41.55 s | -8.29% | [-9.21%, -7.38%] | — |
| Warm native, zero retries in both arms | 20 | 45.44 s | 41.53 s | -8.28% | [-9.19%, -7.37%] | — |

- Supplied accuracy ranged from -16.2% (`kitti__2011_10_03_drive_0042`, -71.0 mm) to +4.6% (`kitti__2011_09_26_drive_0051`, +24.0 mm). 0 of 20 pairs exceeded +5%.
- Supplied completeness ranged from -12.6% (`kitti__2011_09_26_drive_0028`, -79.1 mm) to +26.9% (`kitti__2011_10_03_drive_0042`, +431.6 mm). 1 of 20 pairs exceeded +5%.
- Native accuracy ranged from -16.4% (`kitti__2011_10_03_drive_0042`, -72.3 mm) to +4.5% (`kitti__2011_09_26_drive_0051`, +23.1 mm). 0 of 20 pairs exceeded +5%.
- Native completeness ranged from -13.0% (`kitti__2011_09_26_drive_0028`, -81.5 mm) to +27.5% (`kitti__2011_10_03_drive_0042`, +430.7 mm). 2 of 20 pairs exceeded +5%.

## scenenn

Measured Asus Xtion PRO RGB-D from the published SceneNN ONI streams and registered trajectories. Use publisher synchronized RGB/depth indices (33 ms tolerance), released checkerboard-derived pinhole calibration and camera-to-world alignments from the published RGB-D reconstruction. Depth is 16-bit axial millimeters captured on the registered color grid, with valid range 0.4–2.5 m. Points are direct measured depth unprojected into the case world using those published poses. The poses are RGB-D registration estimates and can drift. Raw missing returns remain unscored. Each case is one distinct named physical room evidenced by the publisher's scene supplement.

Valid ground-truth support spans 65.6%–89.6% of the raster per view with median 87.5%. The roster spans 20 physical site groups.

### First pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 11 | 6.88 mm | 7.13 mm | +0.71% | [-0.92%, +2.15%] | +1.95% (≤ +5%) |
| Supplied completeness | 11 | 9.05 mm | 9.83 mm | +0.80% | [-1.16%, +2.87%] | +2.56% (≤ +5%) |
| Native accuracy | 11 | 7.28 mm | 7.58 mm | +0.80% | [-0.45%, +2.06%] | +1.87% (≤ +5%) |
| Native completeness | 11 | 9.13 mm | 9.87 mm | +1.28% | [-0.77%, +3.33%] | +3.02% (≤ +5%) |
| Warm supplied | 11 | 74.83 s | 68.59 s | -9.87% | [-12.82%, -7.73%] | — |
| Warm native | 11 | 74.80 s | 68.57 s | -9.87% | [-12.82%, -7.73%] | — |
| Peak allocated supplied | 11 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 11 | 8914.00 MiB | 7358.00 MiB | -17.33% | [-17.54%, -17.13%] | — |
| Peak allocated native | 11 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 11 | 8914.00 MiB | 7358.00 MiB | -17.33% | [-17.54%, -17.13%] | — |
| Occupied, completed pairs | 11 | 108.46 s | 102.04 s | -6.80% | [-9.27%, -4.95%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

- Supplied accuracy ranged from -5.4% (`scenenn__276`, -0.2 mm) to +3.8% (`scenenn__223`, +0.3 mm). 0 of 11 pairs exceeded +5%.
- Supplied completeness ranged from -5.6% (`scenenn__273`, -0.6 mm) to +8.7% (`scenenn__227`, +0.8 mm). 1 of 11 pairs exceeded +5%.
- Native accuracy ranged from -1.9% (`scenenn__273`, -0.2 mm) to +4.1% (`scenenn__227`, +0.3 mm). 0 of 11 pairs exceeded +5%.
- Native completeness ranged from -5.1% (`scenenn__016`, -0.9 mm) to +8.1% (`scenenn__227`, +0.7 mm). 2 of 11 pairs exceeded +5%.

### Earliest complete same-pass pairs

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 11 | 6.88 mm | 7.13 mm | +0.71% | [-0.92%, +2.15%] | +1.95% (≤ +5%) |
| Supplied completeness | 11 | 9.05 mm | 9.83 mm | +0.80% | [-1.16%, +2.87%] | +2.56% (≤ +5%) |
| Native accuracy | 11 | 7.28 mm | 7.58 mm | +0.80% | [-0.45%, +2.06%] | +1.87% (≤ +5%) |
| Native completeness | 11 | 9.13 mm | 9.87 mm | +1.28% | [-0.77%, +3.33%] | +3.02% (≤ +5%) |
| Warm supplied | 11 | 74.83 s | 68.59 s | -9.87% | [-12.82%, -7.73%] | — |
| Warm native | 11 | 74.80 s | 68.57 s | -9.87% | [-12.82%, -7.73%] | — |
| Peak allocated supplied | 11 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 11 | 8914.00 MiB | 7358.00 MiB | -17.33% | [-17.54%, -17.13%] | — |
| Peak allocated native | 11 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 11 | 8914.00 MiB | 7358.00 MiB | -17.33% | [-17.54%, -17.13%] | — |
| Occupied, completed pairs | 11 | 108.46 s | 102.04 s | -6.80% | [-9.27%, -4.95%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

- Supplied accuracy ranged from -5.4% (`scenenn__276`, -0.2 mm) to +3.8% (`scenenn__223`, +0.3 mm). 0 of 11 pairs exceeded +5%.
- Supplied completeness ranged from -5.6% (`scenenn__273`, -0.6 mm) to +8.7% (`scenenn__227`, +0.8 mm). 1 of 11 pairs exceeded +5%.
- Native accuracy ranged from -1.9% (`scenenn__273`, -0.2 mm) to +4.1% (`scenenn__227`, +0.3 mm). 0 of 11 pairs exceeded +5%.
- Native completeness ranged from -5.1% (`scenenn__016`, -0.9 mm) to +8.1% (`scenenn__227`, +0.7 mm). 2 of 11 pairs exceeded +5%.

## sun3d

Real SUN3D RGB-D indoor spaces. Princeton 3DMatch packages synchronized 24-bit RGB and aligned 16-bit Kinect axial depth in millimetres, calibrated intrinsics and per-frame camera-to-world poses from RGB-D registration. Positive released measurements are unprojected into metric world XYZ. Registration poses are estimates.

Valid ground-truth support spans 47.5%–88.8% of the raster per view with median 84.1%. The roster spans 20 physical site groups.

### First pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | — | — | — | — | — | — |
| Supplied completeness | — | — | — | — | — | — |
| Native accuracy | — | — | — | — | — | — |
| Native completeness | — | — | — | — | — | — |
| Warm supplied | — | — | — | — | — | — |
| Warm native | — | — | — | — | — | — |
| Peak allocated supplied | — | — | — | — | — | — |
| Peak reserved supplied | — | — | — | — | — | — |
| Peak allocated native | — | — | — | — | — | — |
| Peak reserved native | — | — | — | — | — | — |
| Occupied, completed pairs | — | — | — | — | — | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

### Earliest complete same-pass pairs

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 20 | 22.60 mm | 22.20 mm | +3.21% | [-1.17%, +8.31%] | +7.40% (above +5%) |
| Supplied completeness | 20 | 30.26 mm | 30.35 mm | +2.44% | [-0.41%, +6.36%] | +5.62% (above +5%) |
| Native accuracy | 20 | 21.42 mm | 21.18 mm | +2.28% | [-1.82%, +7.04%] | +6.24% (above +5%) |
| Native completeness | 20 | 30.05 mm | 30.51 mm | +2.01% | [-0.57%, +5.00%] | +4.46% (≤ +5%) |
| Warm supplied | 20 | 75.72 s | 68.26 s | -10.20% | [-11.89%, -8.56%] | — |
| Warm native | 20 | 75.69 s | 68.25 s | -10.19% | [-11.88%, -8.55%] | — |
| Peak allocated supplied | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 20 | 8916.00 MiB | 7378.00 MiB | -17.28% | [-17.46%, -17.08%] | — |
| Peak allocated native | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 20 | 8916.00 MiB | 7378.00 MiB | -17.28% | [-17.46%, -17.08%] | — |
| Occupied, completed pairs | 20 | 107.77 s | 101.05 s | -7.06% | [-8.31%, -5.88%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

- Supplied accuracy ranged from -15.2% (`sun3d__mit_46_ted_lab1__ted_lab_2__seq-01__0`, -2.2 mm) to +41.5% (`sun3d__hotel_sf__scan1__seq-01__0`, +4.3 mm). 6 of 20 pairs exceeded +5%.
- Supplied completeness ranged from -7.6% (`sun3d__harvard_c11__hv_c11_2__seq-01__0`, -2.0 mm) to +36.9% (`sun3d__hotel_sf__scan1__seq-01__0`, +5.8 mm). 4 of 20 pairs exceeded +5%.
- Native accuracy ranged from -15.7% (`sun3d__mit_46_ted_lab1__ted_lab_2__seq-01__0`, -2.2 mm) to +40.0% (`sun3d__hotel_sf__scan1__seq-01__0`, +4.2 mm). 6 of 20 pairs exceeded +5%.
- Native completeness ranged from -10.5% (`sun3d__mit_46_ted_lab1__ted_lab_2__seq-01__0`, -1.8 mm) to +25.1% (`sun3d__hotel_sf__scan1__seq-01__0`, +4.8 mm). 3 of 20 pairs exceeded +5%.

## tum_rgbd

Real registered TUM RGB-D 16-bit axial RGB-camera depth divided by 5,000. TUM publishes its depth-scale corrections in the existing images. Use common pinhole output with publisher color intrinsics and lens model; Freiburg3 is already undistorted. Use one-to-one RGB/depth association within 20 ms and supplied mocap C2W orientation/translation interpolated to each timestamp. Transform actual depth returns into the RGB camera with both poses, keep nearest measured positive-z points on that RGB lattice (0.4–5 m) and mask missing returns. Room windows share sites; apply site/recording-aware uncertainty rather than treating them as independent physical sites.

Valid ground-truth support spans 30.0%–83.0% of the raster per view with median 70.4%. The roster spans 3 physical site groups.

### First pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 20 | 17.80 mm | 17.49 mm | +0.98% | [-1.70%, +5.36%] | +3.34% (≤ +5%) |
| Supplied completeness | 20 | 21.45 mm | 21.91 mm | -0.37% | [-6.74%, +7.68%] | +4.52% (≤ +5%) |
| Native accuracy | 20 | 18.77 mm | 18.07 mm | +0.86% | [-1.83%, +5.57%] | +3.33% (≤ +5%) |
| Native completeness | 20 | 22.77 mm | 22.58 mm | -0.58% | [-5.30%, +6.24%] | +3.30% (≤ +5%) |
| Warm supplied | 20 | 74.71 s | 68.50 s | -9.10% | [-10.01%, -8.38%] | — |
| Warm native | 20 | 74.69 s | 68.48 s | -9.09% | [-10.01%, -8.38%] | — |
| Peak allocated supplied | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 20 | 8916.00 MiB | 7378.00 MiB | -17.44% | [-17.57%, -17.37%] | — |
| Peak allocated native | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 20 | 8916.00 MiB | 7378.00 MiB | -17.44% | [-17.57%, -17.37%] | — |
| Occupied, completed pairs | 20 | 107.52 s | 101.34 s | -6.02% | [-7.01%, -5.46%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

- Supplied accuracy ranged from -36.0% (`tum_rgbd__freiburg3_teddy__w03`, -40.2 mm) to +32.4% (`tum_rgbd__freiburg3_teddy__w01`, +37.2 mm). 6 of 20 pairs exceeded +5%.
- Supplied completeness ranged from -39.7% (`tum_rgbd__freiburg1_room__w01`, -8.4 mm) to +49.6% (`tum_rgbd__freiburg2_desk__w03`, +7.3 mm). 5 of 20 pairs exceeded +5%.
- Native accuracy ranged from -35.3% (`tum_rgbd__freiburg3_teddy__w03`, -39.7 mm) to +29.7% (`tum_rgbd__freiburg2_desk__w02`, +21.4 mm). 6 of 20 pairs exceeded +5%.
- Native completeness ranged from -33.7% (`tum_rgbd__freiburg1_room__w01`, -7.5 mm) to +35.8% (`tum_rgbd__freiburg2_desk__w03`, +7.2 mm). 5 of 20 pairs exceeded +5%.

### Earliest complete same-pass pairs

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 20 | 17.80 mm | 17.49 mm | +0.98% | [-1.70%, +5.36%] | +3.34% (≤ +5%) |
| Supplied completeness | 20 | 21.45 mm | 21.91 mm | -0.37% | [-6.74%, +7.68%] | +4.52% (≤ +5%) |
| Native accuracy | 20 | 18.77 mm | 18.07 mm | +0.86% | [-1.83%, +5.57%] | +3.33% (≤ +5%) |
| Native completeness | 20 | 22.77 mm | 22.58 mm | -0.58% | [-5.30%, +6.24%] | +3.30% (≤ +5%) |
| Warm supplied | 20 | 74.71 s | 68.50 s | -9.10% | [-10.01%, -8.38%] | — |
| Warm native | 20 | 74.69 s | 68.48 s | -9.09% | [-10.01%, -8.38%] | — |
| Peak allocated supplied | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 20 | 8916.00 MiB | 7378.00 MiB | -17.44% | [-17.57%, -17.37%] | — |
| Peak allocated native | 20 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 20 | 8916.00 MiB | 7378.00 MiB | -17.44% | [-17.57%, -17.37%] | — |
| Occupied, completed pairs | 20 | 107.52 s | 101.34 s | -6.02% | [-7.01%, -5.46%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

- Supplied accuracy ranged from -36.0% (`tum_rgbd__freiburg3_teddy__w03`, -40.2 mm) to +32.4% (`tum_rgbd__freiburg3_teddy__w01`, +37.2 mm). 6 of 20 pairs exceeded +5%.
- Supplied completeness ranged from -39.7% (`tum_rgbd__freiburg1_room__w01`, -8.4 mm) to +49.6% (`tum_rgbd__freiburg2_desk__w03`, +7.3 mm). 5 of 20 pairs exceeded +5%.
- Native accuracy ranged from -35.3% (`tum_rgbd__freiburg3_teddy__w03`, -39.7 mm) to +29.7% (`tum_rgbd__freiburg2_desk__w02`, +21.4 mm). 6 of 20 pairs exceeded +5%.
- Native completeness ranged from -33.7% (`tum_rgbd__freiburg1_room__w01`, -7.5 mm) to +35.8% (`tum_rgbd__freiburg2_desk__w03`, +7.2 mm). 5 of 20 pairs exceeded +5%.
