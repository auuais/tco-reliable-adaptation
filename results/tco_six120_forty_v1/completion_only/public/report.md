# Optional completion-only sensitivity

The registered primary result includes the first pass and its single symmetric timeout retry. This optional pass revisited both deployments, in original order, once for each window without two scores in the same primary pass. It used the identical frozen 40-update configuration, packets, allocator cap and occupied time limit. Rental compute cost was $0.

For geometry, the earliest pass with both scores supplies the pair. For paired resources, the earliest pass with both models completed supplies the pair. The equal-dataset comparison weights windows within recordings, recordings within physical sites, and sites within datasets. Intervals resample physical sites within datasets. Positive changes indicate larger values for PackedStorage40. Coverage and effects depend on which windows completed and scored under the observed host conditions.

| Dataset | Primary scored pairs | Optional windows | Through scored pairs | Still missing |
|---|---:|---:|---:|---:|
| argoverse2 | 20 | 0 | 20 | 0 |
| arkitscenes | 1 | 19 | 5 | 15 |
| kitti | 20 | 0 | 20 | 0 |
| scenenn | 11 | 9 | 14 | 6 |
| sun3d | 20 | 0 | 20 | 0 |
| tum_rgbd | 20 | 0 | 20 | 0 |

## Optional attempts and occupied time

| Dataset | Method | Scheduled | Model outcomes | Occupied minutes | Failed occupied minutes |
|---|---|---:|---|---:|---:|
| argoverse2 | NativeTCO40 | 0 | — | 0.0 | 0.0 |
| argoverse2 | PackedStorage40 | 0 | — | 0.0 | 0.0 |
| arkitscenes | NativeTCO40 | 19 | completed 4, timeout 15 | 55.0 | 45.2 |
| arkitscenes | PackedStorage40 | 19 | completed 19 | 33.8 | 0.0 |
| kitti | NativeTCO40 | 0 | — | 0.0 | 0.0 |
| kitti | PackedStorage40 | 0 | — | 0.0 | 0.0 |
| scenenn | NativeTCO40 | 9 | completed 3, timeout 6 | 24.7 | 18.1 |
| scenenn | PackedStorage40 | 9 | completed 9 | 16.0 | 0.0 |
| sun3d | NativeTCO40 | 0 | — | 0.0 | 0.0 |
| sun3d | PackedStorage40 | 0 | — | 0.0 | 0.0 |
| tum_rgbd | NativeTCO40 | 0 | — | 0.0 | 0.0 |
| tum_rgbd | PackedStorage40 | 0 | — | 0.0 | 0.0 |

## Primary passes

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

## Through optional pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 99 | 208.39 mm | 208.91 mm | +0.91% | [-1.24%, +3.13%] | +2.78% (≤ +5%) |
| Supplied completeness | 99 | 236.93 mm | 244.22 mm | +1.05% | [-1.26%, +3.50%] | +3.09% (≤ +5%) |
| Native accuracy | 99 | 209.54 mm | 208.98 mm | +0.86% | [-1.25%, +3.02%] | +2.67% (≤ +5%) |
| Native completeness | 99 | 238.93 mm | 244.87 mm | +0.84% | [-1.26%, +3.02%] | +2.68% (≤ +5%) |
| Warm supplied | 99 | — | — | -14.48% | [-16.81%, -11.55%] | — |
| Warm native | 99 | — | — | -14.47% | [-16.80%, -11.54%] | — |
| Peak allocated supplied | 99 | — | — | -21.28% | [-21.28%, -21.28%] | — |
| Peak reserved supplied | 99 | — | — | -17.29% | [-17.37%, -17.20%] | — |
| Peak allocated native | 99 | — | — | -21.28% | [-21.28%, -21.28%] | — |
| Peak reserved native | 99 | — | — | -17.29% | [-17.37%, -17.20%] | — |
| Occupied, completed pairs | 99 | — | — | -10.33% | [-12.26%, -7.98%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

## argoverse2 through the optional pass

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

## arkitscenes through the optional pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 5 | 12.43 mm | 14.05 mm | +4.01% | [-5.39%, +14.34%] | +13.44% (above +5%) |
| Supplied completeness | 5 | 15.89 mm | 18.96 mm | +4.57% | [-4.47%, +14.48%] | +14.14% (above +5%) |
| Native accuracy | 5 | 12.22 mm | 14.49 mm | +4.89% | [-3.91%, +14.48%] | +14.33% (above +5%) |
| Native completeness | 5 | 17.08 mm | 19.43 mm | +3.66% | [-4.68%, +12.94%] | +11.82% (above +5%) |
| Warm supplied | 5 | 120.82 s | 72.97 s | -34.96% | [-42.52%, -21.54%] | — |
| Warm native | 5 | 120.75 s | 72.95 s | -34.96% | [-42.51%, -21.52%] | — |
| Peak allocated supplied | 5 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 5 | 8894.00 MiB | 7358.00 MiB | -17.02% | [-17.17%, -16.90%] | — |
| Peak allocated native | 5 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 5 | 8894.00 MiB | 7358.00 MiB | -17.02% | [-17.17%, -16.90%] | — |
| Occupied, completed pairs | 5 | 153.39 s | 107.27 s | -26.88% | [-33.82%, -15.25%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

## kitti through the optional pass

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

## scenenn through the optional pass

| Endpoint | Pairs | Native | Packed | Paired change | 95% site interval | 95% upper vs +5% |
|---|---:|---:|---:|---:|---:|---:|
| Supplied accuracy | 14 | 6.57 mm | 6.74 mm | +0.43% | [-0.89%, +1.68%] | +1.49% (≤ +5%) |
| Supplied completeness | 14 | 8.95 mm | 9.29 mm | +0.95% | [-0.89%, +2.87%] | +2.57% (≤ +5%) |
| Native accuracy | 14 | 6.80 mm | 6.99 mm | +0.24% | [-1.02%, +1.47%] | +1.29% (≤ +5%) |
| Native completeness | 14 | 8.96 mm | 9.30 mm | +1.30% | [-0.34%, +2.91%] | +2.66% (≤ +5%) |
| Warm supplied | 14 | 75.30 s | 68.88 s | -12.90% | [-20.41%, -7.69%] | — |
| Warm native | 14 | 75.28 s | 68.86 s | -12.90% | [-20.41%, -7.69%] | — |
| Peak allocated supplied | 14 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved supplied | 14 | 8905.00 MiB | 7358.00 MiB | -17.13% | [-17.42%, -16.80%] | — |
| Peak allocated native | 14 | 8009.69 MiB | 6249.29 MiB | -21.98% | [-21.98%, -21.98%] | — |
| Peak reserved native | 14 | 8905.00 MiB | 7358.00 MiB | -17.13% | [-17.42%, -16.80%] | — |
| Occupied, completed pairs | 14 | 108.99 s | 102.26 s | -9.32% | [-15.52%, -5.11%] | — |
| Warm supplied, zero retries in both arms | — | — | — | — | — | — |
| Warm native, zero retries in both arms | — | — | — | — | — | — |

## sun3d through the optional pass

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

## tum_rgbd through the optional pass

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
