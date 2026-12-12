# Cached focal-aspect transfer

Every comparison uses the same cached adapted depth and native pose when varying the focal. The repair modifies horizontal focal according to the known aspect and retains adapted vertical focal. There were zero model forwards and zero incremental GPU or cloud costs. Accuracy is listed before completeness. Positive paired gain means lower error.

## Coverage and outcomes

| Panel | Paired / registered | Aspect mean error (mm) | Gain vs native (%) | Gain vs supplied focal (%) | Gain vs frozen/supplied (%) | Both improve vs frozen | Either >5% worse vs frozen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier 7-Scenes, 224 × 294 | 12/12 | 37.50 / 35.50 | 45.97 / 52.30 | 1.71 / 1.12 | 20.02 / 25.09 | 11/12 | 1/12 |
| Fresh 7-Scenes, 392 × 518 | 12/12 | 18.46 / 24.69 | 0.28 / -0.08 | 0.24 / 0.11 | 19.76 / 9.65 | 11/12 | 1/12 |
| Presealed ARKitScenes / Hypersim | 6/6 | 22.38 / 14.52 | -0.06 / -0.12 | 0.14 / 0.02 | 31.48 / 23.92 | 4/6 | 2/6 |
| Duplicate A40 anchor | 1/1 | 28.01 / 63.74 | 0.66 / 0.15 | -0.10 / 0.09 | 9.52 / 10.02 | 1/1 | 0/1 |

Publisher camera metadata defined the aspect on 6/6 held-out sites. The earlier 7-Scenes results are exposed replication. The fresh standard-raster panel shares source frames with the low-raster development panel. Stairs/04 at stride 20 had previously measured standard-raster native and supplied-focal results. Clean policy sites enter when both cached predictions are available.

| Held-out dataset | Scored / registered | Gain vs native (%) | Gain vs supplied focal (%) | Gain vs frozen/supplied (%) |
| --- | ---: | ---: | ---: | ---: |
| arkitscenes | 3/3 | -0.24 / -0.31 | -0.05 / -0.45 | 65.53 / 44.29 |
| hypersim | 3/3 | 0.12 / 0.07 | 0.33 / 0.49 | -2.57 / 3.56 |

All four readout scores below are in millimetres.

## Per-window errors

| Panel | Window | Adapted GPU | Frozen/supplied | Native | Supplied focal | Aspect repair |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Earlier 7-Scenes, 224 × 294 | office_seq-07_c000250_s004 | NVIDIA GeForce RTX 3080 | 44.02 / 46.22 | 63.89 / 78.40 | 41.40 / 40.75 | 40.98 / 40.90 |
| Earlier 7-Scenes, 224 × 294 | office_seq-07_c000250_s020 | NVIDIA GeForce RTX 3080 | 52.79 / 41.12 | 130.67 / 86.90 | 64.18 / 41.29 | 58.00 / 38.45 |
| Earlier 7-Scenes, 224 × 294 | office_seq-07_c000250_s080 | NVIDIA GeForce RTX 3080 | 55.58 / 48.95 | 100.77 / 68.78 | 44.43 / 38.97 | 43.92 / 38.51 |
| Earlier 7-Scenes, 224 × 294 | pumpkin_seq-01_c000250_s004 | NVIDIA GeForce RTX 3080 | 46.73 / 52.47 | 67.79 / 80.22 | 37.95 / 29.58 | 36.23 / 28.88 |
| Earlier 7-Scenes, 224 × 294 | pumpkin_seq-01_c000250_s020 | NVIDIA GeForce RTX 3080 | 53.95 / 31.45 | 88.29 / 96.49 | 48.83 / 28.36 | 48.59 / 27.02 |
| Earlier 7-Scenes, 224 × 294 | pumpkin_seq-01_c000250_s080 | NVIDIA GeForce RTX 3080 | 66.48 / 62.61 | 98.91 / 83.58 | 52.30 / 45.80 | 52.70 / 46.55 |
| Earlier 7-Scenes, 224 × 294 | redkitchen_seq-03_c000250_s004 | NVIDIA GeForce RTX 3080 | 36.36 / 41.64 | 51.09 / 76.47 | 25.03 / 27.47 | 24.98 / 28.06 |
| Earlier 7-Scenes, 224 × 294 | redkitchen_seq-03_c000250_s020 | NVIDIA GeForce RTX 3080 | 42.76 / 34.72 | 42.72 / 45.33 | 22.44 / 16.22 | 22.31 / 16.16 |
| Earlier 7-Scenes, 224 × 294 | redkitchen_seq-03_c000250_s080 | NVIDIA GeForce RTX 3080 | 57.91 / 32.39 | 61.14 / 47.12 | 25.29 / 20.45 | 24.95 / 20.20 |
| Earlier 7-Scenes, 224 × 294 | stairs_seq-01_c000250_s004 | NVIDIA GeForce RTX 3080 | 25.22 / 41.59 | 40.14 / 76.79 | 25.05 / 37.81 | 24.60 / 37.63 |
| Earlier 7-Scenes, 224 × 294 | stairs_seq-01_c000250_s020 | NVIDIA GeForce RTX 3080 | 30.78 / 49.18 | 40.98 / 55.08 | 26.61 / 32.94 | 26.43 / 32.91 |
| Earlier 7-Scenes, 224 × 294 | stairs_seq-01_c000250_s080 | NVIDIA GeForce RTX 3080 | 55.43 / 79.25 | 69.34 / 92.62 | 46.26 / 70.86 | 46.31 / 70.68 |
| Fresh 7-Scenes, 392 × 518 | chess_seq-05_c000165_s020 | NVIDIA A40 | 25.32 / 30.00 | 13.43 / 13.98 | 13.38 / 13.91 | 13.37 / 13.92 |
| Fresh 7-Scenes, 392 × 518 | chess_seq-05_c000335_s080 | NVIDIA A40 | 25.16 / 29.47 | 20.59 / 28.38 | 20.70 / 28.62 | 20.56 / 28.38 |
| Fresh 7-Scenes, 392 × 518 | fire_seq-04_c000165_s080 | NVIDIA A40 | 16.67 / 15.03 | 13.32 / 13.36 | 13.32 / 13.30 | 13.32 / 13.38 |
| Fresh 7-Scenes, 392 × 518 | fire_seq-04_c000335_s020 | NVIDIA A40 | 12.23 / 11.82 | 10.31 / 10.38 | 10.34 / 10.58 | 10.36 / 10.54 |
| Fresh 7-Scenes, 392 × 518 | heads_seq-01_c000165_s020 | NVIDIA A40 | 11.30 / 8.82 | 10.24 / 8.23 | 10.22 / 8.26 | 10.22 / 8.24 |
| Fresh 7-Scenes, 392 × 518 | heads_seq-01_c000335_s080 | NVIDIA A40 | 9.13 / 9.93 | 6.44 / 8.14 | 6.45 / 8.14 | 6.43 / 8.12 |
| Fresh 7-Scenes, 392 × 518 | office_seq-09_c000165_s080 | NVIDIA A40 | 27.09 / 27.38 | 21.55 / 23.21 | 21.56 / 23.21 | 21.52 / 23.19 |
| Fresh 7-Scenes, 392 × 518 | office_seq-09_c000335_s020 | NVIDIA A40 | 33.58 / 27.94 | 41.08 / 39.77 | 41.54 / 39.95 | 41.03 / 39.87 |
| Fresh 7-Scenes, 392 × 518 | redkitchen_seq-14_c000165_s020 | NVIDIA A40 | 26.51 / 29.78 | 17.87 / 24.80 | 17.75 / 24.79 | 17.76 / 24.77 |
| Fresh 7-Scenes, 392 × 518 | redkitchen_seq-14_c000335_s080 | NVIDIA A40 | 17.75 / 19.22 | 14.44 / 18.74 | 14.41 / 18.73 | 14.37 / 18.77 |
| Fresh 7-Scenes, 392 × 518 | stairs_seq-04_c000165_s080 | NVIDIA A40 | 39.00 / 48.19 | 24.85 / 43.36 | 24.81 / 43.36 | 24.74 / 43.29 |
| Fresh 7-Scenes, 392 × 518 | stairs_seq-04_c000335_s020 | NVIDIA GeForce RTX 3080 | 30.95 / 70.84 | 28.10 / 64.04 | 27.77 / 63.84 | 27.79 / 63.84 |
| Duplicate A40 anchor | stairs_seq-04_c000335_s020 | NVIDIA A40 | 30.95 / 70.84 | 28.19 / 63.84 | 27.98 / 63.80 | 28.01 / 63.74 |
| Presealed ARKitScenes / Hypersim | arkit__426147__42898570 | NVIDIA GeForce RTX 3080 | 12.85 / 7.68 | 3.48 / 3.15 | 3.49 / 3.12 | 3.49 / 3.16 |
| Presealed ARKitScenes / Hypersim | arkit__426152__42898538 | NVIDIA GeForce RTX 3080 | 29.50 / 9.88 | 3.35 / 3.37 | 3.36 / 3.38 | 3.36 / 3.39 |
| Presealed ARKitScenes / Hypersim | arkit__426161__42898519 | NVIDIA GeForce RTX 3080 | 2.21 / 1.61 | 1.43 / 1.47 | 1.43 / 1.48 | 1.43 / 1.47 |
| Presealed ARKitScenes / Hypersim | hypersim__ai_021_001__cam_00 | NVIDIA GeForce RTX 3080 | 38.38 / 27.07 | 42.21 / 30.48 | 42.69 / 30.99 | 42.18 / 30.47 |
| Presealed ARKitScenes / Hypersim | hypersim__ai_022_001__cam_00 | NVIDIA GeForce RTX 3080 | 80.17 / 51.83 | 62.81 / 33.82 | 62.87 / 33.99 | 62.85 / 33.85 |
| Presealed ARKitScenes / Hypersim | hypersim__ai_023_005__cam_00 | NVIDIA GeForce RTX 3080 | 17.58 / 13.24 | 21.07 / 14.79 | 20.94 / 14.67 | 20.99 / 14.75 |

## Advancement criteria

| Panel | Lower mean error on both vs native | Lower mean error on both vs frozen/supplied | Within 5% of supplied focal on both |
| --- | --- | --- | --- |
| Earlier 7-Scenes, 224 × 294 | Yes | Yes | Yes |
| Fresh 7-Scenes, 392 × 518 | Yes | Yes | Yes |
| Presealed ARKitScenes / Hypersim | No | Yes | Yes |

The gate compares the mean absolute errors in mm. At the standard raster, aspect minus native mean error was -0.0625 / -0.0051 mm. The mean paired relative gain was 0.28 / -0.08%. The standard-raster differences between the focal readouts are small.

Hardware subsets, balanced means, the registered three-part gate, attempt statuses and source hashes are in [results.json](results.json).
[Additive study registration](../../../docs/TCO_CAMERA_RELIABILITY_ASPECT_TRANSFER.md)
