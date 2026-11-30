# Phase 1 · ten-update reconstruction

Accuracy measures reconstructed surface to reference distance. Completeness measures reference to reconstructed surface distance. Both report millimetres after registered similarity alignment and rigid ICP. Relative effects average ratios of matched-seed medians across sites. Absolute summaries average site medians in millimetres.

![PackedStorage10 error changes by cohort](surface_error.png)

The solid reference line is parity, and the dashed line marks +5%. Marks extending rightward show the one-sided 95% upper bounds where estimated.

![Time and peak memory ratios on matched RTX 3080 pairs](resources.png)

Time uses seconds and memory uses bytes before ratio formation. Ratios below 1 favor PackedStorage10. Lines end at the one-sided 95% upper bound.

## Exposed development rooms

All four methods below use supplied cameras and their own final scale. PackedStorage10 stores frozen projections in BF16 and reuses source-view depth activations. Full10 and PackedStorage10 update the same 384 LoRA tensors. The original RTX 3080 delivered 12/15 Full10 and 15/15 PackedStorage10 cases. The resource and quality estimates here use the same 12 delivered pairs.

| Method | Accuracy change (95% upper) | Completeness change (95% upper) | Warm speedup | Peak live saving |
|---|---:|---:|---:|---:|
| Cache10 | +35.75% (+99.60%) | +35.97% (+99.02%) | 2.81× | 23.62% |
| Narrow | +30.27% (+81.35%) | +29.52% (+81.50%) | 2.80× | 21.79% |
| PackedDirect10 | -0.27% (+3.81%) | -0.84% (+5.02%) | 2.45× | 14.64% |
| PackedStorage10 | -0.36% (+4.08%) | -0.63% (+5.05%) | 2.66× | 22.02% |

PackedStorage10 alone met both +5% error point limits, 1.25× speed and 20% peak live saving. Its completeness upper bound was +5.05%, above the +5% allowance. Chess completeness error rose 8.30% and Electro accuracy error rose 6.68%.

| Archived PackedStorage10 resource subset | Pairs | Warm speedup | Cold time saved | Live peak saved | Reserved peak saved |
|---|---:|---:|---:|---:|---:|
| All delivered pairs | 12 | 2.66× | 55.34% | 22.02% | 16.39% |
| Retry-free, ETH3D only | 6 | 1.39× | 24.13% | 22.07% | 16.37% |

Warm time starts with a CPU-resident model and ends with a CPU surface. Cold time includes checkpoint loading. Original total occupied time including failed attempts was 175.47 min for Full10 and 14.27 min for PackedStorage10 across 15 scheduled cases.

| Archived geometry cohort | Paired blocks | Accuracy, Full → Packed (mm) | Accuracy change (95% upper) | Completeness, Full → Packed (mm) | Completeness change (95% upper) |
|---|---:|---:|---:|---:|---:|
| Original RTX 3080 | 12/15 | 110.18 → 104.49 | -0.36% (+4.08%) | 96.98 → 85.38 | -0.63% (+5.05%) |
| Longer-deadline RTX 3080 | 14/15 | 110.15 → 104.59 | +0.19% (+4.78%) | 96.90 → 85.27 | -0.77% (+4.84%) |
| Original + RTX 3090 Office | 14/15 | 110.59 → 104.49 | -2.02% | 97.42 → 85.07 | -3.43% |
| Longer deadline + RTX 3090 Office1017 | 15/15 | 110.21 → 104.56 | -0.20% | 96.96 → 85.17 | -1.44% |

Longer-deadline RTX 3080 adds the matched Fire117 and Office117 runs from the registered 3,600 s archive snapshot. The original 1,200 s results retain their missing Full10 cases. The longer-deadline bounds use the same paired room/seed bootstrap and describe the observed 14-pair snapshot. The RTX 3090 sensitivity contributes Office Full10 geometry only. [Original development](../tco_frontier_v1/ORIGINAL_DEVELOPMENT.md) · [Four-arm comparison](../tco_frontier_v1/four_arm_pareto/README.md) · [Recovered triplets and absolute room medians](../tco_frontier_v1/ten_recovered_sensitivity/REPORT.md)

### Outlier controls

- Chess completeness moved **20.15 → 20.39 → 21.82 mm** from Full10 to PackedDirect10 to PackedStorage10. Most of the median increase appears after adding storage to the packed path. At seed 117, holding supplied cameras and either arm’s final multiplier fixed left incremental storage regressions of +13.40% and +8.08%. Seed effects varied.
- Electro accuracy moved **86.91 → 91.54 → 92.71 mm**. The packing step crossed +5%. At seed 17, the +6.88% packing gap reversed when the supplied cameras and either arm’s final multiplier were shared (−3.89% and −5.17%). The upstream numerical mechanism remains unresolved.
- Courtyard improved relative to supplied Full10. Holding the supplied cameras fixed, the shared starting multiplier improved PackedStorage10 from **375.33/286.73 mm** to **340.70/250.35 mm**. Office latency coincided with allocator retries and low free memory. Passive samples leave the operation-level stall mechanism unresolved.

[Matched outlier controls and limitations](../tco_frontier_v1/ten_outlier_controls/REPORT.md)

## Fresh datasets

The study did not establish a pass on both fresh cohorts.

### ARKitScenes Validation

**Incomplete.** The frozen test requires complete paired scores and independent rescoring. 6 registered sites, seeds 7, 77 and 777. Reference surface source is mobile LiDAR. Six distinct publisher visits. Building independence is unknown.

Gate decisions were accuracy mm incomplete, completeness mm incomplete, peak allocated bytes incomplete, scene seconds incomplete.

| Readout | Scored pairs | Sites represented | Accuracy, Full → Packed (mm) | Change (95% upper) | Completeness, Full → Packed (mm) | Change (95% upper) |
|---|---:|---:|---:|---:|---:|---:|
| Supplied | 17/18 | 6/6 | 10.13 → 9.30 | -8.76% (+4.57%) | 15.02 → 14.32 | -9.75% (+5.68%) |
| Native | 17/18 | 6/6 | 8.98 → 8.93 | +0.79% (+9.28%) | 14.76 → 14.77 | +2.11% (+4.52%) |

| Resource | Supplied Packed/Full (95% upper) | Native Packed/Full (95% upper) |
|---|---:|---:|
| Warm scene seconds | 0.706 (0.830) | 0.707 (0.831) |
| Cold scene seconds | 0.787 (0.909) | 0.788 (0.910) |
| Peak live bytes | 0.780 (0.780) | 0.780 (0.780) |
| Peak reserved bytes | 0.836 (0.842) | 0.836 (0.842) |
| Warm seconds, retry-free matched pairs | — | — |
| Matched completed case occupied seconds | 0.818 (0.936) | — |

Supplied point estimates give 1.42× warm speedup and +21.98% peak live saving.

There were zero matched supplied pairs without CUDA allocator retries.

The observed supplied upper bound exceeded +5% for completeness.

| Method | Delivered in 600 s | Occupied minutes across registered cases |
|---|---:|---:|
| Full10 | 17/18 | 33.59 |
| PackedStorage10 | 18/18 | 17.01 |

Supplied site-level flags include ARKitScenes 382321, video 41125696 (accuracy +10.72%, completeness +7.22%).

### Hypersim test

**Incomplete.** The frozen test requires complete paired scores and independent rescoring. 6 registered sites, seeds 7, 77 and 777. Reference surface source is publisher floating-point range. Six different publisher scene-ID prefixes. Loader qualification used a disjoint training scene.

Gate decisions were accuracy mm incomplete, completeness mm incomplete, peak allocated bytes incomplete, scene seconds incomplete.

| Readout | Scored pairs | Sites represented | Accuracy, Full → Packed (mm) | Change (95% upper) | Completeness, Full → Packed (mm) | Change (95% upper) |
|---|---:|---:|---:|---:|---:|---:|
| Supplied | 14/18 | 6/6 | 39.11 → 39.91 | +1.21% (+5.67%) | 26.50 → 27.49 | +1.92% (+5.34%) |
| Native | 14/18 | 6/6 | 38.33 → 39.56 | +1.72% (+4.66%) | 26.03 → 26.98 | +1.12% (+4.28%) |

| Resource | Supplied Packed/Full (95% upper) | Native Packed/Full (95% upper) |
|---|---:|---:|
| Warm scene seconds | 0.480 (0.718) | 0.480 (0.717) |
| Cold scene seconds | 0.552 (0.782) | 0.552 (0.782) |
| Peak live bytes | 0.780 (0.780) | 0.780 (0.780) |
| Peak reserved bytes | 0.842 (0.844) | 0.842 (0.844) |
| Warm seconds, retry-free matched pairs | — | — |
| Matched completed case occupied seconds | 0.585 (0.806) | — |

Supplied point estimates give 2.08× warm speedup and +21.98% peak live saving.

There were zero matched supplied pairs without CUDA allocator retries.

The observed supplied upper bound exceeded +5% for accuracy and completeness.

| Method | Delivered in 600 s | Occupied minutes across registered cases |
|---|---:|---:|
| Full10 | 14/18 | 75.96 |
| PackedStorage10 | 18/18 | 17.24 |

Supplied site-level flags include Hypersim ai_010_003, cam_00 (accuracy +6.31%, completeness +6.99%) and Hypersim ai_011_007, cam_00 (accuracy +7.48%).

### Fresh supplied-camera results by site

Each row uses the median over the matched seeds at that site. The dataset tables above give the one-sided 95% upper bounds.

| Site | Seeds matched | Accuracy, Full → Packed (mm) | Completeness, Full → Packed (mm) | Warm speedup | Live peak saved |
|---|---:|---:|---:|---:|---:|
| ARKitScenes 381879, video 41159519 | 2/3 | 24.71 → 24.55 (-0.64%) | 36.65 → 36.77 (+0.34%) | 9.14× | 21.98% |
| ARKitScenes 381888, video 41159553 | 3/3 | 13.35 → 13.56 (+1.61%) | 29.19 → 29.13 (-0.23%) | 1.22× | 21.98% |
| ARKitScenes 381893, video 41159503 | 3/3 | 8.58 → 8.47 (-1.24%) | 12.84 → 12.80 (-0.27%) | 1.16× | 21.98% |
| ARKitScenes 382319, video 41125756 | 3/3 | 8.52 → 3.65 (-57.19%) | 7.05 → 2.79 (-60.39%) | 1.21× | 21.98% |
| ARKitScenes 382320, video 41125718 | 3/3 | 3.87 → 3.64 (-5.80%) | 2.69 → 2.56 (-5.15%) | 1.25× | 21.98% |
| ARKitScenes 382321, video 41125696 | 3/3 | 1.75 → 1.94 (+10.72%) | 1.72 → 1.84 (+7.22%) | 1.22× | 21.98% |
| Hypersim ai_003_007, cam_00 | 2/3 | 36.59 → 33.03 (-9.73%) | 22.84 → 22.20 (-2.81%) | 1.18× | 21.98% |
| Hypersim ai_005_001, cam_00 | 3/3 | 40.45 → 39.93 (-1.30%) | 22.16 → 21.87 (-1.31%) | 1.18× | 21.98% |
| Hypersim ai_008_005, cam_00 | 2/3 | 17.54 → 17.80 (+1.53%) | 11.22 → 11.38 (+1.45%) | 8.56× | 21.98% |
| Hypersim ai_010_003, cam_00 | 3/3 | 123.89 → 131.71 (+6.31%) | 89.44 → 95.69 (+6.99%) | 12.18× | 21.98% |
| Hypersim ai_011_007, cam_00 | 2/3 | 7.96 → 8.55 (+7.48%) | 6.68 → 6.90 (+3.37%) | 6.28× | 21.98% |
| Hypersim ai_013_010, cam_00 | 2/3 | 8.22 → 8.46 (+2.97%) | 6.64 → 6.90 (+3.82%) | 1.21× | 21.98% |

Each dataset has its own decision. The supplied-camera quality gate uses the point estimates and one-sided 95% upper bounds against +5%. The resource gate requires ratios below 1 for warm time and peak live allocation. Native cameras are secondary. The delivery count includes only sealed completions within each case’s one 600 s occupied opportunity. Unscored and unmatched cases do not enter metric ratios.

[Fresh verdict and per-dataset results](../tco_ten_fresh_fixed_v1/fresh_verdict.md) · [Full joined score table](../tco_ten_fresh_fixed_v1/fresh_rows.json) · [Terminal and occupied-time receipts](../tco_ten_fresh_fixed_v1/sealed_model_predictions.json) · [Independent numerical audit](../../scripts/verify_tco_ten_phase1_fresh.py) · [Fresh outlier diagnostics](../tco_ten_fresh_fixed_v1/OUTLIERS.md)

### Fresh outlier controls

Removing ARKitScenes 382319 shifts the observed supplied averages to **+0.93% accuracy error** and **+0.38% completeness error**. At ARKitScenes 382321 seed 7, the accuracy gap changed with the common depth multiplier, while the completeness gap persisted under both common multipliers. The tested Hypersim gaps also persisted under both common multipliers, localizing those differences to the saved depth and its supplied readout. The upstream numerical mechanism remains unresolved. [Matched site and crossed readout controls](../tco_ten_fresh_fixed_v1/OUTLIERS.md)

### Retrospective RTX 3080 delivery at 210 s

The original registration gave each case one 600 s occupied opportunity. The 210 s column applies a shorter threshold after the fact to that same sealed ledger.

| Dataset | Method | Delivered within 210 s | Delivered within 600 s |
|---|---|---:|---:|
| ARKitScenes Validation | Full10 | 16/18 | 17/18 |
| ARKitScenes Validation | PackedStorage10 | 18/18 | 18/18 |
| Hypersim test | Full10 | 10/18 | 14/18 |
| Hypersim test | PackedStorage10 | 18/18 | 18/18 |

### Supplemental NVIDIA A40 geometry

These sensitivities extend the matched geometry pairs using only eligible Full10 recoveries. Each recovery had a prospective 210 s deadline and a 20 GiB allocator cap. The original RTX 3080 study and its decisions retain all five timeouts.

The NVIDIA A40 delivered 5/5 selected Full10 cases in 41.53–45.33 occupied seconds per case.

| Dataset | Readout | RTX 3080 pairs → with NVIDIA A40 recovery | Accuracy change | Completeness change |
|---|---|---:|---:|---:|
| ARKitScenes Validation | Supplied | 17/18 → 18/18 | -8.59% | -9.75% |
| ARKitScenes Validation | Native | 17/18 → 18/18 | +1.03% | +2.10% |
| Hypersim test | Supplied | 14/18 → 18/18 | +2.57% | +1.73% |
| Hypersim test | Native | 14/18 → 18/18 | +1.43% | +1.09% |

[Recovery coverage, absolute errors and NVIDIA A40 resources](../tco_ten_fresh_fixed_v1/cuda_recovery/0516ebb24052439e837c52b5649aab75/README.md)

The provider confirmed stopped state, zero running rate and no persistent storage at 2026-11-30T17:26:04+00:00. The 897 s interval from paid start gives an estimated upper bound of USD 0.14776 at the quote of USD 0.59/h for the GPU and USD 0.003/h for the temporary disk. Actual billing was pending. [Operations receipt](../tco_ten_fresh_fixed_v1/cuda_recovery/0516ebb24052439e837c52b5649aab75/operations.json)

Reproduce with `python -B scripts/report_tco_ten_phase1.py`. Use `--archive-only` to reproduce this report from exposed development data.
