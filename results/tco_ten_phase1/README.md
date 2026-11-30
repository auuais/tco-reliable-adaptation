# Phase 1 · ten-update reconstruction · archive edition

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

This edition contains archived results. ARKitScenes Validation and Hypersim test results are pending publication of the sealed paired scores and cohort verdicts.

Reproduce with `python -B scripts/report_tco_ten_phase1.py`. Use `--archive-only` to reproduce this report from exposed development data.
