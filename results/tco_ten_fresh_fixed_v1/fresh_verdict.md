# Five-view surface reconstruction after ten updates

Full10 and PackedStorage10 used identical frames and update budgets on the local RTX 3080. Supplied readout uses the same publisher cameras and each model’s own final depth multiplier. The evaluator compares reconstructed and reference surfaces after similarity alignment and rigid ICP.

## ARKitScenes Validation

**Decision:** incomplete. 6 sites and 36 registered runs. Six distinct publisher visits. Building independence is unknown. Reference surfaces come from mobile LiDAR. [Exposure audit](../tco_frontier_v1/fresh_arkit_exposure.json) · [Geometry audit](../tco_frontier_v1/fresh_arkit_geometry_audit.json)

| Endpoint | Pairs | Accuracy, Full → Packed (mm) | Change (95% upper) | Completeness, Full → Packed (mm) | Change (95% upper) |
|---|---:|---:|---:|---:|---:|
| supplied | 17/18 | 10.13 → 9.30 | -8.76% (+4.57%) | 15.02 → 14.32 | -9.75% (+5.68%) |
| native | 17/18 | 8.98 → 8.93 | +0.79% (+9.28%) | 14.76 → 14.77 | +2.11% (+4.52%) |

| Measurement | Supplied Packed/Full (95% upper) | Native Packed/Full (95% upper) |
|---|---:|---:|
| Warm scene time | 0.706 (0.830) | 0.707 (0.831) |
| Peak live allocation | 0.780 (0.780) | 0.780 (0.780) |
| Peak reserved allocation | 0.836 (0.842) | 0.836 (0.842) |
| Cold scene time | 0.787 (0.909) | 0.788 (0.910) |

| Arm | Scored surfaces | Delivered within 600 s | Total occupied min | Scored allocator retries |
|---|---:|---:|---:|---:|
| Full10 | 17/18 | 17/18 | 33.59 | 69 |
| PackedStorage10 | 18/18 | 18/18 | 17.01 | 0 |

For matched completed cases, the occupied-time ratio was 0.818.

Zero matched pairs were retry-free in both arms. Warm-time ratios include allocation retries.

Supplied surface errors above +5% by site: arkit/382321/41125696 accuracy +10.72%, arkit/382321/41125696 completeness +7.22%.

1 coverage or occupied-time flags appear in the result ledger.

## Hypersim test

**Decision:** incomplete. 6 sites and 36 registered runs. Six different publisher scene-ID prefixes. Loader qualification used a disjoint training scene. Reference surfaces come from publisher floating-point range. [Exposure audit](../tco_frontier_v1/fresh_hypersim_scientific_exposure.json) · [Geometry audit](../tco_frontier_v1/fresh_hypersim_geometry_audit.json)

| Endpoint | Pairs | Accuracy, Full → Packed (mm) | Change (95% upper) | Completeness, Full → Packed (mm) | Change (95% upper) |
|---|---:|---:|---:|---:|---:|
| supplied | 14/18 | 39.11 → 39.91 | +1.21% (+5.67%) | 26.50 → 27.49 | +1.92% (+5.34%) |
| native | 14/18 | 38.33 → 39.56 | +1.72% (+4.66%) | 26.03 → 26.98 | +1.12% (+4.28%) |

| Measurement | Supplied Packed/Full (95% upper) | Native Packed/Full (95% upper) |
|---|---:|---:|
| Warm scene time | 0.480 (0.718) | 0.480 (0.717) |
| Peak live allocation | 0.780 (0.780) | 0.780 (0.780) |
| Peak reserved allocation | 0.842 (0.844) | 0.842 (0.844) |
| Cold scene time | 0.552 (0.782) | 0.552 (0.782) |

| Arm | Scored surfaces | Delivered within 600 s | Total occupied min | Scored allocator retries |
|---|---:|---:|---:|---:|
| Full10 | 14/18 | 14/18 | 75.96 | 76 |
| PackedStorage10 | 18/18 | 18/18 | 17.24 | 0 |

For matched completed cases, the occupied-time ratio was 0.585.

Zero matched pairs were retry-free in both arms. Warm-time ratios include allocation retries.

Supplied surface errors above +5% by site: hypersim/ai_010_003/cam_00 accuracy +6.31%, hypersim/ai_010_003/cam_00 completeness +6.99%, hypersim/ai_011_007/cam_00 accuracy +7.48%.

4 coverage or occupied-time flags appear in the result ledger.

Both datasets have missing surfaces. The paired estimates and their bounds apply to the observed pairs. The quality decision uses the paired point estimates and one-sided 95% upper bounds against +5%. The resource decision uses the warm scene-time and peak live-allocation point estimates. Each site contributes a matched-seed median. The relative effect gives sites equal weight. Absolute distances average the site medians. [Prospective outlier rules](../../docs/TCO_TEN_OUTLIER_RULES.md)
