# Full10 NVIDIA A40 recovery sensitivity

The five original RTX 3080 Full10 timeouts remained timeouts in the frozen primary study. The supplemental runs used an NVIDIA A40, a 20 GiB allocator cap and one prospective 210 s occupied opportunity per case. The mixed-device analysis measures surface geometry only.

## Original RTX 3080 delivery at two thresholds

The 210 s threshold is retrospective. All original jobs had registered 600 s opportunities.

| Dataset | Method | Within 210 s | Within 600 s |
|---|---|---:|---:|
| ARKitScenes Validation | Full10 | 16/18 | 17/18 |
| ARKitScenes Validation | PackedStorage10 | 18/18 | 18/18 |
| Hypersim test | Full10 | 10/18 | 14/18 |
| Hypersim test | PackedStorage10 | 18/18 | 18/18 |

## Recovered cases

Error cells give accuracy / completeness in mm. Eligible pairs share the registered inputs, renderer view order and scoring support.

| Dataset | Site | Seed | Recovery state | Readout | Full10 NVIDIA A40 | PackedStorage10 RTX 3080 | Matched |
|---|---|---:|---|---|---:|---:|---|
| ARKitScenes Validation | arkit/381879/41159519 | 7 | completed | supplied | 22.96 / 35.22 | 24.76 / 36.46 | yes |
| ARKitScenes Validation | arkit/381879/41159519 | 7 | completed | native | 22.56 / 35.91 | 24.07 / 37.99 | yes |
| Hypersim test | hypersim/ai_003_007/cam_00 | 777 | completed | supplied | 32.60 / 22.80 | 37.42 / 24.15 | yes |
| Hypersim test | hypersim/ai_003_007/cam_00 | 777 | completed | native | 32.69 / 20.31 | 32.71 / 20.81 | yes |
| Hypersim test | hypersim/ai_008_005/cam_00 | 7 | completed | supplied | 18.46 / 11.72 | 17.74 / 11.38 | yes |
| Hypersim test | hypersim/ai_008_005/cam_00 | 7 | completed | native | 17.49 / 10.91 | 17.14 / 10.85 | yes |
| Hypersim test | hypersim/ai_011_007/cam_00 | 7 | completed | supplied | 9.08 / 7.44 | 8.01 / 6.54 | yes |
| Hypersim test | hypersim/ai_011_007/cam_00 | 7 | completed | native | 7.69 / 6.63 | 7.58 / 6.56 | yes |
| Hypersim test | hypersim/ai_013_010/cam_00 | 77 | completed | supplied | 8.35 / 6.70 | 8.84 / 7.12 | yes |
| Hypersim test | hypersim/ai_013_010/cam_00 | 77 | completed | native | 8.53 / 6.73 | 8.86 / 6.81 | yes |

## NVIDIA A40 resources for the recovery runs

Warm and cold scene time use the study boundaries. Occupied time covers each case opportunity on the NVIDIA A40. Peak memory values use GiB.

| Site | Seed | Recovery state | Supplied warm (s) | Supplied cold (s) | Peak live (GiB) | Peak reserved (GiB) | Occupied (s) |
|---|---:|---|---:|---:|---:|---:|---:|
| arkit/381879/41159519 | 7 | completed | 18.30 | 27.65 | 7.82 | 8.63 | 41.78 |
| hypersim/ai_003_007/cam_00 | 777 | completed | 18.36 | 27.34 | 7.82 | 8.53 | 41.91 |
| hypersim/ai_008_005/cam_00 | 7 | completed | 18.57 | 27.17 | 7.82 | 8.69 | 41.53 |
| hypersim/ai_011_007/cam_00 | 7 | completed | 19.15 | 29.64 | 7.82 | 8.51 | 45.33 |
| hypersim/ai_013_010/cam_00 | 77 | completed | 18.41 | 27.51 | 7.82 | 8.61 | 42.50 |

## Descriptive geometry effects

| Dataset | Readout | Cohort | Pairs | Sites | Accuracy, Full → Packed (mm) | Change | Completeness, Full → Packed (mm) | Change |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ARKitScenes Validation | supplied | Original RTX 3080 | 17/18 | 6/6 | 10.13 → 9.30 | -8.76% | 15.02 → 14.32 | -9.75% |
| ARKitScenes Validation | supplied | Include matched NVIDIA A40 recoveries | 18/18 | 6/6 | 10.11 → 9.33 | -8.59% | 15.00 → 14.28 | -9.75% |
| ARKitScenes Validation | native | Original RTX 3080 | 17/18 | 6/6 | 8.98 → 8.93 | +0.79% | 14.76 → 14.77 | +2.11% |
| ARKitScenes Validation | native | Include matched NVIDIA A40 recoveries | 18/18 | 6/6 | 8.93 → 8.94 | +1.03% | 14.75 → 14.77 | +2.10% |
| Hypersim test | supplied | Original RTX 3080 | 14/18 | 6/6 | 39.11 → 39.91 | +1.21% | 26.50 → 27.49 | +1.92% |
| Hypersim test | supplied | Include matched NVIDIA A40 recoveries | 18/18 | 6/6 | 38.61 → 40.02 | +2.57% | 26.53 → 27.55 | +1.73% |
| Hypersim test | native | Original RTX 3080 | 14/18 | 6/6 | 38.33 → 39.56 | +1.72% | 26.03 → 26.98 | +1.12% |
| Hypersim test | native | Include matched NVIDIA A40 recoveries | 18/18 | 6/6 | 38.32 → 39.59 | +1.43% | 26.04 → 27.03 | +1.09% |

Paired seed medians are computed within each site before taking equal-site means. Relative changes average site ratios. Recovery targets were selected by prior Full10 timeout, so these results are descriptive sensitivity points. [Original fresh verdict](../../fresh_verdict.md) · [Recovery ledger](surface.json) · [Sensitivity data](sensitivity.json)
