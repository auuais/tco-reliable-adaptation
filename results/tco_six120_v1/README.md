# Six-dataset five-view TCO comparison

This study schedules 360 deployments across 120 five-view windows. Full10, PackedStorage10 and AdaptiveStep8 each use the same ordered inputs in each window. Each deployment has a 210-second occupied-time budget and an 8.75 GiB PyTorch allocator cap on the local RTX 3080. Rental compute costs $0.

[First-pass report](public/report.md) · [Independent cross-dataset chart](independent_cross_dataset.png) · [Registered recovery summary](public/recovery/summary.json) · [Final 120-window coverage and sensitivity](independent_completion_sensitivity.json)

## Coverage and full-panel means

| Pass | Scheduled deployments | Scored deployments | Complete same-pass triplets added | Cumulative original windows covered |
|---|---:|---:|---:|---:|
| First pass | 360 | 317 | 77 | 77/120 |
| Registered recovery | 129 | 127 | 41 | 118/120 |
| Completion-only | 6 | 6 | 2 | 120/120 |

The full-panel sensitivity takes the earliest complete triplet for each of the 120 original windows. The descriptive arithmetic means below weight the six datasets equally. Within TUM RGB-D, windows are averaged within their recording and recordings within their physical site group. Each method contributes one score per window on each endpoint, using the dataset’s registered reference support.

| Method | Matched windows | Supplied accuracy, mm | Supplied completeness, mm | Native accuracy, mm | Native completeness, mm |
|---|---:|---:|---:|---:|---:|
| Full10 | 120/120 | 212.85 | 229.55 | 212.63 | 229.94 |
| PackedStorage10 | 120/120 | 213.29 | 229.09 | 213.61 | 229.97 |
| AdaptiveStep8 | 120/120 | 211.62 | 229.72 | 211.53 | 230.46 |

On these 120 triplets, PackedStorage10 used 48.60% less warm native time and 21.28% less peak allocated memory than Full10. Its paired geometric mean changes in supplied accuracy and completeness errors were +0.21% and +0.45%. AdaptiveStep8 used 1.33% less warm native time than PackedStorage10, with +1.50% supplied accuracy error and +0.64% supplied completeness error. [Paired effects, descriptive intervals and provenance by window](independent_completion_sensitivity.json)

## First-pass results

**6 of 6 cohorts sealed.** The 360 first-pass deployments yielded 317 scores. Full10 scored 77/120 and timed out on 43. PackedStorage10 and AdaptiveStep8 each scored 120/120, with AdaptiveStep8 stopping at eight on 21/120 windows.

Across the 77 matched Full10 deliveries, PackedStorage10 reduced warm native runtime by 51.39% and peak allocated memory by 21.28%. Its supplied-camera accuracy and completeness errors changed by −0.15% and −0.17%. Across all 120 matched candidate windows, AdaptiveStep8 reduced warm native runtime by 1.18% relative to PackedStorage10 and increased supplied-camera accuracy and completeness errors by 1.82% and 1.02%. These are equal-dataset estimates with descriptive site intervals in the first-pass report.

[Full first-pass metrics, denominators and intervals](public/summary.json)

### KITTI

KITTI scored all 60 deployments over 20 sites. Results apply to the registered Velodyne support.

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 |
|---|---:|---:|
| Supplied-camera accuracy error | +0.48% | +0.33% |
| Supplied-camera completeness error | −0.01% | +0.25% |
| Native-camera accuracy error | −0.28% | −0.07% |
| Native-camera completeness error | −0.75% | +0.07% |
| Warm native runtime | −21.89% | −20.32% |
| Peak allocated memory | −17.66% | −17.66% |
| Occupied time | −8.39% | −8.64% |

Each change is the geometric mean of 20 paired within-site ratios relative to Full10. Lower values represent lower errors or resource use. AdaptiveStep8 continued to ten updates on all 20 windows. All KITTI deployments completed on the first pass, so zero windows were eligible for optional recovery.

[KITTI outcome table](public/kitti.json) · [Input verification](kitti_verification.json) · [Recovery eligibility](kitti/recovery_eligibility.json)

### Argoverse 2

PackedStorage10 and AdaptiveStep8 each scored all 20 deployments. Full10 scored 14 and timed out on six. Geometry, warm runtime and peak allocation use the 14 windows with all three scores. Occupied time includes all 20 scheduled attempts per method, including the Full10 timeouts. Geometry applies to the registered sparse LiDAR support.

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 |
|---|---:|---:|
| Supplied-camera accuracy error | +0.82% | −1.27% |
| Supplied-camera completeness error | −0.29% | −0.18% |
| Native-camera accuracy error | +0.98% | −1.10% |
| Native-camera completeness error | −0.10% | −0.01% |
| Warm native runtime | −60.26% | −58.94% |
| Peak allocated memory | −21.98% | −21.98% |
| Occupied time across all attempts | −49.19% | −48.75% |

AdaptiveStep8 continued to ten updates on all 20 windows. In their complete 20-window comparison, AdaptiveStep8 ran 3.24% longer warm than PackedStorage10. Six distinct windows qualified for the optional recovery pass.

[Argoverse 2 outcome table](public/argoverse2.json) · [Recovery eligibility](argoverse2/recovery_eligibility.json)

### SUN3D

PackedStorage10 and AdaptiveStep8 each scored all 20 deployments. Full10 scored eight and timed out on 12. Geometry, warm runtime and peak allocation use the eight windows with all three scores. Occupied time includes all 20 scheduled attempts per method. Reference support uses the selected room windows and their measured depth.

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 |
|---|---:|---:|
| Supplied-camera accuracy error | +0.44% | −0.95% |
| Supplied-camera completeness error | +0.17% | −2.10% |
| Native-camera accuracy error | +1.19% | −1.70% |
| Native-camera completeness error | +0.47% | −1.92% |
| Warm native runtime | −48.42% | −50.60% |
| Peak allocated memory | −21.98% | −21.98% |
| Occupied time across all attempts | −55.76% | −55.98% |

AdaptiveStep8 stopped at eight updates on three windows. Relative to PackedStorage10 over all 20 windows, AdaptiveStep8 reduced warm native runtime by 0.40% and increased supplied-camera accuracy error by 3.96%. Twelve distinct windows qualified for optional recovery.

[SUN3D outcome table](public/sun3d.json) · [Physical site review](sun3d/physical_site_review.json) · [Recovery eligibility](sun3d/recovery_eligibility.json)

### ARKitScenes

The revised inputs preserve the 20 original sites and use the mid-capture windows recorded in the blinded intake review. The separately archived original launch received no geometry score and lies outside the registered 60-outcome cohort.

PackedStorage10 and AdaptiveStep8 each scored all 20 deployments. Full10 scored nine and timed out on 11. Geometry, warm runtime and peak allocation use the nine windows with all three scores. Occupied time includes all 20 scheduled attempts per method.

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 |
|---|---:|---:|
| Supplied-camera accuracy error | −0.07% | −0.16% |
| Supplied-camera completeness error | +0.40% | −0.79% |
| Native-camera accuracy error | −0.24% | −0.75% |
| Native-camera completeness error | +0.05% | −0.22% |
| Warm native runtime | −62.65% | −64.48% |
| Peak allocated memory | −21.98% | −21.98% |
| Occupied time across all attempts | −57.97% | −58.62% |

AdaptiveStep8 stopped at eight updates on six windows. Relative to PackedStorage10 over all 20 windows, AdaptiveStep8 reduced warm native runtime by 2.43% and supplied-camera completeness error by 0.37%. Eleven windows qualified for optional recovery.

[ARKitScenes outcome table](public/arkitscenes.json) · [Blinded intake review](arkitscenes_v2_blinded_review.json) · [Recovery eligibility](arkitscenes/recovery_eligibility.json)

### SceneNN

PackedStorage10 and AdaptiveStep8 each scored all 20 deployments. Full10 scored 11 and timed out on nine. Geometry, warm runtime and peak allocation use the 11 windows with all three scores. Occupied time includes all 20 scheduled attempts per method.

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 |
|---|---:|---:|
| Supplied-camera accuracy error | −9.06% | −0.99% |
| Supplied-camera completeness error | −8.59% | −3.80% |
| Native-camera accuracy error | −8.85% | −0.58% |
| Native-camera completeness error | −8.91% | −3.17% |
| Warm native runtime | −61.22% | −62.65% |
| Peak allocated memory | −21.98% | −21.98% |
| Occupied time across all attempts | −55.03% | −55.99% |

AdaptiveStep8 stopped at eight updates on seven windows. Relative to PackedStorage10 over all 20 windows, AdaptiveStep8 reduced warm native runtime by 4.74% while supplied-camera accuracy and completeness errors increased by 8.88% and 6.27%. Nine windows qualified for optional recovery.

[SceneNN outcome table](public/scenenn.json) · [Input verification](scenenn_verification.json) · [Recovery eligibility](scenenn/recovery_eligibility.json)

### TUM RGB-D

Twenty disjoint windows come from four recordings in three conservative physical site groups. PackedStorage10 and AdaptiveStep8 each scored all 20. Full10 scored 15 and timed out on five. The effects weight recordings within a site equally and physical sites equally. Geometry, warm runtime and peak allocation use the 15 windows with all three scores. Occupied time includes all 20 scheduled attempts per method.

| Endpoint | PackedStorage10 vs Full10 | AdaptiveStep8 vs Full10 |
|---|---:|---:|
| Supplied-camera accuracy error | +7.17% | +6.34% |
| Supplied-camera completeness error | +8.00% | +5.52% |
| Native-camera accuracy error | +7.11% | +6.30% |
| Native-camera completeness error | +5.67% | +4.34% |
| Warm native runtime | −43.11% | −46.63% |
| Peak allocated memory | −21.98% | −21.98% |
| Occupied time across all attempts | −44.49% | −45.68% |

AdaptiveStep8 stopped at eight updates on five windows. Relative to PackedStorage10 across the full 20-window roster, it reduced warm native runtime by 4.50% and supplied-camera completeness error by 1.54%. Five windows qualified for optional recovery.

[TUM RGB-D outcome table](public/tum_rgbd.json) · [Input verification](tum_rgbd_verification.json) · [Recovery eligibility](tum_rgbd/recovery_eligibility.json)

## Supplemental recovery

**Registered recovery complete.** Of 129 scheduled recovery deployments, 127 scored. Each candidate scored all 43, and Full10 scored 41 of the original 43 timeouts. One Full10 timeout remained in ARKitScenes and one in SceneNN. Across the first two passes, 77 first-pass triplets and 41 recovery triplets cover 118 of the original 120 windows. Each triplet uses three scores from the same pass. The first-pass delivery and timing estimates above retain the original 360-outcome denominator.

[Recovery summary](public/recovery/summary.json) · [Argoverse 2 outcomes](public/recovery/argoverse2.json) · [SUN3D outcomes](public/recovery/sun3d.json) · [ARKitScenes outcomes](public/recovery/arkitscenes.json) · [SceneNN outcomes](public/recovery/scenenn.json) · [TUM RGB-D outcomes](public/recovery/tum_rgbd.json)

[Independent 118-window same-pass sensitivity](independent_recovery_sensitivity.json)

## Completion-only pass

The two residual windows, one in ARKitScenes and one in SceneNN, each received one three-method block at the same resolution, watchdog and allocator limits. All six deployments scored. The released outcome record includes the status-selected schedule, original input and reference hashes, and provenance for each attempt. [Completion-only protocol](../../manifests/tco_six120_v1/completion_only_protocol.json) · [Completion-only schedule and outcomes](public/completion.json)

## Registration and verification

[Released registration and six-cohort roster](public/registration.json) · [Registered study plan](../../manifests/tco_six120_v1_plan.json)

The released roster records the exact deployment order and records the hashes of the archived preregistration and its amendments. Each outcome table is a public derivative of the sealed registration, prediction receipts and score rows. It carries their original SHA-256 digests and retains the complete deployment denominator, paired metrics, status and outcome hashes. Source-data geometry, host paths and per-attempt diagnostics remain with the original evidence. The public linkage and original and amended protocol source hashes can be checked using `python -B scripts/publish_tco_six120.py --verify-public`. [Release exporter and seal checks](../../scripts/publish_tco_six120.py)

[Independent input-audit plan](independent_audit_scope.json) · [KITTI and Argoverse 2](independent_driving_geometry.json) · [SceneNN and TUM RGB-D](independent_sceneNN_tum_geometry.json) · [ARKitScenes and SUN3D](indoor_input_verification.json)

The independent audit verified all 360 first-pass outcomes and reproduced 588 registered ratios. A separate geometry replay of the first complete scored triplet from each cohort reproduced the released directed distances within 0.00668 mm. [Independent audit and replay references](independent_audit_complete.json) · [Cross-dataset chart](independent_cross_dataset.png)

Supplemental recovery uses the original dataset order and a separately sealed schedule of 43 windows and 129 deployments. It preserves the first-pass results and compares the three methods within each recovery block. [Recovery protocol](../../manifests/tco_six120_v1/supplemental_recovery_protocol.json) · [Dispatch amendment](../../manifests/tco_six120_v1/supplemental_recovery_dispatch_amendment.json) · [Recovery schedule](public/recovery_schedule.json)

[Predecessor experiments and their frozen comparisons](PREDECESSORS.md)
