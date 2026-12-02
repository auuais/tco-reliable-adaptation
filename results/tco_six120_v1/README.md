# Six-dataset five-view TCO comparison

This study schedules 360 deployments across 120 five-view windows. Full10, PackedStorage10 and AdaptiveStep8 each use the same ordered inputs in each window. Each deployment has a 210-second occupied-time budget and an 8.75 GiB PyTorch allocator cap on the local RTX 3080. Rental compute costs $0.

## First-pass results

**3 of 6 cohorts sealed.** KITTI, Argoverse 2 and SUN3D account for 180 scheduled first-pass outcomes and 162 scores. ARKitScenes, SceneNN and TUM RGB-D are pending.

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

## Registration and verification

[Released registration and six-cohort roster](public/registration.json) · [Registered study plan](../../manifests/tco_six120_v1_plan.json)

The released roster records the exact deployment order and records the hashes of the archived preregistration and its amendments. Each outcome table is a public derivative of the sealed registration, prediction receipts and score rows. It carries their original SHA-256 digests and retains the complete deployment denominator, paired metrics, status and outcome hashes. Source-data geometry, host paths and per-attempt diagnostics remain with the original evidence. The public linkage and original and amended protocol source hashes can be checked using `python -B scripts/publish_tco_six120.py --verify-public`. [Release exporter and seal checks](../../scripts/publish_tco_six120.py)

[Independent input-audit plan](independent_audit_scope.json) · [KITTI and Argoverse 2](independent_driving_geometry.json) · [SceneNN and TUM RGB-D](independent_sceneNN_tum_geometry.json) · [ARKitScenes and SUN3D](indoor_input_verification.json)

[Predecessor experiments and their frozen comparisons](PREDECESSORS.md)
