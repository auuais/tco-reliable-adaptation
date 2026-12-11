# Five views of the same four rooms at three frame spacings

The official 7-Scenes evaluation and the six-dataset video evaluation produced different gains from camera priors. This study tests frame spacing within Office/07, Pumpkin/01, RedKitchen/03 and Stairs/01. Each window uses frame 250 plus its two neighbors on each side, at a stride of 4, 20 or 80 native frames. All four methods see the same five RGB frames within a condition. The 3080 ran 72 physical jobs across two resolutions. RunPod spend was $0. The [original registration](../../docs/TCO_MATCHED_SPACING.md) and [conditional smaller-raster registration](../../docs/TCO_MATCHED_SPACING_RESOLUTION.md) preceded their respective runs.

| Raster (height × width) | Frozen, either readout | TCO10 | TCO40 | Rooms with TCO40 at both short and long spacing |
| --- | ---: | ---: | ---: | ---: |
| 392 × 518 | 12/12 | 7/12 | 3/12 | 0/4 |
| 224 × 294 | 12/12 | 12/12 | 12/12 | 4/4 |

Each frozen forward supplied a point cloud from the predicted cameras and another from the supplied cameras. The 14 full-resolution adaptation timeouts have no geometry score. At that raster, using supplied cameras with frozen depth reduced completeness error by 14.25% at medium spacing across all four rooms, with a 0.34% increase in accuracy error. The full-resolution TCO40 long-versus-short effect remains unmeasured. [All full-resolution scores and attempts](RESULTS.md)

## What the fully paired panel measured

Each cell gives accuracy / completeness error reductions in percent against frozen VGGT using its own cameras. Positive values indicate lower ground-truth error. Each recording has equal weight within each spacing.

| 224 × 294 readout | Short | Medium | Long |
| --- | ---: | ---: | ---: |
| Frozen depth, supplied cameras | +36.72 / +59.66 | +34.82 / +56.43 | +43.92 / +44.37 |
| TCO10, predicted cameras | −1.52 / +4.10 | −4.85 / −1.50 | −5.70 / +2.77 |
| TCO40, predicted cameras | +6.40 / +29.74 | +5.05 / +25.67 | +24.98 / +26.30 |

The preregistered comparison uses frozen depth with **supplied** cameras as the reference. At long spacing, TCO40 had 40.19% higher accuracy error and 34.09% higher completeness error than that reference. Both errors were more than 5% higher in every room. From short to long, the average TCO40 accuracy gap narrowed by 7.26 percentage points, with opposite directions across rooms. Its completeness gap narrowed in all four rooms, averaging 38.62 points. The gap was largest at medium spacing on both aggregate metrics. All percentages are computed from the paired errors in each room, so ratios of aggregated percentages can differ. [Lower-resolution results, including per-room contrasts](../tco_matched_spacing_294_v1/RESULTS.md)

At long spacing, TCO40 reduced the scale-aligned shape error on the unchanged center image by 16.91% on average relative to frozen depth. The five-view surface scores favored frozen depth placed with supplied cameras. Median warm scene times across the 12 smaller-raster windows were about 2.3 s for frozen native VGGT, 17.9 s for TCO10 and 44.5 s for TCO40. Absolute time including model load and process overhead is in the individual reports.

## Interpretation

The wider windows reduced actual surface overlap in every room. Changing image resolution also changed the frozen model's predicted camera geometry. A post-hoc check found median predicted-to-supplied focal ratios of 1.028 horizontally and 1.017 vertically at the larger raster, compared with 0.661 and 1.230 at the smaller raster. The supplied focal lengths normalized by image size stayed constant. The archived point maps reproject consistently under their recorded cameras. The observed focal and trajectory changes are potential contributors to the larger gain from supplied cameras at 224 × 294. A separate swap of intrinsics and poses would be needed to quantify each contribution. [Post-hoc camera checks](../tco_matched_spacing_294_v1/CAMERA_DIAGNOSTIC.md)

This test covers four previously studied recordings, one shared center per recording and one optimizer seed, with nominal 525 px RGB calibration before resizing. Changing the four neighboring images also changes which surfaces enter the joint five-view evaluation. The center-depth check uses the same target and GT support across all three spacings at each raster. The published JSON and figures keep resolutions and missing cases separate.
