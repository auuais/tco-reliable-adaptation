# Post-hoc frozen camera diagnostic

Both panels contain the same frame IDs. Focals are normalized by image width and height. Each entry summarizes 60 view instances per raster across 12 windows. The central frame repeats across the three spacings within each of the four recordings. The entries are descriptive.

| Raster | Median predicted fx / width | Median predicted fy / height | Median supplied fx / width | Median supplied fy / height | Median predicted / supplied focal | Median camera-center residual |
|---|---:|---:|---:|---:|---:|---:|
| 392x518 | 0.843 | 1.112 | 0.820 | 1.094 | 1.028 horizontal, 1.017 vertical | 12.7% |
| 224x294 | 0.542 | 1.345 | 0.820 | 1.094 | 0.661 horizontal, 1.230 vertical | 23.5% |

Across all 60 matched view instances, normalized horizontal focal fell by a median 35.5% (-44.9% to -19.9%) and normalized vertical focal rose by 20.9% (+3.6% to +49.6%). The implied median horizontal and vertical fields of view changed from 61.3° and 48.4° to 85.4° and 40.8°. The pinned decoder converts the predicted fields of view using the actual image width and height.

The camera-center residual is the root mean square position residual under a best-fit proper similarity, divided by the root mean square spread of the five supplied camera centers. This controls for global position, orientation and scale only. The probe measures geometric agreement with the supplied trajectory on these views.

| Raster | Readout | Sampled points | Maximum reprojection error (px) | Maximum relative axial-depth error |
|---|---|---:|---:|---:|
| 392x518 | native | 17340 | 0.000139 | 3.9e-07 |
| 392x518 | supplied | 17340 | 0.000162 | 3.6e-07 |
| 224x294 | native | 17340 | 0.000116 | 3.3e-07 |
| 224x294 | supplied | 17340 | 0.000096 | 2.9e-07 |

The reprojection check maps a uniform 17 × 17 grid per view from stored 3D points back into each readout's camera. It verifies consistency of the archived point maps and their own matrices. The raster also changes the predicted depth and camera trajectory. This diagnostic does not isolate the causal contribution of focal error to the surface scores.
