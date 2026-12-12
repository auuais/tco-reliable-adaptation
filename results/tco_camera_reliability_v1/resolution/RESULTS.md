# Frozen VGGT camera predictions across five rasters

Each bicubic raster uses the same 12 five-view windows from six 7-Scenes recordings. Resize dimensions follow the upstream crop-mode rounding rule and require no crop for these images. The historical Lanczos endpoints use the same reference support at their respective rasters.

The 392 × 518 RGB tensors matched the pinned upstream loader bit for bit across all 60 views.

| Resize | Raster (H × W) | Scored / planned | Predicted / supplied focal x, y | Median absolute log disagreement x, y | Predicted / supplied pixel aspect | Median pose rotation error | Warm scene | Peak allocated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lanczos | 224 × 294 | 12/12 | 0.677, 1.250 | 0.390, 0.223 | 0.530 / 0.984 | 3.91° | 2.30 s | 5240 MiB |
| Lanczos | 392 × 518 | 12/12 | 1.022, 1.013 | 0.023, 0.019 | 1.000 / 0.991 | 1.51° | 2.62 s | 6666 MiB |
| Bicubic | 224 × 294 | 12/12 | 0.696, 1.284 | 0.362, 0.250 | 0.530 / 0.984 | 4.00° | 3.21 s | 5240 MiB |
| Bicubic | 266 × 350 | 12/12 | 0.767, 1.160 | 0.265, 0.148 | 0.651 / 0.987 | 2.95° | 2.97 s | 5523 MiB |
| Bicubic | 308 × 406 | 12/12 | 0.855, 1.093 | 0.157, 0.089 | 0.771 / 0.989 | 2.22° | 2.67 s | 5855 MiB |
| Bicubic | 350 × 462 | 12/12 | 0.937, 1.047 | 0.065, 0.045 | 0.887 / 0.990 | 1.71° | 3.09 s | 6236 MiB |
| Bicubic | 392 × 518 | 12/12 | 1.023, 1.013 | 0.023, 0.015 | 1.000 / 0.991 | 1.53° | 3.59 s | 6666 MiB |

Camera ratios and aspect are medians across scored views. Pose discrepancy is the median geodesic rotation error across the ten unordered camera pairs per window. The JSON includes scale-normalized baseline shape errors and within-window raster and filter contrasts.

| Bicubic raster (H × W) | Native accuracy / completeness (mm) | Supplied accuracy / completeness (mm) | Mean paired reduction accuracy / completeness |
| --- | ---: | ---: | ---: |
| 224 × 294 | 73.72 / 81.05 | 52.05 / 50.39 | +24.67% / +36.00% |
| 266 × 350 | 56.69 / 54.76 | 38.38 / 39.75 | +28.89% / +26.11% |
| 308 × 406 | 39.05 / 37.98 | 29.23 / 32.40 | +22.88% / +14.29% |
| 350 × 462 | 26.73 / 30.32 | 24.99 / 28.98 | +5.71% / +4.88% |
| 392 × 518 | 21.24 / 28.69 | 22.84 / 27.08 | -8.87% / +6.04% |

The two readouts share frozen depth. Their paired reduction uses the native readout as reference and identical valid pixel support within each raster.

![Focal ratios and rotation error for each matched window](camera_sweep.png)

The hash-verified Docker-local checkpoint produced byte-identical prediction arrays and readouts on the repeated 392 × 518 Chess/05 anchor. Cross-window cold times use the source reported for each physical attempt. The source medians below also reflect their respective window and host load mix.

| Checkpoint storage | Scored jobs | Median model load | Median scene | Median occupied |
| --- | ---: | ---: | ---: | ---: |
| windows bind | 5 | 37.84 s | 3.52 s | 56.64 s |
| docker native | 55 | 10.52 s | 3.07 s | 25.80 s |

[Per-window CSV](results.csv) · [Machine-readable results and attempts](results.json)
