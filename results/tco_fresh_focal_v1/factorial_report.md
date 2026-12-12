# Fresh TCO40 focal-length and principal-point substitutions

The study uses 12 five-view windows from six Microsoft 7-Scenes recordings. The same original frames appear at both rasters. Each adapted arm uses the saved TCO40 axial depth, predicted pose and depth scale, with only the specified intrinsics changed at projection. FrozenSupplied projects frozen VGGT depth with supplied intrinsics, supplied poses and the registered camera-derived scale.

Paired values show accuracy / completeness. Errors are in mm and lower is better. Gains average the within-window percentage error reduction from the matching FrozenSupplied result. The scorer uses the same GT-valid support for every method, with Umeyama alignment followed by rigid ICP and directed nearest-neighbor distances. Percentage-point contrasts use the same frozen denominator.

- At 392 × 518, focal only averaged **+10.29 / +9.88%** vs FrozenSupplied over 1/12 paired windows. Adding the principal point changed the gains by **-0.0157 / -0.0081 percentage points**.
- At 224 × 294, focal only averaged **+28.11 / +19.56%** vs FrozenSupplied over 12/12 paired windows. Adding the principal point changed the gains by **-0.1349 / -0.0577 percentage points**.

## 392 × 518

**1/12** windows completed all five readouts.

- FrozenVGGT had 12 completed.
- TCO40 had 1 completed, 11 timeout.

The supplied principal point differs from the decoder's raster center by (-0.095306, -0.091660) px in (x, y), or 0.132230 px in magnitude, across 12 input windows.

Across views, supplied focal-length changes ranged from +0.47% to +0.95% for fx and -0.05% to +0.28% for fy.

| Readout | Mean error mm | Mean gain vs FrozenSupplied % | Improved both | >5% worse on either |
| --- | ---: | ---: | ---: | ---: |
| FrozenSupplied | 30.95 / 70.84 | +0.00 / +0.00 | 0/1 | 0/1 |
| TCO40 native | 28.10 / 64.04 | +9.22 / +9.60 | 1/1 | 0/1 |
| TCO40 focal only | 27.77 / 63.84 | +10.29 / +9.88 | 1/1 | 0/1 |
| TCO40 principal point only | 28.11 / 64.05 | +9.20 / +9.59 | 1/1 | 0/1 |
| TCO40 both | 27.77 / 63.85 | +10.27 / +9.88 | 1/1 | 0/1 |

| Substitution on the same adapted depth and pose | Error reduction mm | Gain difference pp |
| --- | ---: | ---: |
| Add focal lengths to native | +0.3327 / +0.2012 | +1.0749 / +0.2841 |
| Add principal point to native | -0.0050 / -0.0046 | -0.0161 / -0.0064 |
| Add principal point to focal only | -0.0049 / -0.0057 | -0.0157 / -0.0081 |
| Add focal lengths to principal point only | +0.3328 / +0.2001 | +1.0753 / +0.2824 |

| Recording or stride | Paired | Native gain % | Focal only gain % | Principal point only gain % | Both gain % | Both minus focal pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chess/seq-05 | 0/2 | — | — | — | — | — |
| fire/seq-04 | 0/2 | — | — | — | — | — |
| heads/seq-01 | 0/2 | — | — | — | — | — |
| office/seq-09 | 0/2 | — | — | — | — | — |
| redkitchen/seq-14 | 0/2 | — | — | — | — | — |
| stairs/seq-04 | 1/2 | +9.22 / +9.60 | +10.29 / +9.88 | +9.20 / +9.59 | +10.27 / +9.88 | -0.0157 / -0.0081 |
| Stride 20 | 1/6 | +9.22 / +9.60 | +10.29 / +9.88 | +9.20 / +9.59 | +10.27 / +9.88 | -0.0157 / -0.0081 |
| Stride 80 | 0/6 | — | — | — | — | — |
| Equal-room mean | 1/6 rooms | +9.22 / +9.60 | +10.29 / +9.88 | +9.20 / +9.59 | +10.27 / +9.88 | -0.0157 / -0.0081 |

| Recording / stride | Frozen supplied mm | Native mm (% gain) | Focal only mm (% gain) | Principal point only mm (% gain) | Both mm (% gain) |
| --- | ---: | ---: | ---: | ---: | ---: |
| chess/seq-05 / 20 | 25.32 / 30.00 | timeout | timeout | timeout | timeout |
| chess/seq-05 / 80 | 25.16 / 29.47 | timeout | timeout | timeout | timeout |
| fire/seq-04 / 20 | 12.23 / 11.82 | timeout | timeout | timeout | timeout |
| fire/seq-04 / 80 | 16.67 / 15.03 | timeout | timeout | timeout | timeout |
| heads/seq-01 / 20 | 11.30 / 8.82 | timeout | timeout | timeout | timeout |
| heads/seq-01 / 80 | 9.13 / 9.93 | timeout | timeout | timeout | timeout |
| office/seq-09 / 20 | 33.58 / 27.94 | timeout | timeout | timeout | timeout |
| office/seq-09 / 80 | 27.09 / 27.38 | timeout | timeout | timeout | timeout |
| redkitchen/seq-14 / 20 | 26.51 / 29.78 | timeout | timeout | timeout | timeout |
| redkitchen/seq-14 / 80 | 17.75 / 19.22 | timeout | timeout | timeout | timeout |
| stairs/seq-04 / 20 | 30.95 / 70.84 | 28.10 / 64.04 (+9.22 / +9.60) | 27.77 / 63.84 (+10.29 / +9.88) | 28.11 / 64.05 (+9.20 / +9.59) | 27.77 / 63.85 (+10.27 / +9.88) |
| stairs/seq-04 / 80 | 39.00 / 48.19 | timeout | timeout | timeout | timeout |

## 224 × 294

**12/12** windows completed all five readouts.

- FrozenVGGT had 12 completed.
- TCO40 had 12 completed.

The supplied principal point differs from the decoder's raster center by (-0.270309, -0.266670) px in (x, y), or 0.379711 px in magnitude, across 12 input windows.

Across views, supplied focal-length changes ranged from +22.12% to +50.69% for fx and -3.75% to +1.19% for fy.

| Readout | Mean error mm | Mean gain vs FrozenSupplied % | Improved both | >5% worse on either |
| --- | ---: | ---: | ---: | ---: |
| FrozenSupplied | 52.09 / 50.29 | +0.00 / +0.00 | 0/12 | 0/12 |
| TCO40 native | 59.43 / 59.66 | -14.53 / -18.56 | 3/12 | 8/12 |
| TCO40 focal only | 38.22 / 42.25 | +28.11 / +19.56 | 10/12 | 2/12 |
| TCO40 principal point only | 59.47 / 59.70 | -14.61 / -18.66 | 3/12 | 8/12 |
| TCO40 both | 38.29 / 42.27 | +27.98 / +19.50 | 10/12 | 2/12 |

| Substitution on the same adapted depth and pose | Error reduction mm | Gain difference pp |
| --- | ---: | ---: |
| Add focal lengths to native | +21.2040 / +17.4120 | +42.6427 / +38.1173 |
| Add principal point to native | -0.0442 / -0.0370 | -0.0818 / -0.0992 |
| Add principal point to focal only | -0.0678 / -0.0173 | -0.1349 / -0.0577 |
| Add focal lengths to principal point only | +21.1804 / +17.4317 | +42.5895 / +38.1588 |

| Recording or stride | Paired | Native gain % | Focal only gain % | Principal point only gain % | Both gain % | Both minus focal pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chess/seq-05 | 2/2 | +3.18 / +14.83 | +38.07 / +34.07 | +3.07 / +14.80 | +37.97 / +34.09 | -0.1013 / +0.0184 |
| fire/seq-04 | 2/2 | +14.94 / -23.32 | +40.45 / +21.88 | +14.82 / -23.52 | +40.36 / +21.86 | -0.0906 / -0.0201 |
| heads/seq-01 | 2/2 | +8.57 / +8.36 | +46.54 / +45.19 | +8.50 / +8.22 | +46.47 / +45.14 | -0.0782 / -0.0472 |
| office/seq-09 | 2/2 | -56.18 / -44.01 | +7.55 / +3.10 | -56.25 / -44.26 | +7.18 / +2.75 | -0.3693 / -0.3485 |
| redkitchen/seq-14 | 2/2 | -22.37 / -35.49 | +28.58 / +17.48 | -22.45 / -35.44 | +28.50 / +17.51 | -0.0861 / +0.0270 |
| stairs/seq-04 | 2/2 | -35.32 / -31.70 | +7.47 / -4.35 | -35.36 / -31.73 | +7.39 / -4.33 | -0.0841 / +0.0241 |
| Stride 20 | 6/6 | -17.64 / -20.95 | +30.45 / +24.84 | -17.70 / -21.06 | +30.36 / +24.80 | -0.0895 / -0.0353 |
| Stride 80 | 6/6 | -11.42 / -16.16 | +25.77 / +14.28 | -11.52 / -16.26 | +25.59 / +14.20 | -0.1804 / -0.0802 |
| Equal-room mean | 6/6 rooms | -14.53 / -18.56 | +28.11 / +19.56 | -14.61 / -18.66 | +27.98 / +19.50 | -0.1349 / -0.0577 |

| Recording / stride | Frozen supplied mm | Native mm (% gain) | Focal only mm (% gain) | Principal point only mm (% gain) | Both mm (% gain) |
| --- | ---: | ---: | ---: | ---: | ---: |
| chess/seq-05 / 20 | 72.61 / 80.84 | 77.70 / 65.31 (-7.02 / +19.21) | 50.11 / 57.01 (+30.98 / +29.47) | 77.80 / 65.36 (-7.16 / +19.15) | 50.13 / 56.97 (+30.96 / +29.53) |
| chess/seq-05 / 80 | 70.01 / 66.85 | 60.64 / 59.86 (+13.39 / +10.45) | 38.39 / 41.00 (+45.16 / +38.67) | 60.70 / 59.87 (+13.30 / +10.45) | 38.52 / 41.01 (+44.98 / +38.65) |
| fire/seq-04 / 20 | 38.73 / 30.91 | 37.39 / 46.84 (+3.45 / -51.55) | 21.81 / 22.92 (+43.68 / +25.84) | 37.45 / 46.89 (+3.30 / -51.71) | 21.88 / 22.96 (+43.51 / +25.72) |
| fire/seq-04 / 80 | 55.10 / 36.00 | 40.54 / 34.23 (+26.42 / +4.91) | 34.59 / 29.55 (+37.22 / +17.92) | 40.59 / 34.32 (+26.33 / +4.67) | 34.60 / 29.52 (+37.21 / +17.99) |
| heads/seq-01 / 20 | 27.65 / 21.80 | 22.28 / 16.34 (+19.43 / +25.05) | 11.67 / 10.82 (+57.80 / +50.37) | 22.28 / 16.35 (+19.42 / +25.00) | 11.67 / 10.82 (+57.79 / +50.35) |
| heads/seq-01 / 80 | 22.41 / 20.83 | 22.92 / 22.56 (-2.29 / -8.33) | 14.50 / 12.49 (+35.29 / +40.01) | 22.95 / 22.61 (-2.42 / -8.55) | 14.53 / 12.51 (+35.14 / +39.93) |
| office/seq-09 / 20 | 59.27 / 39.71 | 73.94 / 51.24 (-24.76 / -29.03) | 50.37 / 34.04 (+15.00 / +14.29) | 73.97 / 51.35 (-24.81 / -29.32) | 50.51 / 34.10 (+14.78 / +14.11) |
| office/seq-09 / 80 | 40.88 / 40.16 | 76.68 / 63.85 (-87.59 / -59.00) | 40.84 / 43.40 (+0.10 / -8.09) | 76.72 / 63.93 (-87.69 / -59.20) | 41.04 / 43.62 (-0.41 / -8.62) |
| redkitchen/seq-14 / 20 | 55.25 / 52.46 | 81.15 / 88.27 (-46.87 / -68.26) | 39.89 / 45.77 (+27.81 / +12.75) | 81.17 / 88.28 (-46.91 / -68.27) | 39.92 / 45.75 (+27.75 / +12.80) |
| redkitchen/seq-14 / 80 | 59.16 / 48.86 | 57.90 / 50.19 (+2.12 / -2.73) | 41.79 / 38.01 (+29.35 / +22.21) | 57.97 / 50.13 (+2.00 / -2.61) | 41.86 / 38.00 (+29.24 / +22.22) |
| stairs/seq-04 / 20 | 42.32 / 83.18 | 63.51 / 100.74 (-50.09 / -21.12) | 39.18 / 69.60 (+7.43 / +16.32) | 63.51 / 100.79 (-50.07 / -21.18) | 39.19 / 69.61 (+7.38 / +16.31) |
| stairs/seq-04 / 80 | 81.66 / 81.88 | 98.44 / 116.49 (-20.55 / -42.27) | 75.52 / 102.37 (+7.52 / -25.03) | 98.52 / 116.50 (-20.65 / -42.29) | 75.62 / 102.32 (+7.39 / -24.97) |

## Shared windows across rasters

Both rasters completed all five readouts on 1/12 shared source windows. Any differences between rasters are descriptive because raster size changes both the model input and evaluation support.

| Raster | Native gain % | Focal only gain % | Principal point only gain % | Both gain % |
| --- | ---: | ---: | ---: | ---: |
| 392 × 518 | +9.22 / +9.60 | +10.29 / +9.88 | +9.20 / +9.59 | +10.27 / +9.88 |
| 224 × 294 | -50.09 / -21.12 | +7.43 / +16.32 | -50.07 / -21.18 | +7.38 / +16.31 |

VGGT fixes the principal point at the raster center. The nominal 7-Scenes calibration uses a common principal point across these recordings, so this arm tests the effect of a small, fixed offset at each raster. Six rooms and one optimizer seed limit generalization.
