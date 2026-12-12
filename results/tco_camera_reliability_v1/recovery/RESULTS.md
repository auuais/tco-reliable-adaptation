# Standard-raster TCO timeout recovery

Each recovery attempt uses its original 392 × 518 RGB, camera packet, adaptation worker, seed and evaluator. The original 210-second outcomes remain the primary coverage endpoint.

| Cohort | Method | Original completed | Completed after retries | Scored after retries |
| --- | --- | ---: | ---: | ---: |
| earlier | TCO10 | 7/12 | 12/12 | 12/12 |
| earlier | TCO40 | 3/12 | 12/12 | 12/12 |
| fresh | TCO40 | 1/12 | 12/12 | 12/12 |

Combined original and recovered predictions, giving each scored recording equal weight.

| Cohort | Method | Paired recordings | Native gain accuracy / completeness | Supplied focal gain accuracy / completeness |
| --- | --- | ---: | ---: | ---: |
| earlier | TCO10 | 4 | +6.46% / +3.00% | +6.83% / +3.62% |
| earlier | TCO40 | 4 | +12.90% / +8.50% | +13.14% / +9.13% |
| fresh | TCO40 | 6 | +19.55% / +9.75% | +19.54% / +9.53% |

Change in gain from the narrowest registered spacing to stride 80, paired within recordings.

| Cohort | Method | Paired recordings | Native change accuracy / completeness (pp) | Supplied focal change accuracy / completeness (pp) |
| --- | --- | ---: | ---: | ---: |
| earlier | TCO10 | 4 | +2.59 / +10.47 | +1.82 / +9.46 |
| earlier | TCO40 | 4 | +13.46 / +17.34 | +13.28 / +16.64 |
| fresh | TCO40 | 6 | +8.61 / +0.71 | +8.52 / +1.00 |

Accuracy and completeness gains are mean paired percent error reductions versus frozen VGGT with supplied cameras. Each camera readout uses the same depth within a prediction. Peak allocation and scene time describe the model attempt; occupied time includes the launcher and cleanup where available. Supplied-focal entries inherit native model timing; CPU focal reprojection and canonical geometry scoring run outside that time. Co-scheduling and hardware provenance appear per attempt in the JSON.

| Attempt | Cohort | Method | Scored | Native gain accuracy / completeness | Supplied focal gain accuracy / completeness | Median warm scene | Median peak allocated |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| a40_anchor | fresh | TCO40 | 1 | +8.91% / +9.89% | +9.61% / +9.94% | 53.16 s | 8010 MiB |
| a40_recovery | earlier | TCO10 | 5 | +13.05% / +10.41% | +13.96% / +11.76% | 18.09 s | 8010 MiB |
| a40_recovery | earlier | TCO40 | 9 | +16.88% / +11.38% | +17.18% / +12.11% | 52.15 s | 8010 MiB |
| a40_recovery | fresh | TCO40 | 11 | +20.49% / +9.76% | +20.38% / +9.50% | 52.34 s | 8010 MiB |
| standard | earlier | TCO10 | 7 | +1.75% / -2.30% | +1.73% / -2.20% | 35.43 s | 8010 MiB |
| standard | earlier | TCO40 | 3 | +0.95% / -0.14% | +1.02% / +0.18% | 78.13 s | 8010 MiB |
| standard | fresh | TCO40 | 1 | +9.22% / +9.60% | +10.29% / +9.88% | 94.66 s | 8010 MiB |

The CSV includes both frozen references, millimetre errors, and metric-specific gains. Incomplete attempts contribute coverage and resource evidence without geometry scores.

The matched Stairs/04 anchor took 53.16 s on the A40 and 94.66 s on the RTX 3080. A40 native error changed by +0.34% for accuracy and -0.32% for completeness.

The A40 session used $0.48 of displayed credit. The balance change is rounded to cents. Reconstruction scoring ran on the local CPU. [Rental receipt](rental.json)

[Per-window CSV](results.csv) · [Machine-readable results and attempts](results.json)
