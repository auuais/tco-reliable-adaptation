# SIX120 A40 scoring

Primary scope is the full registered roster. Driving scores apply to measured LiDAR support.

## Pilot validation

54/54 jobs have collected attempts. 54 have scores and 54 have repeated CPU scores.

Execution audit has 0 pilot mismatches and 0 pilot score errors.

| Arm | Attempts | Occupied s/attempt | Warm s | Cold s | Peak allocated GiB | Peak reserved GiB | Verified MiB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FrozenVGGT | 6 | 16.23 | 1.42 | 10.22 | 6.51 | 6.75 | 2.40 |
| PackedStorage10@0.0003 | 6 | 28.14 | 13.29 | 21.76 | 6.10 | 7.22 | 1.38 |
| PackedStorage10@0.0010 | 6 | 28.25 | 13.25 | 21.75 | 6.10 | 7.21 | 1.40 |
| PackedStorage40@0.0003 | 6 | 58.89 | 43.84 | 52.28 | 6.10 | 7.22 | 1.38 |
| PackedStorage40@0.0010 | 6 | 59.17 | 44.09 | 52.65 | 6.10 | 7.22 | 1.40 |
| TCO10@0.0003 | 6 | 31.95 | 16.83 | 25.32 | 11.48 | 11.99 | 1.35 |
| TCO10@0.0010 | 6 | 31.76 | 16.62 | 25.17 | 11.48 | 11.99 | 1.38 |
| TCO40@0.0003 | 6 | 62.14 | 47.29 | 55.73 | 11.48 | 11.99 | 1.34 |
| TCO40@0.0010 | 6 | 62.08 | 47.31 | 55.72 | 11.48 | 11.99 | 1.40 |

The launcher rejected 5 startup invocations before the model loaded. They occupied 29.34 seconds and completed zero optimizer updates. The public evidence archive preserves their separate receipts.

## Primary coverage

| Arm | Planned | First attempt scored | Scored through retry |
| --- | ---: | ---: | ---: |
| FrozenVGGT | 120 | 120 | 120 |
| PackedStorage10@0.0003 | 120 | 120 | 120 |
| PackedStorage10@0.0010 | 120 | 120 | 120 |
| PackedStorage40@0.0003 | 120 | 120 | 120 |
| PackedStorage40@0.0010 | 120 | 120 | 120 |
| TCO10@0.0003 | 120 | 120 | 120 |
| TCO10@0.0010 | 120 | 120 | 120 |
| TCO40@0.0003 | 120 | 120 | 120 |
| TCO40@0.0010 | 120 | 120 | 120 |

## Matched geometry through retry

Effects average the six datasets equally. Brackets give paired site bootstrap 95% intervals. Positive gains favor the candidate. Positive degradation means larger PackedStorage errors.

| Comparison | Effect | Matched windows | Accuracy % | Completeness % | Both packed upper bounds ≤ 5% |
| --- | --- | ---: | ---: | ---: | --- |
| TCO10@0.0003 vs frozen direct | gain | 120 | +7.87 [+3.23, +11.94] | +16.94 [+11.35, +21.28] | — |
| TCO10@0.0003 vs frozen depth | gain | 120 | +9.98 [+5.35, +13.99] | +9.06 [+3.14, +13.63] | — |
| TCO10@0.0010 vs frozen direct | gain | 120 | +10.17 [+2.82, +16.29] | +16.75 [+7.59, +23.56] | — |
| TCO10@0.0010 vs frozen depth | gain | 120 | +11.93 [+4.78, +17.99] | +8.97 [-0.71, +16.22] | — |
| TCO40@0.0003 vs frozen direct | gain | 120 | +11.10 [+4.72, +16.59] | +16.68 [+5.34, +24.40] | — |
| TCO40@0.0003 vs frozen depth | gain | 120 | +13.02 [+6.94, +18.27] | +9.04 [-3.03, +17.09] | — |
| TCO40@0.0010 vs frozen direct | gain | 120 | +3.86 [-6.71, +12.55] | +2.06 [-18.32, +17.92] | — |
| TCO40@0.0010 vs frozen depth | gain | 120 | +5.74 [-4.00, +14.03] | -6.61 [-27.83, +10.11] | — |
| PackedStorage10@0.0003 vs frozen direct | gain | 120 | +7.80 [+2.79, +12.22] | +17.61 [+11.64, +22.12] | — |
| PackedStorage10@0.0003 vs frozen depth | gain | 120 | +9.90 [+5.09, +14.20] | +9.82 [+3.51, +14.50] | — |
| PackedStorage10@0.0010 vs frozen direct | gain | 120 | +7.53 [-4.10, +16.22] | +12.74 [-0.62, +21.19] | — |
| PackedStorage10@0.0010 vs frozen depth | gain | 120 | +9.50 [-1.07, +17.63] | +4.72 [-9.48, +13.64] | — |
| PackedStorage40@0.0003 vs frozen direct | gain | 120 | +10.66 [+3.74, +16.49] | +19.67 [+12.52, +25.08] | — |
| PackedStorage40@0.0003 vs frozen depth | gain | 120 | +12.57 [+6.19, +18.16] | +12.19 [+4.69, +17.85] | — |
| PackedStorage40@0.0010 vs frozen direct | gain | 120 | +1.96 [-15.18, +14.17] | +9.35 [-6.11, +19.74] | — |
| PackedStorage40@0.0010 vs frozen depth | gain | 120 | +4.14 [-11.51, +15.63] | +1.25 [-15.15, +12.20] | — |
| PackedStorage10@0.0003 vs TCO10@0.0003 | degradation | 120 | +0.11 [-1.52, +1.64] | -0.84 [-2.52, +0.97] | Yes |
| PackedStorage40@0.0003 vs TCO40@0.0003 | degradation | 120 | +0.42 [-1.71, +2.57] | -2.77 [-7.27, +1.79] | Yes |
| TCO40@0.0003 vs TCO10@0.0003 | gain | 120 | +3.57 [+0.03, +7.08] | +0.46 [-11.69, +6.98] | — |
| PackedStorage40@0.0003 vs PackedStorage10@0.0003 | gain | 120 | +3.25 [-0.25, +6.63] | +3.13 [-0.14, +6.13] | — |
| PackedStorage10@0.0010 vs TCO10@0.0010 | degradation | 120 | +3.18 [-3.43, +9.51] | +4.73 [-0.55, +10.30] | No |
| PackedStorage40@0.0010 vs TCO40@0.0010 | degradation | 120 | +3.21 [-5.98, +11.91] | -2.10 [-10.69, +9.68] | No |
| TCO40@0.0010 vs TCO10@0.0010 | gain | 120 | -6.65 [-13.65, -0.39] | -13.44 [-30.80, -0.52] | — |
| PackedStorage40@0.0010 vs PackedStorage10@0.0010 | gain | 120 | -6.31 [-13.41, +0.86] | -3.57 [-10.56, +2.59] | — |
| TCO10@0.0003 vs frozen direct on matched learning-rate windows | gain | 120 | +7.87 [+3.23, +11.94] | +16.94 [+11.35, +21.28] | — |
| TCO10@0.0010 vs frozen direct on matched learning-rate windows | gain | 120 | +10.17 [+2.82, +16.29] | +16.75 [+7.59, +23.56] | — |
| TCO10@0.0003 vs frozen depth on matched learning-rate windows | gain | 120 | +9.98 [+5.35, +13.99] | +9.06 [+3.14, +13.63] | — |
| TCO10@0.0010 vs frozen depth on matched learning-rate windows | gain | 120 | +11.93 [+4.78, +17.99] | +8.97 [-0.71, +16.22] | — |
| TCO10@0.0010 vs TCO10@0.0003 on matched learning-rate windows | gain | 120 | +2.55 [-2.58, +7.39] | +0.81 [-5.13, +6.08] | — |
| TCO40@0.0003 vs frozen direct on matched learning-rate windows | gain | 120 | +11.10 [+4.72, +16.59] | +16.68 [+5.34, +24.40] | — |
| TCO40@0.0010 vs frozen direct on matched learning-rate windows | gain | 120 | +3.86 [-6.71, +12.55] | +2.06 [-18.32, +17.92] | — |
| TCO40@0.0003 vs frozen depth on matched learning-rate windows | gain | 120 | +13.02 [+6.94, +18.27] | +9.04 [-3.03, +17.09] | — |
| TCO40@0.0010 vs frozen depth on matched learning-rate windows | gain | 120 | +5.74 [-4.00, +14.03] | -6.61 [-27.83, +10.11] | — |
| TCO40@0.0010 vs TCO40@0.0003 on matched learning-rate windows | gain | 120 | -7.53 [-15.67, -0.31] | -15.52 [-35.35, +0.75] | — |
| PackedStorage10@0.0003 vs frozen direct on matched learning-rate windows | gain | 120 | +7.80 [+2.79, +12.22] | +17.61 [+11.64, +22.12] | — |
| PackedStorage10@0.0010 vs frozen direct on matched learning-rate windows | gain | 120 | +7.53 [-4.10, +16.22] | +12.74 [-0.62, +21.19] | — |
| PackedStorage10@0.0003 vs frozen depth on matched learning-rate windows | gain | 120 | +9.90 [+5.09, +14.20] | +9.82 [+3.51, +14.50] | — |
| PackedStorage10@0.0010 vs frozen depth on matched learning-rate windows | gain | 120 | +9.50 [-1.07, +17.63] | +4.72 [-9.48, +13.64] | — |
| PackedStorage10@0.0010 vs PackedStorage10@0.0003 on matched learning-rate windows | gain | 120 | +0.17 [-8.07, +7.38] | -4.82 [-14.29, +3.29] | — |
| PackedStorage40@0.0003 vs frozen direct on matched learning-rate windows | gain | 120 | +10.66 [+3.74, +16.49] | +19.67 [+12.52, +25.08] | — |
| PackedStorage40@0.0010 vs frozen direct on matched learning-rate windows | gain | 120 | +1.96 [-15.18, +14.17] | +9.35 [-6.11, +19.74] | — |
| PackedStorage40@0.0003 vs frozen depth on matched learning-rate windows | gain | 120 | +12.57 [+6.19, +18.16] | +12.19 [+4.69, +17.85] | — |
| PackedStorage40@0.0010 vs frozen depth on matched learning-rate windows | gain | 120 | +4.14 [-11.51, +15.63] | +1.25 [-15.15, +12.20] | — |
| PackedStorage40@0.0010 vs PackedStorage40@0.0003 on matched learning-rate windows | gain | 120 | -9.47 [-21.13, +2.00] | -11.71 [-24.82, -0.94] | — |
| PackedStorage10@0.0003 vs TCO10@0.0003 on matched learning-rate windows | degradation | 120 | +0.11 [-1.52, +1.64] | -0.84 [-2.52, +0.97] | Yes |
| PackedStorage10@0.0010 vs TCO10@0.0010 on matched learning-rate windows | degradation | 120 | +3.18 [-3.43, +9.51] | +4.73 [-0.55, +10.30] | No |
| PackedStorage40@0.0003 vs TCO40@0.0003 on matched learning-rate windows | degradation | 120 | +0.42 [-1.71, +2.57] | -2.77 [-7.27, +1.79] | Yes |
| PackedStorage40@0.0010 vs TCO40@0.0010 on matched learning-rate windows | degradation | 120 | +3.21 [-5.98, +11.91] | -2.10 [-10.69, +9.68] | No |

## Paired PackedStorage resource savings through retry

| Comparison | Warm % | Cold % | Occupied % | Peak allocated % | Peak reserved % |
| --- | ---: | ---: | ---: | ---: | ---: |
| PackedStorage10@0.0003 vs TCO10@0.0003 | +21.63 [+21.20, +22.07] | +13.84 [+13.34, +14.36] | +10.60 [+10.11, +11.10] | +46.20 [+46.20, +46.20] | +40.56 [+40.52, +40.61] |
| PackedStorage40@0.0003 vs TCO40@0.0003 | +8.22 [+7.90, +8.52] | +6.74 [+6.40, +7.09] | +5.77 [+5.40, +6.13] | +46.20 [+46.20, +46.20] | +40.39 [+40.35, +40.42] |
| PackedStorage10@0.0010 vs TCO10@0.0010 | +21.28 [+20.82, +21.71] | +13.76 [+13.29, +14.21] | +10.61 [+10.16, +11.05] | +46.20 [+46.20, +46.20] | +40.56 [+40.52, +40.60] |
| PackedStorage40@0.0010 vs TCO40@0.0010 | +8.43 [+8.20, +8.64] | +7.17 [+6.88, +7.46] | +6.16 [+5.85, +6.46] | +46.20 [+46.20, +46.20] | +40.40 [+40.35, +40.46] |
| PackedStorage10@0.0003 vs TCO10@0.0003 on matched learning-rate windows | +21.63 [+21.20, +22.07] | +13.84 [+13.34, +14.36] | +10.60 [+10.11, +11.10] | +46.20 [+46.20, +46.20] | +40.56 [+40.52, +40.61] |
| PackedStorage10@0.0010 vs TCO10@0.0010 on matched learning-rate windows | +21.28 [+20.82, +21.71] | +13.76 [+13.29, +14.21] | +10.61 [+10.16, +11.05] | +46.20 [+46.20, +46.20] | +40.56 [+40.52, +40.60] |
| PackedStorage40@0.0003 vs TCO40@0.0003 on matched learning-rate windows | +8.22 [+7.90, +8.52] | +6.74 [+6.40, +7.09] | +5.77 [+5.40, +6.13] | +46.20 [+46.20, +46.20] | +40.39 [+40.35, +40.42] |
| PackedStorage40@0.0010 vs TCO40@0.0010 on matched learning-rate windows | +8.43 [+8.20, +8.64] | +7.17 [+6.88, +7.46] | +6.16 [+5.85, +6.46] | +46.20 [+46.20, +46.20] | +40.40 [+40.35, +40.46] |

## Independent verification

1080/1080 primary jobs with scores have passed the independent CPU geometry replay. 0 exceeded the 0.1 mm tolerance and 0 had audit errors.

The public verifier regenerates tables from scores and receipts using Python and NumPy. Geometry replay runs separately on local prediction and reference packets.

```text
python scripts/audit_tco_six120_a40.py --rebuild regenerated_primary_summary.json
```

The [JSON report](scoring_report.json) records per-dataset and per-window effects, first-pass results, the completion cohort and diagnostics. The [public evidence archive](evidence.json.gz) holds attempt receipts, scores and audit records.
