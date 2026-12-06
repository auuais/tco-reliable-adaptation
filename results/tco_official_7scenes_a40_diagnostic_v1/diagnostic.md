# A40 projection and activation-storage diagnostic

Scored 20 of 20 planned pilot cases and 6 of 6 post-hoc cases. The factorial crosses FP32 versus BF16 frozen projections with native versus source-view activation storage at 10 updates. Exact-arm repeats estimate observed within-arm drift. Instrumented cases are scored separately from the uninstrumented factorial. Office seq-06 was selected after observing the full 10-update panel and is reported as a separate post-hoc check. Ground truth entered CPU scoring after prediction export.

| Recording | Metric | BF16 effect, native tape | BF16 effect, source tape | Source effect, FP32 | Source effect, BF16 | Interaction | Largest absolute repeat drift |
|---|---|---:|---:|---:|---:|---:|---:|
| office/seq-07 | Accuracy, mm | -58.88 | -151.18 | -13.97 | -106.27 | -92.30 | 146.12 |
| office/seq-07 | Completeness, mm | -51.66 | -184.04 | +18.13 | -114.25 | -132.38 | 173.84 |
| stairs/seq-01 | Accuracy, mm | +59.69 | -36.04 | +51.52 | -44.20 | -95.72 | 59.94 |
| stairs/seq-01 | Completeness, mm | +27.25 | -20.35 | +26.22 | -21.38 | -47.59 | 48.95 |

Positive effects increase error. Repeat differences are an empirical reference from these runs. All factorial cells use direct parameter restoration. The exact TCO repeat uses native restoration, so the difference between that repeat and the FP32/native factorial cell also includes the restoration policy. This two-recording diagnostic cannot establish seed or recording generality.

- office/seq-07, accuracy. Projection ambiguous. Source tape ambiguous.
- office/seq-07, completeness. Projection ambiguous. Source tape ambiguous.
- stairs/seq-01, accuracy. Projection ambiguous. Source tape ambiguous.
- stairs/seq-01, completeness. Projection ambiguous. Source tape ambiguous.

## Scored outcomes

| Recording | Diagnostic arm | Accuracy, mm | Completeness, mm |
|---|---|---:|---:|
| office/seq-07 | ProjectionFP32_TapeNative | 187.37 | 195.21 |
| office/seq-07 | ProjectionBF16_TapeNative | 128.49 | 143.55 |
| office/seq-07 | ProjectionFP32_TapeSource | 173.41 | 213.34 |
| office/seq-07 | ProjectionBF16_TapeSource | 22.22 | 29.29 |
| office/seq-07 | RepeatTCO10 | 167.43 | 201.25 |
| office/seq-07 | RepeatPackedStorage10 | 183.67 | 205.76 |
| office/seq-07 | Instrumented_ProjectionFP32_TapeNative | 162.60 | 193.89 |
| office/seq-07 | Instrumented_ProjectionBF16_TapeNative | 28.71 | 30.71 |
| office/seq-07 | Instrumented_ProjectionFP32_TapeSource | 20.69 | 27.71 |
| office/seq-07 | Instrumented_ProjectionBF16_TapeSource | 188.11 | 217.43 |
| stairs/seq-01 | ProjectionFP32_TapeNative | 41.35 | 67.04 |
| stairs/seq-01 | ProjectionBF16_TapeNative | 101.03 | 94.29 |
| stairs/seq-01 | ProjectionFP32_TapeSource | 92.87 | 93.25 |
| stairs/seq-01 | ProjectionBF16_TapeSource | 56.83 | 72.91 |
| stairs/seq-01 | RepeatTCO10 | 105.04 | 110.26 |
| stairs/seq-01 | RepeatPackedStorage10 | 75.05 | 87.07 |
| stairs/seq-01 | Instrumented_ProjectionFP32_TapeNative | 118.12 | 110.14 |
| stairs/seq-01 | Instrumented_ProjectionBF16_TapeNative | 92.79 | 79.58 |
| stairs/seq-01 | Instrumented_ProjectionFP32_TapeSource | 30.79 | 61.94 |
| stairs/seq-01 | Instrumented_ProjectionBF16_TapeSource | 51.23 | 67.40 |

## Post-hoc Office seq-06

The selection followed the complete 10-update panel. The native-restoration TCO repeat and instrumented runs differ from the direct-restoration clean factor cases. Comparisons across those settings include those differences.

| Diagnostic arm | Status | Accuracy, mm | Completeness, mm |
|---|---|---:|---:|
| RepeatTCO10 | completed | 67.06 | 73.61 |
| ProjectionBF16_TapeNative | completed | 80.82 | 106.60 |
| RepeatPackedStorage10 | completed | 55.16 | 72.62 |
| ProjectionFP32_TapeSource | completed | 51.99 | 76.31 |
| Instrumented_ProjectionFP32_TapeNative | completed | 145.91 | 191.19 |
| Instrumented_ProjectionBF16_TapeSource | completed | 383.34 | 621.29 |

Accuracy repeat minus original. TCO10 -41.57 mm, PackedStorage10 -120.18 mm.

Completeness repeat minus original. TCO10 -64.64 mm, PackedStorage10 -267.49 mm.
