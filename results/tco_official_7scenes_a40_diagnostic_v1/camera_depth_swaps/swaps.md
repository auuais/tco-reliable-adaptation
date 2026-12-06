# Camera and depth swap diagnostic

Each native camera and axial depth pair roundtrips to its sealed point map before swapping. The offline hybrids combine operands from the instrumented 10-update endpoints. Every row uses the same reference-valid pixels and official alignment. Model confidence does not gate support. The rig-span match multiplies borrowed depth by the recipient’s RMS pairwise camera-center separation divided by the donor’s. This uses predicted cameras and depth only. Keeping each arm’s own depth and cameras has a unit multiplier and leaves its reprojection unchanged.

| Recording | Swap convention | Camera operands | Depth operands | Accuracy, mm | Completeness, mm |
|---|---|---|---|---:|---:|
| office/seq-07 | Native | FP32/native | FP32/native | 162.60 | 193.89 |
| office/seq-07 | Native | Packed | Packed | 188.11 | 217.43 |
| office/seq-07 | Naive | FP32/native | Packed | 173.10 | 197.72 |
| office/seq-07 | Naive | Packed | FP32/native | 180.69 | 206.43 |
| office/seq-07 | Rig-span matched | FP32/native | Packed | 169.91 | 196.73 |
| office/seq-07 | Rig-span matched | Packed | FP32/native | 181.24 | 210.55 |
| stairs/seq-01 | Native | FP32/native | FP32/native | 118.12 | 110.14 |
| stairs/seq-01 | Native | Packed | Packed | 51.23 | 67.40 |
| stairs/seq-01 | Naive | FP32/native | Packed | 128.42 | 83.06 |
| stairs/seq-01 | Naive | Packed | FP32/native | 81.09 | 109.02 |
| stairs/seq-01 | Rig-span matched | FP32/native | Packed | 66.92 | 89.10 |
| stairs/seq-01 | Rig-span matched | Packed | FP32/native | 133.53 | 111.69 |

## Predicted camera gauges

Spans are in each model’s predicted world units. A span smaller than 0.01% of median positive depth or a cross-rig multiplier outside 0.1× to 10× is flagged unstable.

| Recording | FP32/native span | Packed span | FP32 span / packed span | Unstable |
|---|---:|---:|---:|:---:|
| office/seq-07 | 0.641752 | 0.664164 | 0.9663× | No |
| stairs/seq-01 | 0.340118 | 0.565003 | 0.6020× | No |

## Conditional error changes

Each change replaces FP32/native operands with PackedStorage operands while the other set of operands stays fixed. All changes are in millimetres. Large interactions or effects that change direction across settings leave attribution ambiguous.

| Recording | Swap convention | Error | Camera with FP32 depth | Camera with packed depth | Depth with FP32 cameras | Depth with packed cameras | Interaction | Native replay drift |
|---|---|---|---:|---:|---:|---:|---:|---:|
| office/seq-07 | Naive | Accuracy | +18.092 | +15.010 | +10.501 | +7.420 | -3.081 | 0.0003 |
| office/seq-07 | Naive | Completeness | +12.543 | +19.711 | +3.836 | +11.004 | +7.168 | 0.0004 |
| office/seq-07 | Rig-span matched | Accuracy | +18.639 | +18.206 | +7.306 | +6.873 | -0.433 | 0.0003 |
| office/seq-07 | Rig-span matched | Completeness | +16.664 | +20.709 | +2.838 | +6.883 | +4.044 | 0.0004 |
| stairs/seq-01 | Naive | Accuracy | -37.032 | -77.185 | +10.294 | -29.859 | -40.153 | 0.0000 |
| stairs/seq-01 | Naive | Completeness | -1.118 | -15.661 | -27.080 | -41.623 | -14.543 | 0.0000 |
| stairs/seq-01 | Rig-span matched | Accuracy | +15.405 | -15.692 | -51.199 | -82.296 | -31.097 | 0.0000 |
| stairs/seq-01 | Rig-span matched | Completeness | +1.552 | -21.703 | -21.038 | -44.293 | -23.255 | 0.0000 |

A factor is identified only when its conditional effects agree in sign, both are larger than the other factor’s effects and numerical replay drift, and the result persists across the two swap conventions with a stable rig span.

- office/seq-07. Accuracy camera, completeness camera.
- stairs/seq-01. Accuracy ambiguous, completeness ambiguous.

## Instrumented endpoints and the original benchmark

These direction checks compare independent runs. The FP32/native instrumented endpoint also uses direct restoration. A mechanism inferred from a captured pair applies first to that pair. A reversal against the original benchmark leaves the mechanism of its gap unresolved.

| Recording | Error | Original packed minus TCO, mm | Instrumented packed minus FP32/native, mm | Same direction |
|---|---|---:|---:|:---:|
| office/seq-07 | Accuracy | +26.96 | +25.51 | Yes |
| office/seq-07 | Completeness | +13.97 | +23.55 | Yes |
| stairs/seq-01 | Accuracy | +54.68 | -66.89 | No |
| stairs/seq-01 | Completeness | +63.99 | -42.74 | No |

## Predicted cameras relative to supplied priors

Rotation uses relative pose for every view pair. Translation direction compares camera baselines in the first view’s coordinates. Baseline ratios divide each rig’s pairwise length by its own RMS span before comparison. Translation summaries omit pairs with supplied separation below 2 cm or with either separation below 10% of its rig’s RMS span. A prior RMS span below 5 cm or a collapsed predicted rig suppresses translation summaries. Focal error averages absolute percent differences for both axes over all views.

| Recording | Predicted arm | Prior RMS baseline, m | Mean relative rotation, ° | Median direction, ° | Normalized baseline ratio range | Mean absolute focal error | Translation pairs omitted |
|---|---|---:|---:|---:|---:|---:|---:|
| office/seq-07 | FP32/native | 1.411 | 30.69 | 1.90 | 0.93–1.16× | 1.08% | 0 |
| office/seq-07 | Packed | 1.411 | 30.63 | 1.71 | 0.96–1.03× | 0.87% | 0 |
| stairs/seq-01 | FP32/native | 1.750 | 4.75 | 7.21 | 0.82–1.13× | 1.02% | 0 |
| stairs/seq-01 | Packed | 1.750 | 2.62 | 2.21 | 0.98–1.01× | 0.62% | 0 |
