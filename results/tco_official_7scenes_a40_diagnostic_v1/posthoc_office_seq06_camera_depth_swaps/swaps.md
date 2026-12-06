# Post-hoc Office seq-06 camera and depth swaps

Office seq-06 was selected after observing the full 10-update panel.

Each native camera and axial depth pair roundtrips to its sealed point map before swapping. The offline hybrids combine operands from the instrumented 10-update endpoints. Every row uses the same reference-valid pixels and official alignment. Model confidence does not gate support. The rig-span match multiplies borrowed depth by the recipient’s RMS pairwise camera-center separation divided by the donor’s. This uses predicted cameras and depth only. Keeping each arm’s own depth and cameras has a unit multiplier and leaves its reprojection unchanged.

| Recording | Swap convention | Camera operands | Depth operands | Accuracy, mm | Completeness, mm |
|---|---|---|---|---:|---:|
| office/seq-06 | Native | FP32/native | FP32/native | 145.91 | 191.19 |
| office/seq-06 | Native | Packed | Packed | 383.34 | 621.29 |
| office/seq-06 | Naive | FP32/native | Packed | 141.55 | 187.24 |
| office/seq-06 | Naive | Packed | FP32/native | 365.00 | 607.11 |
| office/seq-06 | Rig-span matched | FP32/native | Packed | 139.07 | 229.38 |
| office/seq-06 | Rig-span matched | Packed | FP32/native | 394.98 | 555.03 |

## Predicted camera gauges

Spans are in each model’s predicted world units. A span smaller than 0.01% of median positive depth or a cross-rig multiplier outside 0.1× to 10× is flagged unstable.

| Recording | FP32/native span | Packed span | FP32 span / packed span | Unstable |
|---|---:|---:|---:|:---:|
| office/seq-06 | 0.642069 | 0.814325 | 0.7885× | No |

## Conditional error changes

Each change replaces FP32/native operands with PackedStorage operands while the other set of operands stays fixed. All changes are in millimetres. Large interactions or effects that change direction across settings leave attribution ambiguous.

| Recording | Swap convention | Error | Camera with FP32 depth | Camera with packed depth | Depth with FP32 cameras | Depth with packed cameras | Interaction | Native replay drift |
|---|---|---|---:|---:|---:|---:|---:|---:|
| office/seq-06 | Naive | Accuracy | +219.088 | +241.797 | -4.365 | +18.344 | +22.709 | 0.0024 |
| office/seq-06 | Naive | Completeness | +415.923 | +434.046 | -3.948 | +14.175 | +18.124 | 0.0004 |
| office/seq-06 | Rig-span matched | Accuracy | +249.070 | +244.275 | -6.843 | -11.639 | -4.796 | 0.0024 |
| office/seq-06 | Rig-span matched | Completeness | +363.839 | +391.906 | +38.192 | +66.259 | +28.067 | 0.0004 |

A factor is identified only when its conditional effects agree in sign, both are larger than the other factor’s effects and numerical replay drift, and the result persists across the two swap conventions with a stable rig span.

- office/seq-06. Accuracy camera, completeness camera.

## Instrumented endpoints and the original benchmark

These direction checks compare independent runs. The FP32/native instrumented endpoint also uses direct restoration. A mechanism inferred from a captured pair applies first to that pair. A reversal against the original benchmark leaves the mechanism of its gap unresolved.

| Recording | Error | Original packed minus TCO, mm | Instrumented packed minus FP32/native, mm | Same direction |
|---|---|---:|---:|:---:|
| office/seq-06 | Accuracy | +66.71 | +237.43 | Yes |
| office/seq-06 | Completeness | +201.87 | +430.10 | Yes |

## Predicted cameras relative to supplied priors

Rotation uses relative pose for every view pair. Translation direction compares camera baselines in the first view’s coordinates. Baseline ratios divide each rig’s pairwise length by its own RMS span before comparison. Translation summaries omit pairs with supplied separation below 2 cm or with either separation below 10% of its rig’s RMS span. A prior RMS span below 5 cm or a collapsed predicted rig suppresses translation summaries. Focal error averages absolute percent differences for both axes over all views.

| Recording | Predicted arm | Prior RMS baseline, m | Mean relative rotation, ° | Median direction, ° | Normalized baseline ratio range | Mean absolute focal error | Translation pairs omitted |
|---|---|---:|---:|---:|---:|---:|---:|
| office/seq-06 | FP32/native | 1.523 | 31.40 | 14.80 | 0.78–1.95× | 2.02% | 0 |
| office/seq-06 | Packed | 1.523 | 63.55 | 34.74 | 0.49–5.69× | 1.77% | 0 |
