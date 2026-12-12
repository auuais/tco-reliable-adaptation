# Sensitivity to the clean adaptation reference

This is a secondary descriptive analysis. It compares each actual noisy-training result with two clean adaptations of the same window, archived and repeated, using clean final cameras in all three. The analysis weights each available cell equally. It reports positive deltas for increased errors.

An outcome falls outside the observed range when it is strictly above both clean errors or below both. Two clean observations cannot establish a confidence band or characterize run-to-run variation.

## Results

| Final camera | Endpoint | Paired / registered | Mean Δ vs archive (%) | Mean Δ vs repeat (%) | Lower than both | Higher than both | Outside range | Direction reverses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Supplied rig | Accuracy | 24/24 | +2.87 | +4.33 | 4 | 14 | 18 | 6 |
| Supplied rig | Completeness | 24/24 | +3.06 | +3.95 | 5 | 13 | 18 | 6 |
| Supplied focal only | Accuracy | 24/24 | +1.01 | +4.43 | 3 | 17 | 20 | 4 |
| Supplied focal only | Completeness | 24/24 | -0.19 | +4.22 | 6 | 11 | 17 | 7 |

| Final camera | Both endpoints lower than both clean runs | Both endpoints higher than both clean runs |
| --- | ---: | ---: |
| Supplied rig | 2/24 | 9/24 |
| Supplied focal only | 3/24 | 11/24 |

## By perturbation

Mean paired accuracy / completeness error change, in percent.

| Condition | Readout | Completed | vs archive | vs repeat |
| --- | --- | ---: | ---: | ---: |
| focal_down03 | Supplied rig | 4/4 | +2.27 / -3.73 | +3.90 / -2.45 |
| focal_down10 | Supplied rig | 4/4 | +1.21 / -5.58 | +2.16 / -5.18 |
| focal_up03 | Supplied rig | 4/4 | +4.47 / +6.50 | +6.27 / +7.64 |
| focal_up10 | Supplied rig | 4/4 | +7.37 / +14.14 | +8.76 / +14.93 |
| rot01 | Supplied rig | 4/4 | +3.28 / +6.33 | +4.70 / +7.05 |
| rot02 | Supplied rig | 4/4 | -1.40 / +0.72 | +0.21 / +1.69 |
| focal_down03 | Supplied focal only | 4/4 | -3.28 / -9.32 | +0.04 / -4.89 |
| focal_down10 | Supplied focal only | 4/4 | -4.99 / -12.50 | -2.02 / -8.91 |
| focal_up03 | Supplied focal only | 4/4 | +2.04 / +2.79 | +5.64 / +7.36 |
| focal_up10 | Supplied focal only | 4/4 | +6.22 / +9.63 | +9.84 / +14.35 |
| rot01 | Supplied focal only | 4/4 | +2.72 / +5.07 | +6.18 / +9.50 |
| rot02 | Supplied focal only | 4/4 | +3.35 / +3.20 | +6.89 / +7.93 |

The supplied rig uses the clean intrinsics and poses. The focal-only readout supplies clean focal lengths while retaining the adapted pose and principal point. The original crossed scorer emits focal-only outcomes for focal perturbations. Any added rotation focal-only readouts are separately marked in the score receipts.

Per-cell error deltas in millimetres and percent, joint endpoint counts, perturbation subgroups, and pending outcomes are in [results.json](results.json).
