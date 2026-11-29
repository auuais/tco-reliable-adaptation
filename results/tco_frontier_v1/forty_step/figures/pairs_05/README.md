# Five-room pilot · ten and forty updates

The standard and packed 40-update methods both returned scored surfaces for **3/5** room/seed pairs. The corresponding original 10-update comparison returned **5/5**. **3/5** have all four outputs, identical signed frames and reference support, and matching first-ten source permutations.

Both arms use the same five views, 384 trainable adapter tensors and local learning rate of 0.0003. The authors' published 40-step setting uses 0.001. The supplied-camera readout uses provided camera calibration. The native readout uses the model's predicted cameras.

## Absolute forty-update results

| Readout | Method | Accuracy ↓ (mm) | Completeness ↓ (mm) | Scene time ↓ (s) | Peak live ↓ (GiB) |
|---|---|---:|---:|---:|---:|
| Supplied cameras | Standard 40 | 184.96 | 154.79 | 178.67 | 7.61 |
| Supplied cameras | Packed 40 | 343.94 | 286.59 | 69.82 | 5.93 |
| Predicted cameras | Standard 40 | 202.03 | 187.20 | 178.64 | 7.61 |
| Predicted cameras | Packed 40 | 319.98 | 242.33 | 69.81 | 5.93 |

Each column is the equal-room mean of the arm's available within-room medians. The speedup below uses room ratios before averaging. [40-update figure (PDF)](forty_standard_vs_packed.pdf) · [PNG](forty_standard_vs_packed.png)

## Does the ten-update result transfer?

| Readout | Updates | Accuracy error change | Completeness error change | Scene speedup | Peak saving |
|---|---:|---:|---:|---:|---:|
| Supplied cameras | 10 | +2.65% | -1.41% | 1.422× | 22.04% |
| Supplied cameras | 40 | +28.24% | +30.18% | 1.464× | 22.04% |
| Predicted cameras | 10 | -1.83% | -0.57% | 1.422× | 22.04% |
| Predicted cameras | 40 | +19.34% | +9.83% | 1.464× | 22.04% |

Across the 3 available 40-update pairs, the primary supplied-camera point estimate **missed the two 5% error limits** (+28.24% accuracy and +30.18% completeness) and **met the combined resource target** (1.464× speedup and 22.04% peak saving).

For supplied cameras, speedup changed by **+0.042× (95% interval -0.372 to +3.760)** and peak saving by **-0.000 percentage points (95% interval -0.000 to -0.000)** from 10 to 40 updates.

For predicted cameras, speedup changed by **+0.043× (95% interval -0.372 to +3.762)** and peak saving by **-0.000 percentage points (95% interval -0.000 to -0.000)** from 10 to 40 updates.

[Matched-horizon figure (PDF)](ten_to_forty.pdf) · [PNG](ten_to_forty.png)

## Coverage and uncertainty

Courtyard seed 17 retained 3,600 seconds per forty-update arm. Every later forty-update arm received 600 seconds. The original ten-update runs allowed up to two 1,200-second attempts. Across forty-update arms, **3/5** pairs returned both surfaces within 600 seconds of occupied wall time, including teardown. This count applies the same rule to the first pair.

On those 3 common-time pairs, forty-update supplied-camera results are +28.24% accuracy error, +30.18% completeness error, 1.464× speedup and 22.04% peak saving.

- At 40 updates with supplied cameras, one-sided 95% upper packed/standard ratios are 1.6347 for accuracy error, 1.6610 for completeness error, 0.9335 for scene time and 0.7799 for peak live memory.
- At 40 updates with predicted cameras, one-sided 95% upper packed/standard ratios are 1.4407 for accuracy error, 1.2331 for completeness error, 0.9336 for scene time and 0.7799 for peak live memory.
Each room contributes at most one seed. Displayed percentile bounds reflect between-room variability. Seed variability requires the three-seed replication.

The supplied-camera 40-update subset with one successful attempt and zero allocator retries in both arms contains 2/3 completed pairs. Its speedup is 1.077×.

On the identical all-four retry-free subset (2/3 matched pairs), speedup is 1.398× at 10 and 1.077× at 40.

Cases outside the cross-horizon comparison

- Chess, seed 17 · missing forty-update pair.
- Office, seed 17 · missing forty-update pair.

[Signed source hashes, all supported ratios and room-level estimates](transfer.json)
