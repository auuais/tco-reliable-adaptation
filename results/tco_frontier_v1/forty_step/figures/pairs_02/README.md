# Two-room pilot · ten and forty updates

The standard and packed 40-update methods both returned scored surfaces for **2/2** room/seed pairs. The corresponding original 10-update comparison returned **2/2**. **2/2** have all four outputs, identical signed frames and reference support, and matching first-ten source permutations.

Both arms use the same five views, 384 trainable adapter tensors and local learning rate of 0.0003. The authors' published 40-step setting uses 0.001. The supplied-camera readout uses provided camera calibration. The native readout uses the model's predicted cameras.

## Absolute forty-update results

| Readout | Method | Accuracy ↓ (mm) | Completeness ↓ (mm) | Scene time ↓ (s) | Peak live ↓ (GiB) |
|---|---|---:|---:|---:|---:|
| Supplied cameras | Standard 40 | 269.46 | 223.89 | 72.52 | 7.50 |
| Supplied cameras | Packed 40 | 508.30 | 421.55 | 67.38 | 5.85 |
| Predicted cameras | Standard 40 | 295.37 | 271.52 | 72.49 | 7.50 |
| Predicted cameras | Packed 40 | 472.24 | 353.99 | 67.36 | 5.85 |

Each column is the equal-room mean of the arm's available within-room medians. The speedup below uses room ratios before averaging. [40-update figure (PDF)](forty_standard_vs_packed.pdf) · [PNG](forty_standard_vs_packed.png)

## Does the ten-update result transfer?

| Readout | Updates | Accuracy error change | Completeness error change | Scene speedup | Peak saving |
|---|---:|---:|---:|---:|---:|
| Supplied cameras | 10 | +2.82% | -3.32% | 1.398× | 22.07% |
| Supplied cameras | 40 | +44.71% | +44.98% | 1.077× | 22.07% |
| Predicted cameras | 10 | -2.37% | +0.40% | 1.398× | 22.07% |
| Predicted cameras | 40 | +28.69% | +13.57% | 1.077× | 22.07% |

Across the 2 available 40-update pairs, the primary supplied-camera point estimate **missed the two 5% error limits** (+44.71% accuracy and +44.98% completeness) and **missed the combined resource target** (1.077× speedup and 22.07% peak saving).

For supplied cameras, speedup changed by **-0.322×** and peak saving by **-0.000 percentage points** from 10 to 40 updates.

For predicted cameras, speedup changed by **-0.321×** and peak saving by **-0.000 percentage points** from 10 to 40 updates.

[Matched-horizon figure (PDF)](ten_to_forty.pdf) · [PNG](ten_to_forty.png)

## Coverage and uncertainty

The first ETH3D pair(s) are a prespecified interim check. With at most two rooms at one seed, the figures are descriptive and omit inferential intervals.

The supplied-camera 40-update subset with one successful attempt and zero allocator retries in both arms contains 2/2 completed pairs. Its speedup is 1.077×.

On the identical all-four retry-free subset (2/2 matched pairs), speedup is 1.398× at 10 and 1.077× at 40.

[Signed source hashes, all supported ratios and room-level estimates](transfer.json)
