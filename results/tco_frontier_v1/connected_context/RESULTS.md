# Courtyard input-context results

Original frames: 0, 5, 10, 15, 20. Changed frames: 0, 15, 20, 33, 35. Primary comparisons score the same 50,733 reference pixels in retained frames 0, 15 and 20, with one similarity and ICP alignment across those three frames. All surface cells are accuracy / completeness in mm; lower is better.

## Seed 17

| Method | Original matched three | Changed matched three | Change % accuracy / completeness |
| --- | ---: | ---: | ---: |
| Full40 | 451.08 / 443.08 | 85.85 / 85.16 | -80.97 / -80.78 |
| PackedStorage40 | 893.66 / 958.29 | 93.20 / 91.44 | -89.57 / -90.46 |

| Method / context | Scene seconds | Cold seconds | Occupied seconds | Peak allocated GiB | Peak reserved GiB | Status / watchdog seconds |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Full40 / connected | 73.74 | 95.58 | 110.06 | 7.501 | 8.273 | completed / 600 |
| Full40 / original | 74.65 | 97.02 | 111.19 | 7.501 | 8.273 | completed / 3600 |
| PackedStorage40 / connected | 69.05 | 90.28 | 104.19 | 5.846 | 6.891 | completed / 600 |
| PackedStorage40 / original | 70.40 | 92.96 | 106.55 | 5.846 | 6.832 | completed / 3600 |

### Retained-frame contributions

Each frame is measured against the common three-frame union under the single joint alignment; these are not separately aligned frame scores.

| Method / context | Frame | Pixels | Accuracy / completeness mm |
| --- | ---: | ---: | ---: |
| Full40 / connected | 0 | 21108 | 67.67 / 64.15 |
| Full40 / connected | 15 | 12324 | 103.32 / 102.03 |
| Full40 / connected | 20 | 17301 | 95.57 / 98.77 |
| Full40 / original | 0 | 21108 | 476.16 / 329.48 |
| Full40 / original | 15 | 12324 | 401.28 / 482.08 |
| Full40 / original | 20 | 17301 | 455.96 / 553.88 |
| PackedStorage40 / connected | 0 | 21108 | 57.54 / 52.43 |
| PackedStorage40 / connected | 15 | 12324 | 101.44 / 103.74 |
| PackedStorage40 / connected | 20 | 17301 | 130.84 / 130.27 |
| PackedStorage40 / original | 0 | 21108 | 777.40 / 575.25 |
| PackedStorage40 / original | 15 | 12324 | 745.21 / 1106.48 |
| PackedStorage40 / original | 20 | 17301 | 1141.25 / 1320.06 |

### Full five-view support (different targets)

The two contexts have different full-five reference surfaces. These distances describe each input window and cannot establish same-target improvement.

| Method | Original full five | Changed full five |
| --- | ---: | ---: |
| Full40 | 493.51 / 403.82 | 86.18 / 90.87 |
| PackedStorage40 | 974.88 / 803.04 | 107.92 / 108.98 |

Same-window Packed versus Full40 (primary errors, at most 5% higher allowed): original: False; connected: False.

## Seed 117

| Method | Original matched three | Changed matched three | Change % accuracy / completeness |
| --- | ---: | ---: | ---: |
| Full40 | 175.48 / 164.70 | 119.25 / 123.32 | -32.04 / -25.12 |
| PackedStorage40 | 209.30 / 204.85 | 90.59 / 89.54 | -56.72 / -56.29 |

| Method / context | Scene seconds | Cold seconds | Occupied seconds | Peak allocated GiB | Peak reserved GiB | Status / watchdog seconds |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Full40 / connected | 72.80 | 94.28 | 108.17 | 7.501 | 8.254 | completed / 600 |
| Full40 / original | 67.61 | 87.29 | 100.59 | 7.501 | 8.273 | completed / 600 |
| PackedStorage40 / connected | 68.46 | 89.36 | 102.44 | 5.846 | 6.871 | completed / 600 |
| PackedStorage40 / original | 64.14 | 84.10 | 96.22 | 5.846 | 6.871 | completed / 600 |

### Retained-frame contributions

Each frame is measured against the common three-frame union under the single joint alignment; these are not separately aligned frame scores.

| Method / context | Frame | Pixels | Accuracy / completeness mm |
| --- | ---: | ---: | ---: |
| Full40 / connected | 0 | 21108 | 82.96 / 78.91 |
| Full40 / connected | 15 | 12324 | 138.47 / 146.44 |
| Full40 / connected | 20 | 17301 | 149.85 / 161.04 |
| Full40 / original | 0 | 21108 | 166.30 / 157.33 |
| Full40 / original | 15 | 12324 | 207.46 / 170.39 |
| Full40 / original | 20 | 17301 | 163.91 / 169.63 |
| PackedStorage40 / connected | 0 | 21108 | 50.87 / 48.39 |
| PackedStorage40 / connected | 15 | 12324 | 103.73 / 103.09 |
| PackedStorage40 / connected | 20 | 17301 | 129.70 / 130.08 |
| PackedStorage40 / original | 0 | 21108 | 170.01 / 157.12 |
| PackedStorage40 / original | 15 | 12324 | 259.13 / 264.20 |
| PackedStorage40 / original | 20 | 17301 | 221.75 / 220.79 |

### Full five-view support (different targets)

The two contexts have different full-five reference surfaces. These distances describe each input window and cannot establish same-target improvement.

| Method | Original full five | Changed full five |
| --- | ---: | ---: |
| Full40 | 159.53 / 135.84 | 168.05 / 154.56 |
| PackedStorage40 | 181.12 / 156.98 | 103.31 / 101.46 |

Same-window Packed versus Full40 (primary errors, at most 5% higher allowed): original: False; connected: True.

## Registered two-seed criterion

- Full40: both primary errors lower at both seeds = **True** (2 matched seeds).
- PackedStorage40: both primary errors lower at both seeds = **True** (2 matched seeds).

Source identities and percentage arithmetic checked; retained-frame pixel-weighted contributions reproduce the primary means. Original full-five rescoring meets 0.0001 mm tolerance; source permutations match across windows. Native and shared-starting-scale secondary endpoints remain in the linked JSON receipts. This single-site change also alters viewpoint, baseline, texture and sequence span; neither connectivity alone nor generalization is established. Rental compute recorded: $0.
