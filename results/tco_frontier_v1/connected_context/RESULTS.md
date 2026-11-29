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

Only one seed is released: this is a pilot, and the two-seed criterion remains pending.

Source identities and percentage arithmetic checked; retained-frame pixel-weighted contributions reproduce the primary means. Original full-five rescoring meets 0.0001 mm tolerance; source permutations match across windows. Native and shared-starting-scale secondary endpoints remain in the linked JSON receipts. This single-site change also alters viewpoint, baseline, texture and sequence span; neither connectivity alone nor generalization is established. Rental compute recorded: $0.
