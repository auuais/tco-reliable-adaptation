# Forty-update seed audit across 9 released room/seed pairs

Ground truth and matched frozen VGGT comparisons were available for 14 of 18 scheduled arms. The signed JSON records every 40-value loss trace, per-view exposure and directional surface errors in millimetres. [Source records and training traces](seed_09.json) · [All camera-matched frozen comparisons](../frozen/baselines_09.md)

## Which frames supplied the training signal?

Each update draws one source view. The other four positions remain available to the renderer. Group A covers the first three input positions, group B covers the last two. For a uniform source draw the expected split is 24 and 16 across forty updates. Courtyard and Electro use frame groups 0/5/10 and 15/20. The indoor group labels refer only to input order.

| Seed | Runs with identical full permutation sequence | Source counts at positions 0–4 | Group A counts in consecutive ten-update windows | Group B counts in the same windows |
|---:|---:|---|---|---|
| 17 | 8 | 10, 10, 6, 6, 8 | 6, 7, 6, 7 | 4, 3, 4, 3 |
| 117 | 6 | 10, 9, 8, 7, 6 | 6, 7, 7, 7 | 4, 3, 3, 3 |

## Does a lower training loss predict the final geometry?

Accuracy / completeness are mean directional surface errors. Supplied-final and supplied-starting use exactly the same supplied camera poses and intrinsics with the indicated depth scale. Native uses predicted camera geometry. Differences against frozen VGGT compare matching readouts. Lower is better for both errors.

| Room | Seed | Method | Loss, first / last ten | Predicted cameras (mm) | Supplied, final (mm) | Supplied, starting (mm) | Final vs frozen (%) |
|---|---:|---|---|---|---|---|---|
| chess/seq-03 | 17 | Full40 | timeout | — | — | — | — |
| chess/seq-03 | 17 | PackedStorage40 | 0.1178 / 0.0627 | 17.81 / 21.72 | 17.93 / 22.28 | 21.91 / 22.43 | 1.52 / 6.54 |
| chess/seq-03 | 117 | Full40 | timeout | — | — | — | — |
| chess/seq-03 | 117 | PackedStorage40 | 0.1244 / 0.0647 | 16.22 / 19.57 | 16.05 / 19.79 | 16.18 / 19.75 | -9.16 / -5.37 |
| fire/seq-03 | 17 | Full40 | 0.0684 / 0.0421 | 15.35 / 18.57 | 15.98 / 16.59 | 14.76 / 15.91 | 1.47 / -3.72 |
| fire/seq-03 | 17 | PackedStorage40 | 0.0811 / 0.0364 | 15.45 / 19.01 | 15.23 / 16.69 | 15.40 / 16.80 | -3.28 / -3.17 |
| office/seq-02 | 17 | Full40 | timeout | — | — | — | — |
| office/seq-02 | 17 | PackedStorage40 | 0.2799 / 0.0555 | 19.44 / 24.90 | 17.76 / 22.07 | 25.55 / 27.47 | -53.80 / -35.33 |
| office/seq-02 | 117 | Full40 | timeout | — | — | — | — |
| office/seq-02 | 117 | PackedStorage40 | 0.2954 / 0.0616 | 19.99 / 25.01 | 18.49 / 21.86 | 27.06 / 28.09 | -51.89 / -35.93 |
| courtyard | 17 | Full40 | 0.9083 / 0.2393 | 543.72 / 497.18 | 493.51 / 403.82 | 479.67 / 393.19 | 44.82 / 33.66 |
| courtyard | 17 | PackedStorage40 | 0.9201 / 0.1866 | 901.41 / 665.19 | 974.88 / 803.04 | 892.93 / 743.92 | 186.08 / 165.80 |
| courtyard | 117 | Full40 | 0.9083 / 0.3076 | 394.71 / 391.34 | 159.53 / 135.84 | 137.23 / 118.90 | -53.18 / -55.04 |
| courtyard | 117 | PackedStorage40 | 0.9132 / 0.2661 | 390.65 / 363.49 | 181.12 / 156.98 | 164.58 / 150.29 | -46.85 / -48.04 |
| electro | 17 | Full40 | 0.8293 / 0.0806 | 47.02 / 45.85 | 45.41 / 43.96 | 141.61 / 109.84 | -58.95 / -53.76 |
| electro | 17 | PackedStorage40 | 0.8064 / 0.0936 | 43.07 / 42.80 | 41.72 / 40.05 | 145.52 / 114.66 | -62.28 / -57.88 |
| electro | 117 | Full40 | 0.8294 / 0.0714 | 50.83 / 50.56 | 45.47 / 44.48 | 137.01 / 105.77 | -58.89 / -53.21 |
| electro | 117 | PackedStorage40 | 0.7926 / 0.0796 | 49.38 / 48.63 | 47.66 / 46.59 | 127.44 / 98.09 | -56.90 / -51.00 |

## What changes within the same room and method?

Each difference is the later seed minus the earlier one. The source-adjusted loss gives equal weight to each source view drawn at least once in the last ten updates of both seeds. It removes the difference in the frequency of those source views but retains differences in target order, prior updates and model state.

| Room | Method | Seeds | Change in last-ten loss | Source-adjusted loss change | Common source views | Change in supplied errors (mm) |
|---|---|---|---:|---:|---:|---|
| chess/seq-03 | PackedStorage40 | 17 → 117 | +0.0020 | +0.0012 | 5/5 | -1.89 / -2.49 |
| courtyard | Full40 | 17 → 117 | +0.0683 | +0.0608 | 5/5 | -333.98 / -267.98 |
| courtyard | PackedStorage40 | 17 → 117 | +0.0795 | +0.0675 | 5/5 | -793.76 / -646.06 |
| electro | Full40 | 17 → 117 | -0.0092 | -0.0074 | 5/5 | 0.07 / 0.52 |
| electro | PackedStorage40 | 17 → 117 | -0.0140 | -0.0173 | 5/5 | 5.95 / 6.54 |
| office/seq-02 | PackedStorage40 | 17 → 117 | +0.0061 | +0.0065 | 5/5 | 0.73 / -0.21 |

## How separable were the failures?

A check uses only the training loss or view counts to rank runs. Each number is the fraction of worse-vs-better pairs in which the feature ranks the worse outcome higher, counting ties halfway. Values of 0.5 give chance ranking, 1.0 gives perfect in-sample ranking, and values close to 0 indicate reversed ranking. Reversing the rule gives one minus the displayed number. Identical observations from the same seed or scene are dependent. This post hoc screen cannot estimate deployment performance.

| Error outcome, supplied final | Positive / evaluated | Last-ten mean loss | Last/first loss ratio | Group B all 40 | Group B first 10 | Group B last 10 |
|---|---:|---:|---:|---:|---:|---:|
| Either error >5% above frozen | 3 / 14 | 0.667 | 0.636 | 0.773 | 0.500 | 0.500 |
| Both errors >50% above frozen | 1 / 14 | 0.769 | 0.385 | 0.731 | 0.500 | 0.500 |
| Packed either error >5% above matched ordinary | 2 / 5 | 1.000 | 0.667 | 0.417 | 0.500 | 0.500 |

Courtyard packed seed 17 ended with **lower** last-ten loss (0.1866) than seed 117 (0.2661), but supplied-final errors were 974.88 / 803.04 mm versus 181.12 / 156.98 mm. The final ten updates used the last two views exactly 3 and 3 times. Electro used the same complete seed-17 permutation order and its packed errors changed by -62.28 / -57.88% against its own frozen surface. The order or aggregate count alone does not identify a general failure.

All rooms used the registered frozen checkpoint. The original predicted-camera scale, input and reference match across released seeds within a room. The clean production runs did not record a hash of each initial LoRA parameter or the full initial predicted camera matrices. Each seed controls both the random LoRA-A initialization and renderer permutation. These records establish an association with seed. Isolating the mechanism requires holding the adapter initialization fixed while changing only source order, then reversing that experiment.
