# A40 and RTX 3080 on the official 7-Scenes recordings

The RTX 3080 cohort uses the earliest same-pass scored pair for each recording. The A40 comparison repeats that exact recording list at each update budget. The separate A40 full-roster rows show paired results from the 18 official recordings. Both A40 groups use the earliest same-pass scored pair.

The public score receipts were checked against their ledger hashes and the shared input audit. For available cross-device matches, both arms agree on RGB/camera packet and ground-truth hashes, ordered frames, seed, initial LoRA weights, RNG receipt and every update’s view permutation. The runs share the same geometry evaluator. Host and allocator conditions differ, including the RTX 3080 memory cap and occupied-time limit. The comparisons describe the two deployments.

Distances weight each recording equally. Values appear in TCO → PackedStorage order. Percentages show the PackedStorage change relative to TCO.

| Updates | Deployment and roster | Pairs | Accuracy, mm | Completeness, mm | Normal consistency | Both errors within +5% |
|---:|---|---:|---:|---:|---:|---:|
| 10 | RTX 3080 matched subset | 12/12 | 25.07 → 26.64 (+6.25%) | 31.98 → 33.34 (+4.25%) | 0.7660 → 0.7648 | 8/12 |
| 10 | A40 matched subset | 12/12 | 26.08 → 29.72 (+13.99%) | 32.52 → 36.71 (+12.91%) | 0.7625 → 0.7593 | 9/12 |
| 10 | A40 full roster | 18/18 | 29.51 → 37.33 (+26.52%) | 36.76 → 51.69 (+40.63%) | 0.7578 → 0.7460 | 11/18 |
| 40 | RTX 3080 matched subset | 4/4 | 27.80 → 23.80 (-14.40%) | 36.89 → 34.10 (-7.56%) | 0.7842 → 0.7929 | 4/4 |
| 40 | A40 matched subset | 4/4 | 26.28 → 29.16 (+10.97%) | 54.93 → 43.76 (-20.34%) | 0.7912 → 0.7837 | 1/4 |
| 40 | A40 full roster | 18/18 | 22.31 → 22.52 (+0.93%) | 32.18 → 29.24 (-9.13%) | 0.7847 → 0.7860 | 10/18 |

Warm speedup is the geometric mean of each pair’s TCO time divided by its PackedStorage time. Allocated memory saving uses the geometric mean of the PackedStorage/TCO peak allocation ratios.

| Updates | Deployment and roster | Warm s | Warm speedup | Peak allocated, MiB | Peak reserved, MiB | Allocated saving |
|---:|---|---:|---:|---:|---:|---:|
| 10 | RTX 3080 matched subset | 55.09 → 22.00 | 2.02× | 7823.3 → 6156.3 | 8516.7 → 7146.0 | 21.23% |
| 10 | A40 matched subset | 18.33 → 14.14 | 1.30× | 7823.3 → 6156.3 | 8607.0 → 7149.3 | 21.23% |
| 10 | A40 full roster | 18.43 → 14.29 | 1.29× | 7889.4 → 6191.3 | 8687.1 → 7214.4 | 21.47% |
| 40 | RTX 3080 matched subset | 65.93 → 59.88 | 1.10× | 7426.5 → 5946.5 | 8228.5 → 6732.0 | 19.78% |
| 40 | A40 matched subset | 44.47 → 40.51 | 1.10× | 7426.5 → 5946.5 | 8234.0 → 6727.0 | 19.78% |
| 40 | A40 full roster | 50.58 → 46.44 | 1.09× | 7889.4 → 6191.3 | 8731.1 → 7233.3 | 21.47% |

## Recording coverage

- **10 updates, matched recordings.** chess/seq-03, chess/seq-05, fire/seq-03, fire/seq-04, office/seq-02, pumpkin/seq-01, pumpkin/seq-07, redkitchen/seq-03, redkitchen/seq-04, redkitchen/seq-12, stairs/seq-01, stairs/seq-04.
- **10 updates, first-pass A40 cases.** 36 completed. The paired results include 0 recovered A40 pairs and 1 recovered RTX 3080 pairs.
- **40 updates, matched recordings.** heads/seq-01, office/seq-02, stairs/seq-01, stairs/seq-04.
- **40 updates, first-pass A40 cases.** 36 completed. The paired results include 0 recovered A40 pairs and 2 recovered RTX 3080 pairs.

## Source ledgers

[RTX 3080 measurements](../tco_official_7scenes_v1/measurements.json) · [A40 measurements](measurements.json) · [Shared input audit](../tco_official_7scenes_v1/input_audit.json)
