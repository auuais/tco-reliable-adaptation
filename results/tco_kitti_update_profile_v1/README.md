# KITTI TCO update profile

Verified **36/36** registered runs. 36 completed.

This diagnostic crosses three frozen five-view KITTI windows with 10, 20 and 40 consecutive Adam updates, standard TCO and PackedStorage, and clean and traced execution. Completed receipts were checked against registered input and file hashes, seed, actual optimizer update count and scope, native camera and cache contracts, and arm-specific implementation evidence. Captured source-view permutations agree within window across arms, modes and corresponding horizon prefixes.

Values below are window medians [min, max] unless indicated. Each window contributes one summary per condition. The three windows are a local diagnostic sample and the horizons share trajectory prefixes. The ranges describe observed variation within these three windows.

The first three registered KITTI windows each contain five frames at a shared 154 × 518 raster and use seed 7.

- Window 1 uses drive `2011_09_26_drive_0061`, frames 524–528.
- Window 2 uses drive `2011_09_30_drive_0016`, frames 103–107.
- Window 3 uses drive `2011_09_26_drive_0028`, frames 266–270.

**Backward was the largest measured stream phase in 18/18 traced runs.** It led in 17/18 runs after omitting the checkpoint-instrumented update and in 18/18 after also omitting the first and final updates.
Backward accounts for **56.6–62.6%** of the steady named stream intervals across these traces.
With update 3 omitted and the final update retained, NativeTCO10 on drive `2011_09_26_drive_0028` has a 4.64 s final optimizer stream interval and a 10 ms host optimizer scope. The clock comparison below separates that interval.

Across clean pairs, PackedStorage's warm time changed **-21.2% at 10, -14.7% at 20, -7.7% at 40 updates** and peak allocated memory changed **-17.7% at 10, -17.7% at 20, -17.7% at 40 updates**.

## Clean runtime and memory

Warm and cold are the native receipt clocks. Loop host time is the scope recorded by the update profiler. Checkpoint, placement and loop clocks have their own boundaries. Peak allocated and reserved are PyTorch allocator bytes. CUDA free at start and NVML free before launch are device-wide snapshots on the physical 10 GiB RTX 3080. Allocator retries and OOMs are counts per process.

| Updates | Deployment | n | Warm s | Cold s | Checkpoint s | Placement s | Loop host s | Peak alloc GiB | Peak reserved GiB | NVML free before launch GiB | CUDA free at start GiB | Retries | OOMs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 3 | 18.85 [17.79, 19.01] | 38.94 [38.28, 39.51] | 20.50 [19.92, 20.65] | 1.68 [1.37, 1.81] | 10.73 [10.60, 11.18] | 6.37 [6.37, 6.37] | 6.50 [6.50, 6.50] | 8.45 [8.44, 8.45] | 8.79 [8.79, 8.79] | 0 [0, 0] | 0 [0, 0] |
| 10 | PackedStorage10 | 3 | 15.30 [13.34, 15.30] | 35.65 [33.52, 35.92] | 20.35 [20.18, 20.62] | 1.65 [1.40, 1.68] | 11.68 [10.45, 12.30] | 5.25 [5.25, 5.25] | 5.37 [5.37, 5.39] | 8.45 [8.44, 8.45] | 8.79 [8.79, 8.79] | 0 [0, 0] | 0 [0, 0] |
| 20 | NativeTCO20 | 3 | 27.73 [27.41, 27.95] | 48.57 [47.74, 48.71] | 20.76 [20.33, 20.85] | 1.74 [1.67, 2.37] | 19.83 [19.68, 20.04] | 6.37 [6.37, 6.37] | 6.50 [6.50, 6.50] | 8.44 [8.44, 8.46] | 8.79 [8.79, 8.79] | 0 [0, 0] | 0 [0, 0] |
| 20 | PackedStorage20 | 3 | 23.53 [23.47, 23.87] | 44.01 [43.65, 44.20] | 20.34 [20.12, 20.54] | 2.38 [1.72, 2.54] | 19.83 [19.37, 20.13] | 5.25 [5.25, 5.25] | 5.39 [5.37, 5.39] | 8.45 [8.44, 8.45] | 8.79 [8.79, 8.79] | 0 [0, 0] | 0 [0, 0] |
| 40 | NativeTCO40 | 3 | 46.29 [44.72, 46.38] | 66.70 [64.87, 66.80] | 20.32 [20.15, 20.51] | 1.89 [1.63, 2.27] | 37.07 [36.69, 37.84] | 6.37 [6.37, 6.37] | 6.52 [6.50, 6.56] | 8.45 [8.44, 8.45] | 8.79 [8.79, 8.79] | 0 [0, 0] | 0 [0, 0] |
| 40 | PackedStorage40 | 3 | 41.43 [40.78, 44.76] | 61.71 [61.24, 64.91] | 20.28 [20.15, 20.46] | 1.65 [1.46, 1.66] | 38.43 [37.93, 40.56] | 5.25 [5.25, 5.25] | 5.39 [5.39, 5.39] | 8.45 [8.44, 8.45] | 8.79 [8.79, 8.79] | 0 [0, 0] | 0 [0, 0] |

| Updates | Clean pairs | Packed warm | Packed loop host | Packed peak alloc | Packed occupied |
| --- | --- | --- | --- | --- | --- |
| 10 | 3 | -21.2% | +5.7% | -17.7% | -8.6% |
| 20 | 3 | -14.7% | -0.4% | -17.7% | -6.0% |
| 40 | 3 | -7.7% | +4.7% | -17.7% | -4.6% |

Paired percentages use the geometric mean of PackedStorage divided by standard TCO at the same horizon. Occupied time runs from before container creation through removal. Warm time starts with the model checkpoint loaded in host memory and ends at the native primary readout. Cold time also includes checkpoint load.

## Instrumentation perturbation

Paired percentages use trace divided by clean, matched on window, deployment and horizon. Cells show the paired geometric-mean change [min, max]. Warm and loop host perturbations retain run-to-run variation. Loss and exported-array checks are exact comparisons within each pairing.

| Updates | Deployment | Pairs | Warm change | Loop host change | Peak allocated change | Exact losses | Exact output arrays | Exact readout arrays |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 3 | -2.9% [-5.0%, -1.7%] | -4.9% [-8.7%, -1.8%] | +0.0% [+0.0%, +0.0%] | 0 | 0 | 0 |
| 10 | PackedStorage10 | 3 | -2.7% [-10.8%, +12.5%] | -4.7% [-15.9%, +10.7%] | +0.0% [+0.0%, +0.0%] | 0 | 0 | 0 |
| 20 | NativeTCO20 | 3 | +0.8% [-0.1%, +1.9%] | -0.4% [-2.9%, +0.9%] | +0.0% [+0.0%, +0.0%] | 0 | 0 | 0 |
| 20 | PackedStorage20 | 3 | -3.0% [-5.9%, -1.2%] | +0.3% [-2.5%, +4.9%] | +0.0% [+0.0%, +0.0%] | 0 | 0 | 0 |
| 40 | NativeTCO40 | 3 | -1.2% [-3.5%, +0.2%] | +2.3% [+0.4%, +4.2%] | +0.0% [+0.0%, +0.0%] | 0 | 0 | 0 |
| 40 | PackedStorage40 | 3 | -2.7% [-8.8%, +1.3%] | -2.8% [-5.9%, -0.7%] | +0.0% [+0.0%, +0.0%] | 0 | 0 | 0 |

## Loss and readout repeatability

These CPU comparisons use the saved numerical arrays in their native units. Each metric is the per-pair RMS difference. Archive comparisons use an earlier clean run at the same registered input and method. The comparisons capture same-setting run-to-run drift. The profiling design has one fresh run per mode and leaves instrumentation effects confounded with run-to-run variation. [Numerical evidence](trace_clean_readout_deltas.json)

| Updates | Deployment | Clean–trace n | Loss RMS | Depth RMS | Supplied canonical RMS | Archive clean–fresh clean n | Archive loss RMS | Archive depth RMS | Archive supplied canonical RMS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 3 | 0.00294 [0.00275, 0.00686] | 0.01021 [0.00424, 0.01469] | 0.12039 [0.10817, 0.48422] | 3 | 0.00932 [0.00193, 0.02088] | 0.00673 [0.00502, 0.01808] | 0.11012 [0.04331, 0.68109] |
| 10 | PackedStorage10 | 3 | 0.01649 [0.00273, 0.02178] | 0.01473 [0.01057, 0.05459] | 0.41034 [0.11344, 1.34761] | 3 | 0.02215 [0.00323, 0.02672] | 0.01382 [0.00779, 0.05889] | 0.38455 [0.15099, 1.30209] |
| 20 | NativeTCO20 | 3 | 0.00860 [0.00360, 0.01441] | 0.04637 [0.00946, 0.04935] | 0.56671 [0.11034, 2.22998] | 0 | — | — | — |
| 20 | PackedStorage20 | 3 | 0.00585 [0.00489, 0.00608] | 0.02099 [0.00548, 0.05294] | 0.33738 [0.06785, 0.36629] | 0 | — | — | — |
| 40 | NativeTCO40 | 3 | 0.00781 [0.00436, 0.00896] | 0.06255 [0.05530, 0.10487] | 1.66541 [1.33380, 2.40143] | 3 | 0.00654 [0.00438, 0.00716] | 0.06320 [0.03766, 0.07591] | 1.71616 [1.21593, 1.76413] |
| 40 | PackedStorage40 | 3 | 0.00666 [0.00595, 0.01189] | 0.03280 [0.00881, 0.03707] | 0.50971 [0.16974, 1.39782] | 3 | 0.00645 [0.00637, 0.00657] | 0.05368 [0.04553, 0.05503] | 0.78884 [0.59731, 1.08329] |

## Per-update stage ranking

Each stage cell is the total traced CUDA stream time for that phase divided by the completed updates, in milliseconds per update. Host wall scopes use a separate clock. The measured loop also includes gaps between named scopes, so the coverage column reports the sum of exclusive stage times as a share of the CUDA loop interval.

| Updates | Deployment | n | Transformer | Heads | Rendering/loss | Backward | Optimizer | Other | Leading phase by median | Window leads | Stage coverage % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 3 | 301.5 [288.6, 325.4] | 54.5 [53.9, 57.6] | 125.5 [125.4, 130.8] | 512.1 [487.9, 565.9] | 371.2 [358.5, 476.0] | 6.6 [6.4, 7.3] | Backward | Backward 3 | 100.0 [100.0, 100.0] |
| 10 | PackedStorage10 | 3 | 310.3 [291.8, 342.5] | 64.0 [62.1, 65.4] | 129.8 [122.7, 130.4] | 558.7 [527.3, 597.1] | 14.9 [13.2, 24.5] | 7.5 [6.7, 8.3] | Backward | Backward 3 | 100.0 [100.0, 100.0] |
| 20 | NativeTCO20 | 3 | 315.0 [312.1, 316.0] | 51.2 [50.8, 51.5] | 74.0 [73.9, 74.3] | 532.4 [515.8, 544.5] | 237.1 [185.0, 275.9] | 7.4 [6.8, 8.0] | Backward | Backward 3 | 100.0 [100.0, 100.0] |
| 20 | PackedStorage20 | 3 | 300.9 [289.2, 317.4] | 53.6 [53.6, 54.0] | 70.9 [69.5, 76.0] | 549.6 [520.5, 561.4] | 11.7 [10.6, 16.0] | 7.2 [7.0, 7.4] | Backward | Backward 3 | 100.0 [100.0, 100.0] |
| 40 | NativeTCO40 | 3 | 306.2 [296.3, 316.3] | 47.5 [47.3, 49.4] | 45.6 [45.3, 74.1] | 522.4 [520.8, 530.4] | 99.2 [97.0, 118.8] | 8.3 [7.8, 9.2] | Backward | Backward 3 | 100.0 [100.0, 100.0] |
| 40 | PackedStorage40 | 3 | 301.3 [296.9, 307.0] | 52.1 [51.3, 53.2] | 43.9 [43.0, 44.5] | 531.7 [521.4, 541.2] | 10.0 [9.4, 10.1] | 7.4 [7.3, 8.1] | Backward | Backward 3 | 100.0 [100.0, 100.0] |

CUDA event elapsed time measures intervals on the recorded stream and can include stream idle while the host submits work. The loop host bracket includes native scalar synchronization and can end before the last queued optimizer work retires. Transformer is the checkpointed aggregator. Heads includes camera and depth prediction, camera conversion and depth unprojection. Rendering/loss covers the native objective. Optimizer includes zeroing, clipping and Adam. Other includes scalar logging and bookkeeping.

## Steady-update stage timing

Steady estimates exclude the first and final updates. Each cell first averages per-update stream time within a run, then summarizes the windows. The final column also omits update 3 to check sensitivity to checkpoint instrumentation.

| Updates | Deployment | Transformer | Heads | Rendering/loss | Backward | Optimizer | Other | Total stream ms/update | Total host-scope ms/update | Stream ms/update without update 3 | Backward median update ms without update 3 | Backward leads without update 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 275.6 [248.9, 290.2] | 42.8 [41.0, 43.6] | 15.5 [15.1, 16.6] | 516.1 [451.4, 578.6] | 7.7 [7.6, 11.3] | 7.0 [6.6, 7.5] | 884.6 [770.5, 928.0] | 884.7 [770.6, 928.2] | 902.9 [771.5, 945.0] | 459.6 [449.1, 462.1] | 3/3 |
| 10 | PackedStorage10 | 277.3 [254.1, 296.2] | 46.6 [44.2, 49.3] | 16.0 [14.9, 16.7] | 486.0 [468.6, 560.9] | 7.6 [7.3, 10.4] | 6.9 [6.5, 7.9] | 822.6 [813.3, 941.4] | 822.8 [813.4, 941.5] | 825.6 [816.7, 963.6] | 470.6 [464.6, 477.8] | 3/3 |
| 20 | NativeTCO20 | 307.4 [275.3, 314.0] | 46.0 [41.6, 46.5] | 18.5 [15.8, 18.9] | 528.3 [507.7, 546.9] | 7.6 [7.4, 8.8] | 7.6 [6.8, 8.3] | 923.2 [854.6, 935.5] | 923.3 [854.7, 935.7] | 924.6 [859.5, 941.2] | 462.7 [459.1, 470.6] | 3/3 |
| 20 | PackedStorage20 | 296.9 [282.7, 312.7] | 46.4 [46.3, 47.1] | 16.0 [15.4, 16.5] | 520.6 [519.0, 552.7] | 8.2 [8.1, 9.3] | 7.4 [7.2, 7.5] | 912.8 [894.0, 913.1] | 912.9 [894.1, 913.3] | 914.7 [897.0, 920.9] | 477.4 [476.9, 480.5] | 3/3 |
| 40 | NativeTCO40 | 294.6 [286.4, 307.4] | 44.5 [41.9, 46.7] | 17.4 [16.8, 17.9] | 522.4 [515.2, 530.8] | 7.8 [7.7, 8.2] | 8.4 [7.9, 9.4] | 907.2 [876.5, 907.8] | 907.3 [876.6, 907.9] | 911.3 [878.7, 911.8] | 462.1 [460.6, 472.0] | 3/3 |
| 40 | PackedStorage40 | 293.6 [289.0, 300.7] | 48.6 [47.0, 49.7] | 17.5 [16.2, 17.8] | 531.4 [521.8, 538.3] | 8.7 [8.1, 8.9] | 7.4 [7.4, 8.2] | 910.7 [893.9, 915.7] | 910.8 [894.0, 915.8] | 896.7 [896.5, 913.5] | 470.0 [468.8, 482.6] | 3/3 |

## Sustained cost across the update trajectory

These traced CUDA measurements sum the named update scopes. Update 1 is kept separate because it can include initial allocations. Updates 2–5 omit update 3's separately instrumented checkpoint sample. The last five interior updates come from each run's own trajectory and omit the final recorded interval.

| Updates | Deployment | Update 1 ms | Updates 2–5 ms/update | Last 5 interior ms/update | Backward share of last 5 interior % |
| --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 2338.8 [2330.6, 3046.9] | 782.9 [767.8, 1135.6] | 952.4 [774.9, 1010.0] | 58.4 [58.0, 63.5] |
| 10 | PackedStorage10 | 2988.5 [2538.1, 3174.2] | 805.4 [793.4, 878.2] | 815.7 [787.7, 1037.7] | 60.1 [58.7, 60.2] |
| 20 | NativeTCO20 | 2478.0 [2341.5, 3126.3] | 790.2 [768.9, 1217.0] | 830.1 [796.7, 1091.6] | 59.2 [57.3, 60.8] |
| 20 | PackedStorage20 | 2375.4 [2359.3, 3431.9] | 987.2 [934.1, 1113.8] | 820.1 [789.2, 972.5] | 58.7 [58.0, 58.9] |
| 40 | NativeTCO40 | 2390.7 [2327.0, 3959.3] | 841.7 [790.7, 1221.3] | 963.3 [783.6, 1050.3] | 58.9 [55.0, 64.7] |
| 40 | PackedStorage40 | 2368.7 [2351.6, 2403.9] | 819.7 [818.4, 840.5] | 816.7 [805.5, 973.5] | 60.1 [59.0, 62.1] |

## Final optimizer interval and clock sensitivity

The optimizer scope ends at the final event recorded before parameter restoration. A long event interval with a short host optimizer scope can include waiting for submitted work or delayed event execution. Event duration alone cannot isolate Adam or prove why that interval is long.

| Updates | Deployment | Optimizer stream ms/update, interior | Optimizer stream ms, final | Optimizer host ms, final | Full loop stream minus host s | Restore host s |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 7.7 [7.6, 11.3] | 3558.8 [3461.4, 4640.6] | 9.1 [9.0, 10.1] | 3.55 [3.45, 4.63] | 3.55 [3.45, 4.63] |
| 10 | PackedStorage10 | 7.6 [7.3, 10.4] | 8.6 [7.6, 12.6] | 9.9 [8.9, 14.6] | -0.00 [-0.00, -0.00] | 0.00 [0.00, 0.00] |
| 20 | NativeTCO20 | 7.6 [7.4, 8.8] | 4543.6 [3484.1, 5326.6] | 9.4 [9.4, 14.9] | 4.53 [3.47, 5.31] | 4.54 [3.48, 5.31] |
| 20 | PackedStorage20 | 8.2 [8.1, 9.3] | 8.1 [7.7, 9.5] | 10.6 [9.3, 11.1] | -0.00 [-0.00, -0.00] | 0.00 [0.00, 0.00] |
| 40 | NativeTCO40 | 7.8 [7.7, 8.2] | 3619.2 [3525.9, 4381.8] | 10.0 [9.3, 11.7] | 3.61 [3.51, 4.37] | 3.61 [3.52, 4.38] |
| 40 | PackedStorage40 | 8.7 [8.1, 8.9] | 9.1 [8.7, 9.3] | 10.6 [10.0, 11.6] | -0.00 [-0.00, -0.00] | 0.00 [0.00, 0.00] |

## Fixed timing outside the sustained update stages

Fixed clocks are host seconds. They are shown by measured scope and may overlap native receipt clocks. Parameter restore includes restoring the previous training flags and disabling LoRA gradients. Artifact export runs through preparation of the native receipt.

| Updates | Deployment | n | artifact export and receipt preparation | checkpoint load | diagnostic | final model forward host | model initial setup | parameter restore | placement | primary readout | supplied readout |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 3 | 1.10 [1.09, 1.75] | 20.50 [19.92, 20.65] | 0.00 [0.00, 0.02] | 0.50 [0.42, 0.75] | 1.36 [1.35, 2.55] | 3.56 [3.44, 4.27] | 1.68 [1.37, 1.81] | 0.01 [0.01, 0.01] | 0.03 [0.03, 0.07] |
| 10 | PackedStorage10 | 3 | 1.10 [1.08, 1.10] | 20.35 [20.18, 20.62] | 0.00 [0.00, 0.01] | 0.23 [0.22, 0.25] | 1.24 [1.07, 1.68] | 0.00 [0.00, 0.00] | 1.65 [1.40, 1.68] | 0.01 [0.01, 0.01] | 0.02 [0.02, 0.02] |
| 20 | NativeTCO20 | 3 | 1.11 [1.07, 1.13] | 20.76 [20.33, 20.85] | 0.00 [0.00, 0.01] | 0.42 [0.39, 0.48] | 1.37 [1.35, 2.17] | 3.62 [3.43, 4.43] | 1.74 [1.67, 2.37] | 0.01 [0.01, 0.01] | 0.03 [0.03, 0.03] |
| 20 | PackedStorage20 | 3 | 1.10 [1.07, 1.15] | 20.34 [20.12, 20.54] | 0.00 [0.00, 0.01] | 0.22 [0.21, 0.23] | 1.38 [1.37, 1.41] | 0.00 [0.00, 0.00] | 2.38 [1.72, 2.54] | 0.01 [0.01, 0.01] | 0.02 [0.02, 0.02] |
| 40 | NativeTCO40 | 3 | 1.08 [1.07, 1.10] | 20.32 [20.15, 20.51] | 0.00 [0.00, 0.00] | 0.47 [0.36, 0.49] | 1.47 [1.34, 2.67] | 4.54 [3.53, 5.05] | 1.89 [1.63, 2.27] | 0.01 [0.01, 0.01] | 0.03 [0.03, 0.03] |
| 40 | PackedStorage40 | 3 | 1.10 [1.10, 1.10] | 20.28 [20.15, 20.46] | 0.00 [0.00, 0.00] | 0.22 [0.22, 0.29] | 1.29 [0.95, 2.22] | 0.00 [0.00, 0.00] | 1.65 [1.46, 1.66] | 0.01 [0.01, 0.01] | 0.02 [0.02, 0.02] |

| Updates | Clean pairs | Warm seconds saved | Restore seconds saved | Loop host seconds saved |
| --- | --- | --- | --- | --- |
| 10 | 3 | 3.56 [2.49, 5.68] | 3.56 [3.44, 4.27] | -1.09 [-1.57, 0.74] |
| 20 | 3 | 3.88 [3.86, 4.48] | 3.62 [3.43, 4.43] | -0.09 [-0.15, 0.46] |
| 40 | 3 | 3.30 [1.53, 5.60] | 4.54 [3.53, 5.05] | -0.85 [-3.87, -0.59] |

## Checkpoint recompute within backward

Recompute is measured only at update 3 and nested within its backward stage. The event scopes also count inter-kernel idle and include additional event instrumentation on that update. Amdahl's formula uses the sampled update's named-stage total as the denominator. Halving recompute time assumes identical work, unchanged other timings and no added overhead. The resulting speedup applies to that sampled update.

Checkpoint recompute occupied **25.1–30.8%** of update 3's stream interval. Halving it would yield **1.14–1.18×** speedup for that update under those assumptions.

| Run updates | Deployment | Recompute calls | Frame ms | Global ms | Recompute ms | Share of backward % | Share of sampled update % | Sampled update speedup if recompute halves |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | NativeTCO10 | 48 [48, 48] | 113.2 [107.7, 124.0] | 117.2 [116.5, 124.4] | 229.6 [224.9, 248.4] | 50.6 [49.4, 50.9] | 30.3 [29.4, 30.7] | 1.179 [1.173, 1.181]× |
| 10 | PackedStorage10 | 48 [48, 48] | 119.0 [114.6, 119.7] | 114.4 [113.8, 122.2] | 232.9 [229.0, 241.9] | 50.2 [48.7, 50.5] | 29.6 [29.0, 30.2] | 1.174 [1.170, 1.178]× |
| 20 | NativeTCO20 | 48 [48, 48] | 126.4 [112.8, 130.2] | 124.0 [116.7, 128.6] | 250.4 [229.4, 258.8] | 50.7 [49.7, 50.9] | 29.7 [27.9, 30.8] | 1.175 [1.162, 1.182]× |
| 20 | PackedStorage20 | 48 [48, 48] | 121.8 [112.8, 122.2] | 120.2 [117.2, 121.6] | 242.0 [230.1, 243.7] | 49.4 [48.5, 51.4] | 28.8 [27.5, 29.7] | 1.168 [1.159, 1.174]× |
| 40 | NativeTCO40 | 48 [48, 48] | 109.8 [108.2, 117.2] | 115.5 [114.3, 117.5] | 225.3 [222.5, 234.7] | 50.5 [49.0, 50.5] | 29.6 [29.3, 29.7] | 1.174 [1.172, 1.174]× |
| 40 | PackedStorage40 | 48 [48, 48] | 117.2 [116.7, 202.7] | 120.0 [113.4, 203.1] | 237.2 [230.1, 405.8] | 49.0 [46.2, 50.1] | 28.9 [25.1, 29.3] | 1.169 [1.143, 1.172]× |

The sampled recomputation spans 24 frame blocks and 24 global blocks. This scope includes the operations replayed by activation checkpointing. The remaining backward interval includes gradient execution and any gaps, so it cannot isolate renderer, depth-head, or transformer backward kernels. An earlier, separate 40-update development study found mixed timing for selective whole-block retention at larger rasters. [Prior whole-block experiment](../tco_five_view_replay_cache_v1/README.md)

## Trial evidence

[Receipts and trace paths](rows.json) · [Portable registered design](registration.json) · [Frozen KITTI enrollment](../tco_six120_v1/public/registration.json) · [CPU reduction](../../scripts/report_tco_kitti_update_profile.py)

Run from the repository root to recompute this report from portable evidence. On the original host, add `--verify-local` to verify the exact pinned sources, model packets and original attempt receipts.

```powershell
python -X utf8 scripts/report_tco_kitti_update_profile.py --write
```
