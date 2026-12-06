# PackedStorage and TCO on the official 7-Scenes recordings

One NVIDIA A40 completed all 72 primary runs on their first scientific attempt. The study covers 18 recordings in seven rooms, with five views in 16 recordings and three views in both Stairs recordings. Each recording has equal weight. TCO and PackedStorage started from the same checkpoint, seed, LoRA initialization and view order. The authors’ evaluator measured both directions of point-cloud distance against ground truth. [Frame and packet manifest](model_packets.json) · [Execution and software pins](execution.json) · [Evaluator parity](evaluator_parity.json)

| Updates | Method | Warm time (s) | Cold time (s) | Peak allocated (MiB) | Accuracy error (mm) | Completeness error (mm) |
|---:|---|---:|---:|---:|---:|---:|
| 10 | TCO | 18.43 | 27.55 | 7,889 | 29.51 | 36.76 |
| 10 | PackedStorage | 14.29 | 23.25 | 6,191 | 37.33 | 51.69 |
| 40 | TCO | 50.58 | 59.42 | 7,889 | 22.31 | 32.18 |
| 40 | PackedStorage | 46.44 | 55.23 | 6,191 | 22.52 | 29.24 |

At 40 updates, PackedStorage used **21.47% less peak allocated memory**, ran **1.09× as fast**, and changed accuracy and completeness error by **+0.93% and −9.13%**. Both benchmark means met the 5% limit. Ten of 18 individual recordings met both limits. At ten updates the speed gain grew to **1.29×** and the memory saving stayed at **21.47%**, while the two mean errors rose **26.52% and 40.63%**. Eleven of 18 recordings met both limits. Warm time includes packing and placement. Cold time also includes reading the checkpoint. Speed and memory ratios are geometric means of within-recording comparisons. [All recording scores, timeouts and strict controls](benchmark.md)

On the 12 ten-update recordings that the 3080 completed for both methods, warm speedup fell from 2.02× on the 3080 to 1.30× on the A40. Allocated memory saving was 21.23% on each device for those same recordings. GPU model, driver and memory headroom varied together. [Matched hardware comparison](hardware_comparison.md)

Both primary arms used the shared intermediate-tensor retention policy from the local study. Strict upstream TCO40 changed Office seq-07 completeness by only 0.05 mm, but Stairs seq-01 completeness fell from 139.77 to 70.25 mm. As a sensitivity check, replacing just these two TCO40 baseline results with their strict controls changes the full-panel differences to **+3.85% accuracy and +3.26% completeness**. That still meets the two 5% limits while reversing the sign of the completeness result. The other 16 recordings use the shared policy in this sensitivity calculation. The main comparison used one optimizer seed. [Per-recording and strict-control sensitivity](sensitivity.md) · [Registered cloud protocol](../../docs/TCO_OFFICIAL_7SCENES_RUNPOD_PLAN.md) · [Ten-update quality investigation](../tco_official_7scenes_a40_diagnostic_v1/diagnostic.md)

The rental also covered the strict controls, component tests and same-seed repeats, for 116 completed scientific runs. The rounded account balance fell by $0.90. The quoted GPU and disk charges give a conservative upper bound of $0.92 through the verified stop, within the $3 cap. The stopped pod had no persistent volume. [Rental and archive verification](rental.json) · [Camera and gradient findings](../tco_official_7scenes_a40_diagnostic_v1/README.md)
