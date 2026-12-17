# Which camera precision change improves ten-update TCO?

Registered on 18 December 2026 before the first fit. The independent Faro comparison found both substantial gains and substantial losses when the two camera arithmetic changes were combined. This local four-site experiment tests the two intermediate combinations as full reconstructions. The sites were deliberately selected after their earlier outcomes were known. They provide a mechanism test. [Preceding analysis](../results/tco_precision_site_diagnostics_v1/README.md) · [Machine-readable plan](../manifests/tco_precision_components_v1.json)

| Arm | Construction of the first-camera-relative target | Predicted pose decoding and pose loss |
| --- | --- | --- |
| Stock TCO10 | Original TCO computation | Original TCO computation |
| Target-only | Recenter the original camera packet in FP64, then narrow at the stock consumer boundary | Original TCO computation and casts |
| Pose decode/loss-only | Build the original stock target including its quantization, then widen that effective value | Decode the stored camera-head prediction and evaluate rotation and translation in FP32 |
| Full fix | Recenter in FP64, then store in FP32 | Decode and evaluate in FP32 |

Keep the original geodesic-angle rotation, normalized L1 translation and loss weights throughout. Use five images from each sealed ARKitScenes packet, the original furnished poses and intrinsics, rank-4 LoRA with alpha 16, ten Adam updates at 0.0003, the original raster of 392 × 518 and a local RTX 3080 allocator cap of 8.75 GiB. The independent Faro scans enter scoring only. The manifest pins the frames, checkpoint, frozen predictions and earlier controls through the archived packet and fit tables.

## Roster and execution

| Physical site | Recording | Why it was selected |
| --- | --- | --- |
| 467306 | 47333923 | The full fix improved both errors across seeds. |
| 466849 | 47331651 | The full fix worsened both errors across seeds. |
| 469021 | 45663149 | The direction of the depth change reversed at seed 42. |
| 470811 | 47331988 | Aligned accuracy improved while completeness deteriorated. |

Run both hybrids at seeds 7, 17 and 42 for every site, giving 24 new fits. Reuse all 24 historical primary stock/full fits on the same four sites and seeds. Run both controls once more at seed 7 on each site, giving eight new controls and **32 new fits**. The historical seed-7 repeats also remain available for a separate noise comparison. Match input hashes, adapter initialization and the actual view schedule within every site and seed. Alternate arm order across site and seed. Keep the number of completed Adam updates, initial state hashes, candidate and target values/dtypes at the recorded boundaries, signed total LoRA gradients, first Adam displacement, runtime and peak memory. Separate any post-hoc camera-branch diagnostic from clean model timing and identify the tensor whose gradient was measured.

Process fits sequentially on the local GPU, score completed predictions on CPU and preserve interrupted and timed-out attempts. Use the registered 210-second first window with identical-condition local recoveries at 1,800 and 3,600 seconds where necessary. Validate stock/full step-one boundaries against the originals and verify that each intermediate combination uses the intended target and decoder arithmetic. Each completion must bind its camera packet, prediction, admitted attempt and source version. RunPod spend is $0.

## Scoring and decision

The primary readout places each arm's normalized depth on the supplied cameras using the shared frozen-VGGT scale. Use the original independent Faro scorer and alignment. Accuracy measures the directed mean distance from predicted surface to scan. Completeness measures the reverse. Smaller values are better. Report native-camera results as a secondary readout.

For each endpoint compare each hybrid to stock and to full on the identical site and seed. Average log error ratios across the three seeds within site, then equally across the four sites, and transform back to percent. Publish absolute errors, per-site and per-seed effects and the target-by-consumer interaction on the log scale. Show each leave-one-site-out result and descriptive between-site uncertainty. These are four diagnostic sites. Check both errors separately when independently substituting the new seed-7 controls at each site, then report sensitivity to the prior seed-7 repeats. Keep timeouts and execution-order differences visible.

A hybrid qualifies for fresh-site evaluation if it lowers pooled accuracy error versus stock, increases completeness error by at most 5%, and still lowers accuracy error across every new seed-7 stock-control substitution. Report the worst completeness substitution separately. If both qualify, choose lower pooled accuracy error, then lower completeness error. Also evaluate the practical target of at least 5% lower accuracy with at most 5% higher completeness. Inspect whether each method preserves the benefit at 467306 and reduces the regression at 466849. A fresh-site confirmation or a new pre-adaptation selector is a separate experiment.
