# Original five-room, three-seed results on the RTX 3080

Both optimized methods produced all **15 of 15** five-view reconstructions on their first attempt. Standard ten-update TCO produced **12 of 15**. Fire seed 117 and Office seeds 117 and 1017 each used both 20-minute attempts without producing a surface. A separate Chess attempt timed out before its retry succeeded. All three methods used the same input in each block, the same ten-update target and an 8.75 GiB allocator limit. [All 49 attempt receipts and occupied times](attempt_cost_replication.json)

## Quality and speed where both methods finished

![Per-room accuracy and completeness changes and scene speedup, including the number of available matched seeds.](original_development.png)

The tables give every room equal weight and take medians over its available matched seeds. All methods use supplied camera poses and intrinsics at output and their own final depth multiplier. Error and speed percentages compare the optimized method with ordinary TCO in the same 12 pairs. The speedup is the reciprocal of the equal-room elapsed-time ratio.

| Method vs. standard TCO | Accuracy error change (95% upper) | Completeness error change (95% upper) | Scene speedup | Peak live saving |
|---|---:|---:|---:|---:|
| Packed projections | −0.27% (+3.81%) | −0.84% (+5.02%) | 2.45× | 14.64% |
| Packed projections plus source-view depth storage | **−0.36% (+4.08%)** | **−0.63% (+5.05%)** | **2.66×** | **22.02%** |

The mean changes favor the combined method. Its completeness upper bound exceeds +5% even within this subset. The missing standard reconstructions prevent a full-cohort error conclusion: with only one ordinary Office surface, the other two three-seed errors could shift its median outside any finite upper bound on the ratio. The bootstrap bounds in the table describe only the observed pairs. [Packing scores and coverage](projection/replication_deadline_availability.json) · [Combined method scores and coverage](depth_storage/replication_deadline_availability.json) · [Missing-error sensitivity](original_missing_error_bounds.json)

| Development scene | Matched seeds | Accuracy, standard → combined (mm) | Completeness, standard → combined (mm) | Scene time, standard → combined (s) |
|---|---:|---:|---:|---:|
| Chess | 3/3 | 16.68 → 17.09 | 20.15 → 21.82 | 249.33 → 22.71 |
| Fire | 2/3 | 15.73 → 15.70 | 16.69 → 16.81 | 98.32 → 22.55 |
| Office | 1/3 | 22.14 → 21.62 | 24.63 → 24.99 | 188.09 → 23.30 |
| Courtyard | 3/3 | 409.44 → 375.33 | 350.16 → 286.73 | 30.98 → 21.62 |
| Electro | 3/3 | 86.91 → 92.71 | 73.27 → 76.55 | 28.36 → 20.92 |

Chess completeness rose **8.30%** and Electro accuracy rose **6.68%** against standard TCO. The previously reported +4.37% Chess completeness increase used frozen VGGT as its comparator. Across the five matched room summaries, absolute mean accuracy error moved from 110.18 to 104.49 mm, and completeness from 96.98 to 85.38 mm. The percentage table averages room-specific improvements so large outdoor distances do not dominate. [Frozen VGGT comparison](compound_vs_frozen.json) · [Full Courtyard paired study](COURTYARD.md)

## How much does Courtyard affect the result?

Removing Courtyard from the five-room calculation changes the combined method’s average accuracy error from −0.36% to **+1.64%** and its completeness error from −0.63% to **+3.74%**. Both four-room point estimates still fall within the 5% allowance. Omitting any one room gives accuracy changes between −2.11% and +1.64% and completeness changes between −2.86% and +3.74%. These checks reuse the same development inputs. [All leave-one-room-out estimates](depth_storage/replication_deadline_availability.json)

| Development dataset | Paired seeds available | Accuracy error change (95% upper) | Completeness error change (95% upper) | Peak live saving |
|---|---:|---:|---:|---:|
| 7-Scenes, three rooms | 6/9 | −0.04% (+1.96%) | +3.50% (+6.02%) | 21.98% |
| ETH3D, two scenes | 6/6 | −0.83% (+12.83%) | −6.82% (+9.00%) | 22.07% |

The completeness gain is concentrated in ETH3D, where Courtyard contributes most of it. The wide ETH3D bounds reflect the two-scene sample and variation across seeds. All three missing standard surfaces belong to 7-Scenes. The dataset summaries cover both native and supplied cameras and preserve each room’s paired seed count. [Dataset results and uncertainty](original_datasets.json)

## What counts toward the time saving

Six of the twelve completed standard jobs recorded CUDA allocation retries. On the other **six pairs**, all from Courtyard and Electro, the combined method was **1.39× faster** (28.21% less scene time) and used **22.07% less peak live memory**. Starting the clock before checkpoint loading yielded **24.13% less elapsed time** for the combined method on these six pairs. Across all twelve delivered pairs, peak memory reserved by the allocator fell 16.39%. The registered scene timer starts with the model already loaded on the CPU and ends when the requested point cloud is available on the CPU. [Paired warm and cold timing, live and reserved memory](cold_resources_original.json)

Total worker occupancy across the 15 scheduled cases was **175.47 minutes** for ordinary TCO (12 delivered), **16.52 minutes** for packing alone (15 delivered), and **14.27 minutes** for packing plus depth storage (15 delivered). These totals include failed attempts, process startup and teardown. They measure the cost of delivering this batch. Timing differences from overlapping CPU scoring and GPU memory pressure motivate the quiet-host follow-up. [Original occupancy accounting](attempt_cost_replication.json)

The 19 original standard-TCO attempts produced **57 periodic Python stack samples**. In 52 samples the main thread was inside PyTorch’s backward engine. Two showed rotary positional embedding, two showed the Gaussian renderer, and one showed conversion of a surface orientation matrix to a quaternion. Seven short runs finished before sampling began. These host observations identify where Python was waiting. Measuring the cost of any individual GPU operation requires a separate timed comparison. [Samples and verified original log hashes](stage1_gpu/original_stack_samples.json) · [Registered rotation-conversion experiment](../../manifests/tco_frontier_quaternion_policy_v1.json)

The original deadline result remains incomplete. The longer-deadline study has frozen nine trials: all three methods on each of the three missing room/seed blocks, with one hour per trial. Each will use a fresh process and a quiet local host. [Frozen nine-trial roster](../../manifests/tco_frontier_completion_triggered_v1.json) · [Longer-deadline and fresh confirmation rules](../../docs/TCO_FRONTIER_COMPLETION_SENSITIVITY.md)
