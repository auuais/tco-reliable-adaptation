# Stage 2 · Retain frozen projection outputs during backward replay

This stage uses resident PackedStorage10 with native camera readout, five views, all 384 trainable LoRA tensors, ten Adam updates, learning rate 0.0003, and seed 7. The pre-registered model-only windows are KITTI drive 0061, Office `seq-02`, and Courtyard. Each window has a 210-second watchdog and the RTX 3080 process has an 8.75 GiB PyTorch allocator cap. Reference data enters only the separate CPU evaluator.

## Policy and replay trace

The policy leaves the native non-reentrant transformer checkpoint and early-stop behavior in place. It captures the exact output of a named frozen `aten.addmm` inside a projection module. It keeps the native LoRA arithmetic and backward graph. The cache accounts for the full backing allocation of each distinct live output across checkpoints and clears it immediately after each backward. A missing call, altered replay signature, mutation, or budget overrun fails the window. Peak allocated and reserved memory are measured separately from retained storage.

The first trace was rejected because callback setup bypassed the resident loss observer. The isolated replacement recorded 192 frozen projection GEMM calls in forward and 192 replay calls in the first update of each scene. Current-stream CUDA events bracketed each replay operation. The plans sort candidates by median measured replay milliseconds per largest observed retained MiB across scenes. Selection uses one common plan per budget. CUDA event spans include stream time between the two event records and cannot predict whole-window savings. [Rejected trace](trace-a.json) · [Replacement trace](trace-b.json) · [Locked plans](projection_plans.json)

| Scene | Retained MiB, +256 / +512 plan | Replay event milliseconds covered, +256 / +512 plan |
| --- | ---: | ---: |
| KITTI 0061 | 100.59 / 201.17 | 28.34 / 41.66 |
| Office | 254.15 / 508.30 | 83.36 / 118.64 |
| Courtyard | 227.05 / 454.10 | 45.88 / 77.20 |

The plans retain 25 and 50 outputs per update, respectively. Different raster and token shapes explain why the same plan uses less memory on KITTI than on Office.

## Correctness checks

On pinned PyTorch 2.7.1, CPU tests established exact outputs and signed gradients in an autocast checkpoint test and in small upstream VGGT blocks with packed projections and fresh LoRA adapters. The tests also covered rejection of missing forward or replay entries and exceeding the aggregate storage budget. [CPU validation](cpu_validation.json)

The full KITTI signed verification sampled all 384 signed gradients before clipping at updates 1 and 10. Relative L2 differences against the same zero-budget reference were 0.457% and 32.795% for the second zero-budget run, 0.468% and 36.202% for the +256 MiB plan, and 0.485% and 24.590% for the +512 MiB plan. The maximum absolute difference at update 1 was 0.0001220703125 for all three comparisons. Every selected projection replay was used on all ten updates. Independent trajectories show substantial ordinary update-10 variation on this GPU. [Signed verification](verify-a.json)

In a second KITTI verification, each selected GPU projection also executed on the same replay inputs. The native recomputed outputs matched the cached forward outputs element by element in all 250 and 500 comparisons, respectively, across ten updates per budget. This check intentionally re-executes the selected kernels and runs separately from performance timing. [Exact replay verification](verify-b.json)

## First clean session

The initial clean session timed the two cache plans after the matching zero-budget KITTI control. All three completed without allocator retries. The cache plans were slower by 2.166 and 2.377 seconds respectively. The +512 policy retained 201.17 MiB of projection outputs and added 806.52 MiB to peak allocated memory in this pair. The retained-storage ceiling and measured allocator peak capture different quantities. [Clean session](clean-a.json)

| KITTI 0061, first repeat | Service, s | Peak allocated, MiB | Peak reserved, MiB |
| --- | ---: | ---: | ---: |
| Zero-budget resident | 9.701 | 6535.05 | 6662 |
| +256 MiB budget | 11.867 | 6635.64 | 6788 |
| +512 MiB budget | 12.078 | 7341.57 | 7436 |

The next window, Office +256, reached the host’s 210-second watchdog with just two updates reported and 175–178 MiB free device memory near timeout. The remaining rows were untouched when the container ended. The recovery plan preserves the timeout and separates new warmed sessions from it. A projection-scoped follow-up is registered for after the original implementation misses the timing gate. [Scene-stratified recovery](broad_recovery_plan.json) · [Projection-scoped follow-up](projection_scope_plan.md)

The first KITTI geometry comparison gave accuracy and completeness errors of 141.892 and 152.920 mm at zero budget, 149.633 and 157.583 mm at +256, and 138.741 and 149.095 mm at +512. The ratios to the separately measured resident TCO10 were 1.110 and 1.090 at +256 and 1.029 and 1.032 at +512. These are single clean comparisons within a variable KITTI optimization trajectory. [KITTI geometry](clean-a_geometry.json)

The isolated warmed KITTI repeat completed in reverse arm order while two independent one-CPU scorers ran. Zero, +256 and +512 took 11.458, 12.564 and 13.799 seconds, respectively. The unmodified resident anchor took 11.809 seconds under the same session timer. Across the two KITTI pairs, +256 was slower by a median 16.0% (range 9.7–22.3%) and +512 by 22.5% (20.4–24.5%). Both budget arms reproduced the initial KITTI peak allocation deltas and had zero allocator retries in both pairs. [Recovered KITTI repeat](resume-kitti.json)

## Scope confined to the frozen projections

The narrower implementation confines the ATen dispatch mode to selected original packed `Linear` calls. It uses the locked projection lists, native checkpoints, cache budget and backward validation from the broad experiment. On KITTI, all 250 and 500 direct GPU replay comparisons matched exactly again. [Narrow exact checks](narrow-proof-kitti.json)

| Narrow KITTI repeat | Zero, s | +256, s | +512, s |
| --- | ---: | ---: | ---: |
| Forward arm order | 9.955 | 9.790 | 10.121 |
| Reverse arm order | 9.522 | 9.638 | 9.873 |

Both mirrored KITTI blocks ran with the independent CPU scoring workloads paused or finished. The +256 median time was 0.22% lower, with pair changes ranging from 1.21% slower to 1.66% faster. The +512 median was 2.67% slower, with both pairs slower. Peak allocated increases again reached 100.59 and 806.52 MiB. Dispatch confined to the projections removed most of the slowdown seen with the checkpoint-wide implementation in this pilot. The sessions were distinct and cannot isolate every cause of that difference. Neither narrow KITTI plan met the 5% timing threshold for expansion to a separate drive. [Narrow clean KITTI](narrow-clean-kitti.json)
