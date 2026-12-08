# Stage 2 · Retain frozen projection outputs during backward replay

This stage uses resident PackedStorage10 with native camera readout, five views, all 384 trainable LoRA tensors, ten Adam updates, learning rate 0.0003, and seed 7. The pre-registered model-only windows are KITTI drive 0061, Office `seq-02`, and Courtyard. Each window has a 210-second watchdog and the RTX 3080 process has an 8.75 GiB PyTorch allocator cap. Reference data enters only the separate CPU evaluator.

## Policy and replay trace

The policy leaves the native non-reentrant transformer checkpoint and early-stop behavior in place. It captures the exact output of a named frozen `aten.addmm` inside a projection module. It keeps the native LoRA arithmetic and backward graph. The cache accounts for the full backing allocation of each distinct live output across checkpoints and clears it immediately after each backward. A missing call, altered replay signature, mutation, or budget overrun fails the window. Peak allocated and reserved memory are measured separately from retained storage.

The first [trace](trace-a.json) was rejected because callback setup bypassed the resident loss observer. The isolated [replacement trace](trace-b.json) recorded 192 frozen projection GEMM calls in forward and 192 replay calls in the first update of each scene. Current-stream CUDA events bracketed each replay operation. The [locked plans](projection_plans.json) sort candidates by median measured replay milliseconds per largest observed retained MiB across scenes. Selection uses one common plan per budget. CUDA event spans include stream time between the two event records and cannot predict whole-window savings.

| Scene | Retained MiB, +256 / +512 plan | Replay event milliseconds covered, +256 / +512 plan |
| --- | ---: | ---: |
| KITTI 0061 | 100.59 / 201.17 | 28.34 / 41.66 |
| Office | 254.15 / 508.30 | 83.36 / 118.64 |
| Courtyard | 227.05 / 454.10 | 45.88 / 77.20 |

The plans retain 25 and 50 outputs per update, respectively. Different raster and token shapes explain why the same plan uses less memory on KITTI than on Office.

## Correctness checks

[CPU validation](cpu_validation.json) on pinned PyTorch 2.7.1 established exact outputs and signed gradients in an autocast checkpoint test and in small upstream VGGT blocks with packed projections and fresh LoRA adapters. It also tested rejection of missing forward or replay entries and exceeding the aggregate storage budget.

The full KITTI [signed verification](verify-a.json) sampled all 384 signed gradients before clipping at updates 1 and 10. Relative L2 differences against the same zero-budget reference were 0.457% and 32.795% for the second zero-budget run, 0.468% and 36.202% for the +256 MiB plan, and 0.485% and 24.590% for the +512 MiB plan. The maximum absolute difference at update 1 was 0.0001220703125 for all three comparisons. Every selected projection replay was used on all ten updates. Independent trajectories show substantial ordinary update-10 variation on this GPU.

In a second [KITTI verification](verify-b.json), each selected GPU projection also executed on the same replay inputs. The native recomputed outputs matched the cached forward outputs element by element in all 250 and 500 comparisons, respectively, across ten updates per budget. This check intentionally re-executes the selected kernels and runs separately from performance timing.
