# Stage 2 · Retain frozen projection outputs during backward replay

Both cache budgets missed the 5% timing gate. Confined dispatch was nearly neutral on KITTI at +256 MiB and remained slower at +512 MiB. The large-raster results include empirically observed allocator OOMs and watchdog timeouts, plus one separate conservative admission rejection.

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

The next window, Office +256, reached the host’s 210-second watchdog with two loss lines printed and 175–178 MiB free device memory near timeout. The loss is printed before backward, so the second loss line establishes that at least one Adam update completed. The remaining rows were untouched when the container ended. The recovery plan preserves the timeout and separates new warmed sessions from it. A projection-scoped follow-up is registered for after the original implementation misses the timing gate. [Scene-stratified recovery](broad_recovery_plan.json) · [Projection-scoped follow-up](projection_scope_plan.md)

The first KITTI geometry comparison gave accuracy and completeness errors of 141.892 and 152.920 mm at zero budget, 149.633 and 157.583 mm at +256, and 138.741 and 149.095 mm at +512. The ratios to the final Stage 1 median of two resident TCO10 windows were 1.081 and 1.064 at +256 and 1.003 and 1.007 at +512. The final TCO10 values are 138.377 and 148.062 mm and are distinct from the zero-budget control in each cache pair. [KITTI geometry with final TCO reference](clean-a_geometry_final.json)

The isolated warmed KITTI repeat completed in reverse arm order while two independent one-CPU scorers ran. Zero, +256 and +512 took 11.458, 12.564 and 13.799 seconds, respectively. The unmodified resident anchor took 11.809 seconds under the same session timer. Across the two KITTI pairs, +256 was slower by a median 16.0% (range 9.7–22.3%) and +512 by 22.5% (20.4–24.5%). Both budget arms reproduced the initial KITTI peak allocation deltas and had zero allocator retries in both pairs. [Recovered KITTI repeat](resume-kitti.json)

The isolated Courtyard +256 pairs grew from 16.918 to 19.477 seconds and from 17.173 to 18.003 seconds. Both showed 1227.51 MiB additional peak allocated for 227.05 MiB retained. Both +512 rows passed the prospective admission screen and then returned actual allocator OOMs. The recovered Office zero-budget windows finished in 18.406 and 18.147 seconds, with an unmodified anchor at 18.980 seconds. The broad Office +512 row was conservatively screened before adaptation because the 8558.66 MiB projection exceeded the estimated 8326.60 MiB physical capacity after the safety margin. [Courtyard recovery](resume-courtyard.json) · [Office recovery](resume-office.json)

## Scope confined to the frozen projections

The narrower implementation confines the ATen dispatch mode to selected original packed `Linear` calls. It uses the locked projection lists, native checkpoints, cache budget and backward validation from the broad experiment. On KITTI, all 250 and 500 direct GPU replay comparisons matched exactly again. [Narrow exact checks](narrow-proof-kitti.json)

| Narrow KITTI repeat | Zero, s | +256, s | +512, s |
| --- | ---: | ---: | ---: |
| Forward arm order | 9.955 | 9.790 | 10.121 |
| Reverse arm order | 9.522 | 9.638 | 9.873 |

Both mirrored KITTI blocks ran with the independent CPU scoring workloads paused or finished. The +256 median time was 0.22% lower, with pair changes ranging from 1.21% slower to 1.66% faster. The +512 median was 2.67% slower, with both pairs slower. Peak allocated increases again reached 100.59 and 806.52 MiB. Dispatch confined to the projections removed most of the slowdown seen with the checkpoint-wide implementation in this pilot. The sessions were distinct and cannot isolate every cause of that difference. Neither narrow KITTI plan met the 5% timing threshold for expansion to a separate drive. [Narrow clean KITTI](narrow-clean-kitti.json)

The narrow KITTI pairs varied from −2.74% to +2.47% in accuracy error and −2.02% to +2.02% in completeness error against the corresponding same-session PackedStorage10 controls. Against the final resident TCO10 median, the mean ratios for accuracy and completeness were 1.056 and 1.048 at +256 and 1.052 and 1.049 at +512. One repeat per budget passed both 1.05 cutoffs. Both arms exceeded 1.05 for mean accuracy error. [KITTI narrow geometry with final TCO reference](narrow-clean-kitti_geometry_final.json)

Single-thread CPU scoring of recovered KITTI ran on December 8 from 08:44:10.709 to 08:44:42.162 UTC. Narrow KITTI scoring ran from 08:44:42.531 to 08:45:35.226 UTC, and Courtyard recovery scoring from 08:46:58.369 to 08:47:57.246 UTC. These workloads ran during or around broad recovery, after the narrow KITTI timing windows had ended. [Recovered KITTI geometry](resume-kitti_geometry_final.json) · [Recovered Courtyard geometry](resume-courtyard_geometry_final.json)

The isolated narrow Office +256 verification passed the admission screen, then exhausted the 210-second watchdog. The step-1 loss message confirms the first backward completed. The last device samples showed 133–140 MiB free at 100% GPU utilization. The +512 proof remained untouched. The exact-check path executes both the cached and native replay projection for comparison, so this timeout is evidence about the verification path. It leaves both narrow Office cache budgets without a qualified clean timing. The two recovered Office zero-budget maps scored 23.837 and 25.519 mm accuracy error and 30.554 and 32.620 mm completeness error. Their single-thread scoring ran from 08:50:03.225 to 08:52:22.989 UTC during the Office exact check. [Narrow Office verification](narrow-proof-office.json) · [Recovered Office scores](resume-office_scores)

Across the completed clean sessions, the CPU evaluator scored all 18 timed maps, excluding warmup and unmodified timing anchors. The measured cache-versus-Packed comparisons use the zero-budget map from the same scene and repeat. The KITTI quality ratios use the final two-window resident TCO10 median. Courtyard ratios use the archive with a streamed patch embedder because the local fully resident TCO10 hit OOM, and Office has no completed cache timing to score against native. [Final Stage 1 controls](../stage1/baseline.json) · [Retention implementation](../../../scripts/tco_robot_projection.py) · [Local launcher](../../../scripts/tco_robot_projection_local.py)
