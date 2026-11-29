# Ten-update TCO with resident BF16 projection weights

This experiment keeps all 24 transformer stages adaptable and uses the ordinary pose, intrinsics and rendering losses. The candidate keeps a smaller representation of four frozen linear maps in each frame and global block. It shares the five-view input, ten-update schedule, output calibration, 8.75 GiB process cap and physical RTX 3080 with the ordinary control. [Registration](../../../manifests/tco_frontier_projection_v1.json)

For a frozen projection with coefficients `W` and input `x`, the ordinary mixed-precision linear operation uses the BF16-rounded values of `x` and `W`. Packed10 stores that rounded `W` before GPU placement. The model continues to update the 384 ordinary rank-four adapter factors in FP32, and Adam keeps the original precision. This intervention applies to the frame and global attention and MLP projections only. All camera and depth-head precisions follow the ordinary model. The runtime checks BF16 autocast at every packed projection call. The synchronized scene timer includes casting, placement, adaptation and output. [Model implementation](../../../scripts/tco_frontier_projection.py)

PackedDirect10 additionally retains each frozen parameter reference while TCO saves its training flag. At the end of adaptation it restores the flag on that exact tensor. The ordinary implementation rebuilds a dictionary of every named model parameter before each restoration. The candidate and the Packed10 control isolate the cost of that repeated traversal on the same GPU and host.

The checkpoint has 604,422,144 eligible FP32 elements. Their BF16 representation occupies **1.126 GiB less**. Eight checkpoint submatrices passed all **208** CPU comparisons across two signed updates, covering predictions, input derivatives, LoRA derivatives, Adam moments, steps and updated factors. All eight deliberately perturbed operands changed the output. Actual peak GPU memory and geometry require the separate model runs. [CPU checks](cpu_qualification.json)

## First two exposed windows

In the actual GPU qualification, each candidate matched all 768 signed adapter gradients across two updates, all 384 final factors and all five output arrays exactly. Both the first and the last sampled projection ran under BF16 autocast throughout. The clean cases below used the ordinary rendering loss and one matched seed, 17. Lower values are better in every column. [GPU qualification](gpu_qualification.json) · [Observed weight and autocast state](engineering_state.json)

| Five-view window | Method | Accuracy, mm | Completeness, mm | Scene time, s | Peak live GPU memory, MiB | Allocator retries |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Office | Full10 | 22.14 | 24.63 | 188.09 | 8,009.66 | 2 |
| Office | Packed10 | 24.72 | 24.88 | 32.54 | 6,856.81 | 0 |
| Office | PackedDirect10 | 22.55 | 26.36 | 23.92 | 6,856.81 | 0 |
| Courtyard | Full10 | 408.79 | 339.86 | 30.98 | 7,681.41 | 0 |
| Courtyard | Packed10 | 350.18 | 279.58 | 26.25 | 6,528.56 | 0 |
| Courtyard | PackedDirect10 | 363.94 | 292.64 | 21.73 | 6,528.56 | 0 |

All six rows use supplied cameras at readout. On Courtyard, PackedDirect10 ran **1.43× faster**, used **15.0% less peak allocated memory**, and lowered accuracy and completeness errors by **10.97% and 13.89%**. Office shows the variability that makes further rooms and seeds necessary. Its PackedDirect10 accuracy error was within 5%, while completeness increased **7.03%**. The slow Office baseline encountered allocator retries. The Courtyard timings were collected in an exposed screen with concurrent low-priority CPU work. The prespecified quiescent timing comparison includes FP32 with direct restoration as an additional control. [Independent scoring](first_two_rooms.json) · [Office resources](resources_office__seq-02_17.json) · [Courtyard resources](resources_courtyard_17.json) · [Timing design](../../../manifests/tco_frontier_projection_factorial_v1.json)

## Five-room pilot with matched cameras

The prespecified pilot gives each room equal weight by first taking the ratio to ordinary ten-step TCO in that room. With supplied cameras at the output, the five-room mean accuracy error changed by **−0.07%** and completeness error by **+1.21%**. Average relative scene time fell **46.87%**, and peak live GPU memory fell **14.64%**. Both error point estimates passed the 5% limit and both resource measures improved, qualifying PackedDirect10 for the two additional registered seeds. [Pilot decision](pilot_decision.json) · [Alternating paired replication schedule](../../../manifests/tco_frontier_full_paired_replications_v1.json)

| Change against ordinary ten-update TCO | Accuracy error | Completeness error | Timed scene | Peak live GPU memory |
| --- | ---: | ---: | ---: | ---: |
| Chess | +1.17% | +4.88% | −82.02% | −14.39% |
| Fire | +0.73% | +1.97% | −22.80% | −14.39% |
| Office | +1.85% | +7.03% | −87.28% | −14.39% |
| Courtyard | −10.97% | −13.89% | −29.85% | −15.01% |
| Electro | +6.88% | +6.08% | −12.43% | −15.01% |

Courtyard was the only room to improve both errors at this seed. Office exceeded the completeness margin, and Electro exceeded both. The one-sided bootstrap upper limit on the five-room completeness ratio was **1.060**, above the **1.050** margin. Under native predicted cameras at output, the five-room mean accuracy and completeness errors increased **7.60%** and **7.57%**. Ordinary TCO encountered memory allocator retries in Office and an initial timeout in Chess. Its completed attempts contribute to the time ratios above. These endpoints and the high-pressure timing cases are retained for the three-seed analysis. [Paired endpoints and uncertainty](pilot_decision.json)

In the two pilot rooms where both methods completed on the first attempt with zero allocator retries, Courtyard and Electro, the packed method still reduced mean relative scene time by **21.14%** (1.27×), cold time by **11.45%**, and peak live memory by **15.01%**. Across the three rooms with a retry or earlier failed attempt, relative scene time fell **64.03%**. The latter group spent appreciably more time under memory pressure. These are descriptive subsets of one seed, with different rooms in each. [Attempt-inclusive timing and retry strata](timing_pilot.json)

## Three-seed result under the original 20-minute watchdog

**PackedDirect10 completed all 15 room/seed jobs on their first attempt, with zero allocator retries and zero out-of-memory events.** Median scene time was **24.62 s** (range 21.70–28.19 s). Ordinary Full10 returned 12 of 15 surfaces. Fire seed 117 and Office seeds 117 and 1017 each timed out twice. Only Chess, Courtyard and Electro had all three matched seeds. The registered five-room gate therefore remains inconclusive. All 205 files in the packed evidence archive were verified on two local disks. [Registered outcome](original_replication_decision.json) · [Failed native jobs](incomplete_paired_jobs_3.json) · [Packed score ledger](gpu_rows.json) · [Archive verification](gpu_archive_3bb8c096a244c0e3.json)

Across the **12 pairs that returned both surfaces**, matched supplied-camera accuracy error decreased **0.27%** and completeness error decreased **0.84%**. This descriptive calculation applies the original room-level estimator to available pairs. It takes each method's median over its matched seeds in a room, divides the two medians, then averages ratios across the five rooms. The one-sided upper 95% bounds on error increase were **3.81%** and **5.02%**, respectively. With native predicted cameras at output the corresponding point estimates were **+1.37%** and **+0.89%**, with upper bounds of **9.44%** and **9.49%**. These estimates are conditional on successful ordinary runs. [Available paired reconstruction errors, both camera policies](replication_deadline_availability.json)

| Room | Observed matched seeds | Accuracy error | Completeness error | Timed scene | Peak live memory |
| --- | --- | ---: | ---: | ---: | ---: |
| Chess | 17, 117, 1017 | −0.25% | +1.19% | −89.89% | −14.39% |
| Fire | 17, 1017 | +2.84% | +0.89% | −75.30% | −14.39% |
| Office | 17 | +1.85% | +7.03% | −87.28% | −14.39% |
| Courtyard | 17, 117, 1017 | −11.11% | −16.43% | −29.85% | −15.01% |
| Electro | 17, 117, 1017 | +5.33% | +3.14% | −13.19% | −15.01% |

The six matched jobs with no allocator retry, no OOM and no prior failed attempt on either arm were all in Courtyard and Electro. In these jobs, PackedDirect10 reduced relative scene time by **21.52%** (1.27× speed), cold time by **12.99%** and peak live memory by **15.01%**. Across all 12 available pairs, including the memory-pressure cases, relative scene time fell **59.10%** and peak live memory fell **14.64%**. The independent 2×2 timing ablation separates the contribution of Python parameter restoration from the contribution of smaller frozen weights. [Resource and attempt timing by workload](timing_replication_available_pairs.json) · [Timing ablation protocol](../../../manifests/tco_frontier_projection_factorial_v1.json)

Actual ordinary TCO runs also diverged at the same seed. Four ordinary jobs had a registered second attempt. In each, the initial printed losses matched and the first divergence appeared at the following update. For example, Chess seed 17 had total loss 0.2107 in both attempts at initialization, then differed at update 1 (0.1972 vs. 0.1982) and update 2 (0.1174 vs. 0.1384). Only one of these paired attempts produced a final surface. These records establish run-to-run divergence in training losses and leave the magnitude of ordinary within-seed surface-error variation open. [Chess 17](retry_trace_g_chess__seq-03_17_Full10.json) · [Fire 117](retry_trace_g_fire__seq-03_117_Full10.json) · [Office 117](retry_trace_g_office__seq-02_117_Full10.json) · [Office 1017](retry_trace_g_office__seq-02_1017_Full10.json)

## Replay

Run these from the repository root. The engineering comparison uses shared deterministic probe gradients. The production experiment uses gradients from the actual rendering objective.

```powershell
python -B scripts/check_tco_frontier_projection_cpu.py
python -B scripts/run_tco_frontier_projection_pinned.py status
python -B scripts/run_tco_frontier_projection_pinned.py run --batch engineering
python -B scripts/run_tco_frontier_projection_pinned.py qualify
python -B scripts/run_tco_frontier_projection_pinned.py run --batch pilot
python -B scripts/score_tco_frontier_projection_local.py
python -B scripts/report_tco_frontier_projection.py pilot
python -B scripts/run_tco_frontier_paired_replications.py run
# If a job exhausted both registered attempts, retain the frozen failure and continue independent jobs.
python -B scripts/continue_tco_frontier_incomplete_pairs.py
python -B scripts/score_tco_frontier_projection_local.py
python -B scripts/report_tco_frontier_projection.py replication --snapshot original_replication_decision.json
python -B scripts/report_tco_frontier_projection_availability.py
python -B scripts/report_tco_frontier_projection_timing.py replication --allow-missing
```

The pilot pairs each output with its seed-17 Full10 control from the broader study. A complete five-room pilot with lower mean time and peak allocation and at most 5% higher error in each direction earns the two registered replication seeds. The sibling stage must have scored its Full10 controls before the decision can be evaluated. Previously examined rooms supply development evidence. Confirmation uses a separately locked candidate and fresh public rooms. [Matched controls](../../../manifests/tco_frontier_v1_stage1_gpu.json)
