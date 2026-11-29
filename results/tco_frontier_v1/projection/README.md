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
```

The pilot pairs each output with its seed-17 Full10 control from the broader study. A complete five-room pilot with lower mean time and peak allocation and at most 5% higher error in each direction earns the two registered replication seeds. The sibling stage must have scored its Full10 controls before the decision can be evaluated. Previously examined rooms supply development evidence. Confirmation uses a separately locked candidate and fresh public rooms. [Matched controls](../../../manifests/tco_frontier_v1_stage1_gpu.json)
