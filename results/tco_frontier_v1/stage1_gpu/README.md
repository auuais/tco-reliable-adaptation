# Five-view cached TCO on the local RTX 3080

This exposed-room screen measures reconstruction quality, speed and peak allocation at ten real updates. Full10 updates 384 low-rank adapter tensors in all 24 paired transformer stages. Cache10 updates 192 tensors in the final 12 stages and reuses their input. Narrow updates 208 tensors on the first step by including one extra stage, rebuilds its cache, and updates 192 tensors on each of the remaining nine steps. Every method uses its normal camera predictions and camera losses during adaptation.

The primary comparison places each final depth map in the supplied camera rig using the same observable scale rule. The isolated CPU scorer aligns each prediction to its reference surface and measures both directed distances in millimetres. Lower values are better. The acceptance margins are 5% for each error, comparing candidate and Full10 at equal updates. Each of the five previously examined rooms has three new matched seeds registered. A first-pass triplet describes only that window and seed. [Registered cases and metrics](../../../manifests/tco_frontier_v1_stage1_gpu.json)

Per-triplet files contain five-view inputs by identifier, surface support counts, source-view counts, timing, peak live and reserved bytes, allocator retries, individual arm errors, signed receipt hashes, and ratios. The resource clock begins with the model checkpoint in CPU memory and ends after the primary point cloud reaches the host. A baseline which retries allocation is useful as evidence of memory pressure; the retry-free comparisons give the cleanest view of algorithmic speed on this machine. [First-pass results](first_pass/) · [Independent score and timing receipts](gpu_rows.json)

The mean across rooms uses the ratio of the candidate and baseline median errors within each room, with rooms equally weighted. A room enters that summary once it has its registered seed count. The reports list pending cases and also show available single-seed contrasts. Use the separately locked fresh cohort to evaluate generalization.

## Outcome of the original 1,200-second runs

All 45 slots reached terminal status. Cache10 and Narrow completed all fifteen cases each. Full10 completed twelve, with two attempts each reaching the watchdog for Fire seed 117 and Office seeds 117 and 1017. The original data therefore support a complete three-seed comparison on three of the five exposed rooms. The following figures are changes in error relative to Full10. [Signed per-case scores](gpu_rows.json) · [Matched comparisons and coverage](final_original.json) · [Timeout receipts](exhausted/)

| Room with all three controls | Cache10 accuracy / completeness change | Narrow accuracy / completeness change |
| --- | ---: | ---: |
| 7-Scenes Chess | +7.24% / +11.87% | +6.76% / +11.51% |
| ETH3D Courtyard | −20.74% / −17.05% | −14.35% / −11.18% |
| ETH3D Electro | +183.88% / +183.32% | +144.43% / +144.74% |
| Equal-room average over these three | **+56.79% / +59.38%** | **+45.61% / +48.36%** |

On these three rooms, Cache10 reduced peak live allocation by **23.63%** and Narrow by **21.81%**. Their equal-room time ratios were 0.481 and 0.478, respectively, including allocation retries for ordinary TCO. Both methods improved both distances on Courtyard. Both exceeded the 5% error limits on Chess and Electro. The complete first seed also exceeded the limits on the five-room average. These runs establish a resource trade-off and rule out advancing either cached method on the original quality evidence. [First-seed triplets](first_pass/) · [Resource and quality estimates](final_original.json)

Six independent CPU jobs rescored all three readouts from their matched GPU predictions. The largest absolute difference across the checked metrics was below 0.000000000008 mm. The two local copies contain 419 verified files covering successful and timed-out model runs and signed scores. [Archive receipt](sealed_archive_4120775fbe27a65e.json)

```powershell
python -B scripts/tco_frontier_stage1_gpu.py status
python -B scripts/tco_frontier_stage1_gpu.py run --batch pilot
python -B scripts/tco_frontier_stage1_gpu.py run --batch replicate
python -B scripts/tco_frontier_stage1_gpu.py score
python -B scripts/tco_frontier_stage1_gpu.py archive
```

To reproduce a published triplet from its private signed files, run `python -B scripts/snapshot_tco_frontier_triplet.py courtyard 17`. To replay the current public score snapshot and bootstrap paired room and seed effects, run `python -B scripts/report_tco_frontier_stage1.py --out replay.json`. The workstation's stage-specific model and reference files remain separate for all runs. Rental spend is USD 0.
