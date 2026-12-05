# Packed depth checkpointing versus source storage

**Same-session native readout.** courtyard +1.23% warm, -8.58% allocated, and -4.82% reserved. office/seq-02 -1.40% warm, -9.16% allocated, and -3.85% reserved.

The conditional checkpoint registration enabled only the packed comparator. The two seed-17, five-view pilots use the same Office and Courtyard inputs and ground-truth references in both comparisons. Both arms use the pinned RTX 3080 runtime, an 8,960 MiB allocator cap, and ten full-scope Adam updates with 384 active tensors per update. Fresh receipts verify 192 packed frozen projections and 384 FP32 adapter factors in each arm, and one full-five-view checkpoint replay per update in the checkpoint arm. Both arms used the same source-view orders. [Original registration](../../manifests/tco_frontier_depth_checkpoint_control_v1.json) · [Same-session schedule](registration.json) · [Portable scored evidence](evidence.json) · [Independent CPU geometry check](independent_rescore.json)

The same-session comparison is the direct performance comparison. Its launch order was checkpoint first in Courtyard and storage first in Office. The registered cross-session comparison reuses the original historical PackedStorage pilot and the same new checkpoint receipt. Cold time includes checkpoint loading. Warm time and peaks use the specified camera readout. Geometry uses mean directed nearest-neighbor distances against the same scoring support, from predicted to reference for accuracy and reference to predicted for completeness. All percentage changes are signed and use checkpointing as the denominator.

| Comparison | Room | Readout | Warm s | Cold s | Allocated MiB | Reserved MiB | Accuracy mm | Completeness mm |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Same session | courtyard | native | 19.76 → 20.00 (+1.23%) | 40.06 → 40.57 (+1.29%) | 6547.69 → 5986.09 (-8.58%) | 7350.00 → 6996.00 (-4.82%) | 1463.85 → 1547.02 (+5.68%) | 1295.75 → 1376.77 (+6.25%) |
| Same session | courtyard | supplied | 19.78 → 20.02 (+1.19%) | 40.08 → 40.59 (+1.27%) | 6547.69 → 5986.09 (-8.58%) | 7350.00 → 6996.00 (-4.82%) | 361.51 → 310.03 (-14.24%) | 287.20 → 248.89 (-13.34%) |
| Same session | office/seq-02 | native | 21.98 → 21.67 (-1.40%) | 42.37 → 41.95 (-0.99%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) | 25.37 → 27.86 (+9.82%) | 30.98 → 33.67 (+8.68%) |
| Same session | office/seq-02 | supplied | 22.00 → 21.69 (-1.43%) | 42.39 → 41.96 (-1.01%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) | 23.25 → 26.07 (+12.12%) | 26.92 → 26.27 (-2.40%) |
| Registered, historical storage | courtyard | native | 19.76 → 21.61 (+9.37%) | 40.06 → 42.97 (+7.28%) | 6547.69 → 5986.09 (-8.58%) | 7350.00 → 6994.00 (-4.84%) | 1463.85 → 1544.66 (+5.52%) | 1295.75 → 1350.79 (+4.25%) |
| Registered, historical storage | courtyard | supplied | 19.78 → 21.62 (+9.32%) | 40.08 → 42.99 (+7.26%) | 6547.69 → 5986.09 (-8.58%) | 7350.00 → 6994.00 (-4.84%) | 361.51 → 375.33 (+3.82%) | 287.20 → 286.73 (-0.16%) |
| Registered, historical storage | office/seq-02 | native | 21.98 → 23.29 (+5.96%) | 42.37 → 43.75 (+3.26%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) | 25.37 → 23.42 (-7.68%) | 30.98 → 29.52 (-4.71%) |
| Registered, historical storage | office/seq-02 | supplied | 22.00 → 23.30 (+5.91%) | 42.39 → 43.76 (+3.23%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) | 23.25 → 21.62 (-7.00%) | 26.92 → 24.99 (-7.16%) |

**Verdict.** Storage reduced both allocated and reserved peaks in each room in both storage sessions. The same-session warm-time differences went in opposite directions. All four native error comparisons increased by more than 5% (5.68%–9.82%). Office supplied-camera accuracy error was 23.25 mm with checkpointing, 26.07 mm with fresh storage, and 21.62 mm with historical storage on the same input and seed. The two exposed rooms establish a memory reduction for these cases, with speed advantage and quality equivalence unresolved.

## Attempts and depth backward coverage

| Room | Run | Occupied or attempt wall s | Allocation retries | OOMs | Depth backward |
| --- | --- | --- | --- | --- | --- |
| courtyard | Checkpoint | 53.33 | 0 | 0 | 10 full-batch replays |
| courtyard | Fresh storage | 53.60 | 0 | 0 | 10 compressed |
| courtyard | Historical storage | 56.91 | 0 | 0 | 10 compressed |
| office/seq-02 | Checkpoint | 55.75 | 0 | 0 | 10 full-batch replays |
| office/seq-02 | Fresh storage | 54.53 | 0 | 0 | 10 compressed |
| office/seq-02 | Historical storage | 58.17 | 0 | 0 | 10 compressed |

The same-session queue allowed one attempt per job and used a 210-second occupied budget, including 30 seconds reserved for teardown. The original conditional registration specified a 1,200-second watchdog. Historical timing comes from a separate launch session and uses its original receipt boundaries. The two exposed pilot rooms provide case-wise effects. [Historical scores](../tco_frontier_v1/depth_storage/gpu_rows.json) · [Historical resource audit](../tco_frontier_v1/depth_storage/pilot_resource_receipts.json) · [Registered pilot decision](../tco_frontier_v1/depth_storage/pilot_decision.json)

## Reproduce

The reducer uses the Python standard library and the released JSON.

```powershell
python -X utf8 scripts/report_tco_depth_checkpoint_paired.py --write
```
