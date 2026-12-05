# Six-seed packed depth storage versus checkpointing

**Final sealed queue.** 12/12 room–seed pairs have both scores. This study uses fresh runs at seeds 17, 117, 1017, 2017, 3017 and 4017 on Office and Courtyard. The previous seed-17 pilot remains separate. Both arms used ten real Adam updates, five input views, packed frozen projections and an 8,960 MiB allocator cap on the RTX 3080. Fresh processes alternated the room and arm launched first. The occupied limit was 210 seconds per attempt, including 30 seconds reserved for teardown. [Protocol](protocol.md) · [Registration](../../manifests/tco_frontier_depth_checkpoint_seed_repeat_v1.json) · [Portable evidence](evidence.json) · [Independent audit](independent_audit.json)

**Supplied cameras.** Accuracy and completeness changed by +1.69% and +2.23%. Their one-sided 95% upper limits were +10.98% and +10.24%. 6/12 cases met both +5% margins.

**Native cameras.** Accuracy and completeness changed by +0.13% and +0.51%. Their one-sided 95% upper limits were +7.71% and +6.70%. 8/12 cases met both +5% margins.

**Memory.** Storage reduced the native allocated peak in 12/12 cases and the reserved peak in 12/12 cases.

## Geometry decisions

Supplied-camera accuracy and completeness are the primary endpoints. Native-camera results are shown separately. Changes are Storage / Checkpoint − 1 and lower errors favor storage. For the equal-room analysis, average the two within-room log ratios for each seed and use the six seed means as the independent blocks. Rooms are fixed. The one-sided upper limit is a Student t limit on the log scale, using five degrees of freedom with all six seed blocks. Each endpoint has a separate 95% upper limit. The joint decision requires both to clear +5%. Point and every-case decisions use the same margin and are separately shown. The all-room analysis uses only complete two-room seed blocks. Incomplete planned comparisons are marked explicitly.

| Scope | Readout | Seed blocks | Accuracy Δ | Completeness Δ | Accuracy 95% upper | Completeness 95% upper | Both point ≤+5% | Both upper ≤+5% | Cases with both ≤+5% | Every case passes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Equal room | supplied | 6 | +1.69% | +2.23% | +10.98% | +10.24% | Pass | Fail | 6/12 observed | Fail |
| Equal room | native | 6 | +0.13% | +0.51% | +7.71% | +6.70% | Pass | Fail | 8/12 observed | Fail |
| courtyard | supplied | 6 | +4.76% | +4.60% | +20.82% | +21.48% | Pass | Fail | 3/6 observed | Fail |
| courtyard | native | 6 | +3.83% | +3.63% | +9.61% | +10.23% | Pass | Fail | 3/6 observed | Fail |
| office/seq-02 | supplied | 6 | -1.29% | -0.08% | +8.97% | +8.31% | Pass | Fail | 3/6 observed | Fail |
| office/seq-02 | native | 6 | -3.44% | -2.51% | +8.02% | +4.80% | Pass | Fail | 5/6 observed | Fail |

## Arithmetic mean errors

Checkpoint → Storage in millimeters. Parentheses give the signed ratio of arithmetic means within room, a sensitivity calculation alongside the paired geometric estimate.

| Room | Readout | Pairs | Mean accuracy mm | Mean completeness mm |
| --- | --- | --- | --- | --- |
| courtyard | supplied | 6 | 384.89 → 398.91 (+3.64%) | 310.26 → 321.17 (+3.51%) |
| courtyard | native | 6 | 1509.89 → 1567.39 (+3.81%) | 1334.84 → 1382.87 (+3.60%) |
| office/seq-02 | supplied | 6 | 23.37 → 23.03 (-1.47%) | 24.91 → 24.88 (-0.13%) |
| office/seq-02 | native | 6 | 25.94 → 24.97 (-3.72%) | 31.81 → 30.96 (-2.69%) |

## Time and memory

Geometric changes match the equal-room seed-block weighting. Reduction counts cover all available matched model receipts, independently of score completion. The primary memory criterion is a strictly lower allocated peak in every one of the 12 planned matched cases. Reserved peak is a secondary result. The all-lower column is descriptive for timing metrics. Warm time is the released scene clock and cold time also includes model checkpoint loading. Each four-launch block places checkpointing first and last, so a nonlinear timing drift within a block can still affect the measured arm difference.

| Readout | Metric | Weighted Δ | Strict reductions | Every case lower |
| --- | --- | --- | --- | --- |
| supplied | Warm | -2.17% | 8/12 | Fail |
| supplied | Cold | -1.51% | 8/12 | Fail |
| supplied | Peak allocated | -8.87% | 12/12 | Pass |
| supplied | Peak reserved | -3.03% | 12/12 | Pass |
| native | Warm | -2.13% | 8/12 | Fail |
| native | Cold | -1.49% | 8/12 | Fail |
| native | Peak allocated | -8.87% | 12/12 | Pass |
| native | Peak reserved | -3.03% | 12/12 | Pass |

## Per-pair results

Checkpoint → Storage with signed percent differences. Ground-truth distance errors use the same scoring support across both arms. Model inputs and reference hashes, seed, optimizer scope, packing counts and matched source orders were verified in the released evidence. Each completed arm had 384 active adapter tensors on every update, 192 packed frozen projections and 384 FP32 adapter factors.

| Room | Seed | Readout | Accuracy mm | Completeness mm | Warm s | Allocated MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| courtyard | 17 | supplied | 425.39 → 443.76 (+4.32%) | 342.89 → 356.42 (+3.95%) | 21.99 → 20.56 (-6.49%) | 6547.69 → 5986.09 (-8.58%) | 7270.00 → 7056.00 (-2.94%) |
| courtyard | 17 | native | 1543.38 → 1577.18 (+2.19%) | 1361.69 → 1356.35 (-0.39%) | 21.96 → 20.54 (-6.45%) | 6547.69 → 5986.09 (-8.58%) | 7270.00 → 7056.00 (-2.94%) |
| courtyard | 117 | supplied | 340.43 → 380.30 (+11.71%) | 268.15 → 306.64 (+14.36%) | 22.73 → 20.67 (-9.07%) | 6547.69 → 5986.09 (-8.58%) | 7170.00 → 7036.00 (-1.87%) |
| courtyard | 117 | native | 1578.44 → 1457.59 (-7.66%) | 1404.24 → 1286.02 (-8.42%) | 22.70 → 20.65 (-9.00%) | 6547.69 → 5986.09 (-8.58%) | 7170.00 → 7036.00 (-1.87%) |
| courtyard | 1017 | supplied | 278.36 → 367.63 (+32.07%) | 226.84 → 296.16 (+30.56%) | 22.01 → 20.47 (-6.97%) | 6547.69 → 5986.09 (-8.58%) | 7290.00 → 7036.00 (-3.48%) |
| courtyard | 1017 | native | 1597.23 → 1643.07 (+2.87%) | 1432.58 → 1471.50 (+2.72%) | 21.98 → 20.46 (-6.95%) | 6547.69 → 5986.09 (-8.58%) | 7290.00 → 7036.00 (-3.48%) |
| courtyard | 2017 | supplied | 396.07 → 446.72 (+12.79%) | 322.46 → 369.28 (+14.52%) | 20.74 → 20.70 (-0.18%) | 6547.69 → 5986.09 (-8.58%) | 7048.00 → 6994.00 (-0.77%) |
| courtyard | 2017 | native | 1456.37 → 1604.48 (+10.17%) | 1285.63 → 1427.20 (+11.01%) | 20.72 → 20.69 (-0.14%) | 6547.69 → 5986.09 (-8.58%) | 7048.00 → 6994.00 (-0.77%) |
| courtyard | 3017 | supplied | 394.33 → 380.43 (-3.53%) | 312.87 → 298.26 (-4.67%) | 21.23 → 21.65 (+1.97%) | 6547.69 → 5986.09 (-8.58%) | 7148.00 → 6996.00 (-2.13%) |
| courtyard | 3017 | native | 1437.44 → 1583.06 (+10.13%) | 1266.79 → 1416.84 (+11.84%) | 21.20 → 21.63 (+2.01%) | 6547.69 → 5986.09 (-8.58%) | 7148.00 → 6996.00 (-2.13%) |
| courtyard | 4017 | supplied | 474.75 → 374.62 (-21.09%) | 388.35 → 300.24 (-22.69%) | 21.20 → 20.99 (-1.02%) | 6547.69 → 5986.09 (-8.58%) | 7308.00 → 6994.00 (-4.30%) |
| courtyard | 4017 | native | 1446.46 → 1538.95 (+6.39%) | 1258.12 → 1339.33 (+6.46%) | 21.18 → 20.97 (-0.99%) | 6547.69 → 5986.09 (-8.58%) | 7308.00 → 6994.00 (-4.30%) |
| office/seq-02 | 17 | supplied | 20.38 → 19.90 (-2.38%) | 24.09 → 23.02 (-4.43%) | 23.38 → 21.97 (-6.02%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) |
| office/seq-02 | 17 | native | 23.94 → 23.62 (-1.30%) | 30.35 → 30.11 (-0.82%) | 23.35 → 21.95 (-6.00%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) |
| office/seq-02 | 117 | supplied | 27.88 → 22.04 (-20.94%) | 26.90 → 23.05 (-14.30%) | 23.05 → 22.43 (-2.65%) | 6879.68 → 6249.26 (-9.16%) | 7592.00 → 7338.00 (-3.35%) |
| office/seq-02 | 117 | native | 31.60 → 24.55 (-22.31%) | 36.89 → 30.61 (-17.04%) | 23.02 → 22.42 (-2.61%) | 6879.68 → 6249.26 (-9.16%) | 7592.00 → 7338.00 (-3.35%) |
| office/seq-02 | 1017 | supplied | 22.43 → 25.42 (+13.36%) | 24.49 → 25.21 (+2.92%) | 22.54 → 22.38 (-0.70%) | 6879.68 → 6249.26 (-9.16%) | 7592.00 → 7338.00 (-3.35%) |
| office/seq-02 | 1017 | native | 25.09 → 29.42 (+17.23%) | 31.99 → 34.37 (+7.46%) | 22.51 → 22.36 (-0.67%) | 6879.68 → 6249.26 (-9.16%) | 7592.00 → 7338.00 (-3.35%) |
| office/seq-02 | 2017 | supplied | 22.33 → 22.39 (+0.24%) | 23.12 → 25.72 (+11.24%) | 22.44 → 23.04 (+2.68%) | 6879.68 → 6249.26 (-9.16%) | 7612.00 → 7358.00 (-3.34%) |
| office/seq-02 | 2017 | native | 24.52 → 23.84 (-2.79%) | 30.60 → 29.87 (-2.37%) | 22.41 → 23.03 (+2.73%) | 6879.68 → 6249.26 (-9.16%) | 7612.00 → 7358.00 (-3.34%) |
| office/seq-02 | 3017 | supplied | 25.96 → 26.29 (+1.28%) | 27.27 → 26.36 (-3.35%) | 22.92 → 23.38 (+1.99%) | 6879.68 → 6249.26 (-9.16%) | 7612.00 → 7378.00 (-3.07%) |
| office/seq-02 | 3017 | native | 27.83 → 25.21 (-9.42%) | 32.26 → 31.21 (-3.26%) | 22.90 → 23.36 (+2.01%) | 6879.68 → 6249.26 (-9.16%) | 7612.00 → 7378.00 (-3.07%) |
| office/seq-02 | 4017 | supplied | 21.27 → 22.15 (+4.13%) | 23.59 → 25.91 (+9.82%) | 22.16 → 22.47 (+1.40%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) |
| office/seq-02 | 4017 | native | 22.65 → 23.20 (+2.41%) | 28.77 → 29.57 (+2.78%) | 22.14 → 22.46 (+1.43%) | 6879.68 → 6249.26 (-9.16%) | 7632.00 → 7338.00 (-3.85%) |

[Paired geometry figure](paired_geometry.png)

## Repeatability at seed 17

Previous pilot → current run for each arm, using the same input and seed. The earlier scores do not enter any current estimate. [Previous pilot](../tco_frontier_depth_checkpoint_paired_v1/README.md)

| Room | Arm | Supplied accuracy mm | Supplied completeness mm | Native accuracy mm | Native completeness mm | Native warm s |
| --- | --- | --- | --- | --- | --- | --- |
| courtyard | PackedDepthCheckpoint10 | 361.51 → 425.39 | 287.20 → 342.89 | 1463.85 → 1543.38 | 1295.75 → 1361.69 | 19.76 → 21.96 |
| courtyard | PackedStorage10 | 310.03 → 443.76 | 248.89 → 356.42 | 1547.02 → 1577.18 | 1376.77 → 1356.35 | 20.00 → 20.54 |
| office/seq-02 | PackedStorage10 | 26.07 → 19.90 | 26.27 → 23.02 | 27.86 → 23.62 | 33.67 → 30.11 | 21.67 → 21.95 |
| office/seq-02 | PackedDepthCheckpoint10 | 23.25 → 20.38 | 26.92 → 24.09 | 25.37 → 23.94 | 30.98 → 30.35 | 21.98 → 23.35 |

The following exploratory sensitivity omits the new seed-17 block and keeps the same statistic.

| Readout | Seed blocks | Accuracy Δ | Completeness Δ | Accuracy 95% upper | Completeness 95% upper |
| --- | --- | --- | --- | --- | --- |
| supplied | 5 | +1.84% | +2.76% | +14.05% | +13.20% |
| native | 5 | +0.07% | +0.74% | +10.00% | +8.82% |

## Run disposition

All scheduled runs are counted. Retry and OOM totals reflect model receipts that reached completion. The portable evidence keeps job status, seal hashes and failure stages when available.

| Room | Arm | Model outcomes | Scored | Allocation retries | OOMs | Depth backward |
| --- | --- | --- | --- | --- | --- | --- |
| courtyard | PackedDepthCheckpoint10 | 6 completed | 6 | 0 | 0 | 60 replays |
| courtyard | PackedStorage10 | 6 completed | 6 | 0 | 0 | 60 compressed |
| office/seq-02 | PackedDepthCheckpoint10 | 6 completed | 6 | 0 | 0 | 60 replays |
| office/seq-02 | PackedStorage10 | 6 completed | 6 | 0 | 0 | 60 compressed |

## Reproduce

The reducer uses the Python standard library. Use `--refresh-evidence` to verify and project the original sealed public queue before rendering. Drawing the static figure requires Matplotlib.

```powershell
python -X utf8 scripts/report_tco_depth_checkpoint_seed_repeat.py --write
python scripts/report_tco_depth_checkpoint_seed_repeat.py --plot
```
