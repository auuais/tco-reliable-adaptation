# How does frame spacing change the value of TCO?

Registration for a local RTX 3080 experiment. The audit found a large difference between official 7-Scenes and short video windows on six datasets. These cohorts differ in scene, motion, frame selection and training settings. Here the same recording supplies all three spacings, the same central RGB image and the same number of views. The primary question is whether 40 updates add more reconstruction accuracy or completeness over frozen depth with supplied cameras when the four surrounding images are farther apart in time.

## Frames and prior exposure

Use one block in each of Office/07, Pumpkin/01, RedKitchen/03 and Stairs/01, in this order. These are four different rooms with locally available dense frames and public RGB-D references. Office/07 is a known difficult recording in earlier official-frame tests. All four recordings appeared in previous work. This is a within-recording mechanism pilot with selected rooms and one center per room. It cannot estimate performance on unseen sites.

| Window | Source indices in chronological input order |
| --- | --- |
| Short, stride 4 | 242, 246, 250, 254, 258 |
| Medium, stride 20 | 210, 230, 250, 270, 290 |
| Long, stride 80 | 90, 170, 250, 330, 410 |

Use the same registered RGB-D preprocessing, real camera poses and intrinsics, 392 × 518 raster and frame order for all arms. Record original IDs and input hashes before inference. Ground-truth depth, valid masks and surfaces belong to the evaluator. Describe realized motion using camera-center distances and relative camera rotations. Any ground-truth-based overlap or depth statistic is an explanatory diagnostic and cannot enter adaptation or data selection. Frame stride measures time separation in the source sequence. Camera motion can reverse.

For this controlled comparison, register the raw depth to nominal RGB calibration (525 px focal length at 640 × 480), resize the RGB image and corresponding intrinsics to the model raster, and project the released near-orthogonal camera rotations onto SO(3). Apply the same poses and calibration in the reference reconstruction. These choices differ from the upstream official-frame loader's approximate 554 px calibration and its crop. Direct comparisons to earlier official-frame scores therefore include a preprocessing difference. The input preparation records the original file and decoded packet hashes.

## Four comparisons

1. **FrozenVGGT.** Infer depth and cameras from RGB in a single frozen VGGT forward. Unproject depth with those predictions.
2. **FrozenSupplied.** Reuse precisely the same depth. Estimate one scene scale from the median ratio of supplied to predicted pairwise camera-center distances, then unproject using the supplied intrinsics and poses. Both frozen results share the forward cost. Report unobservable scales separately.
3. **TCO10.** Use the repository's ordinary uncompressed full-decoder LoRA implementation, starting from the pinned checkpoint. Apply ten Adam updates with supplied pose and calibration priors, then unproject the resulting depth using its predicted cameras.
4. **TCO40.** Start fresh from the same checkpoint and seed, use the same ordinary implementation and apply forty updates. Score its predicted-camera depth readout.

Use seed 7, rank 4, alpha 16, learning rate 0.0003 and the same compatibility and camera losses in both adaptation arms. The registered checksum pins the checkpoint and container. The existing local full-decoder worker manages intermediate tensor lifetimes and placement for the 10 GiB card. Its recorded update count and trainable scope must match each arm. This protocol characterizes the local implementation. Scores on the earlier strict A40 execution provide external context only.

## Scoring, timing and missing results

The primary endpoints are the two upstream directed nearest-neighbor distances against the valid reference point cloud, in mm, after the benchmark similarity alignment and rigid ICP with a 0.1 m threshold. Score all five views with the same geometry, metric code and reference support within a window. Accuracy measures the distance from reconstructed points to the reference. Completeness measures the distance from reference points to the reconstruction.

For each endpoint compute gain in percent as `100 × (1 − candidate_error / reference_error)`. The **primary contrast** is TCO40 versus FrozenSupplied, long gain minus short gain, in percentage points. Give the result for each recording and the arithmetic mean across recordings with both gains available. Positive values mean a larger adaptation benefit at long spacing. Report the medium level, TCO10, the incremental effect of updates 11–40, and each method versus FrozenVGGT as secondary comparisons. Show the absolute errors too. Record how often either error increases by more than 5%. With four recording blocks and one seed, use counts and ranges for interpretation.

As a secondary control, score the identical central image separately. On the fixed valid positive reference-depth pixels of frame 250 compute median absolute log axial-depth error after subtracting the median log-depth ratio. This measures shape after removing one scalar scale. Report valid coverage and any unavailable result. The two frozen readouts share depth shape. The five-view primary endpoint also measures changes in the observed surface as the four context images change.

Run one local GPU job at a time with fresh model state per adaptation arm. The 12 frozen jobs yield 24 readouts. The 24 adaptation jobs yield another 24. Rotate spacing order across recordings and alternate the adaptation-arm order. Log completed updates, synchronized warm time, occupied wall time, peak allocated GPU memory, deadline status, and CPU scoring separately. A shared frozen forward is charged once when both readouts are produced. Publish all 48 logical statuses.

Use an 8.75 GiB process allocation cap and a 210-second occupied deadline per physical job, including 30 seconds reserved for teardown. A timeout or OOM is a resource outcome. Preserve the attempt and continue the roster. A launch, file-transfer or scorer fault may be repaired with unchanged scientific settings, retaining the original status. Keep all available scores, show paired denominators and identify which conditions were censored. The missing cases can change the conclusion. No RunPod allocation.

The [machine-readable design](../manifests/tco_matched_spacing_v1.json) records the fixed settings. The [earlier source-spacing study](SOURCE_FRAME_SPACING.md) used different recordings, frame combinations and interventions. The [audit evidence](../results/independent_review_2026_12/README.md) gives the frozen and prior-aware readouts that motivated this comparison.
