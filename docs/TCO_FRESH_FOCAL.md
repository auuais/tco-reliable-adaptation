# Which camera intrinsics matter for TCO40 on fresh five-view windows?

The earlier [camera-swap replay](../results/tco_spacing_camera_swaps_v1/README.md) found a large gain from replacing TCO40's final intrinsics at 224 × 294. That intervention changed both focal lengths and the principal point. This prospective experiment separates their effects and tests new frames at both 392 × 518 and 224 × 294 (height × width). The primary comparison is TCO40 depth placed using supplied focal lengths versus frozen VGGT depth placed using the supplied cameras.

## Frames and models

Use six Microsoft 7-Scenes recordings: Chess/05, Fire/04, Heads/01, Office/09, RedKitchen/14 and Stairs/04. None was in the preceding camera-swap panel. Chess, Fire and Heads are physical rooms absent from that panel. Prior studies have used 7-Scenes, including some of these recordings. Each recording contributes one stride-20 and one stride-80 five-view window at different source frames. Check disjoint source frame IDs, seal the 12 chronological windows and use exactly the same original files at both resolutions. Frame spacing balances the range of context here; the centers differ, so a stride contrast also changes image content.

| Recordings | Stride-20 source IDs | Stride-80 source IDs |
| --- | --- | --- |
| Chess/05, Heads/01, RedKitchen/14 | 125, 145, 165, 185, 205 | 175, 255, 335, 415, 495 |
| Fire/04, Office/09, Stairs/04 | 295, 315, 335, 355, 375 | 5, 85, 165, 245, 325 |

The order balances which stride receives the early center. Both center choices fit the shortest locally available recording, with a five-frame margin at the left edge. All 60 recording-qualified source IDs are distinct within this roster.

Make packets directly from the raw sources with the earlier nominal 525 px RGB camera calibration, half-pixel resize convention, registered depth and SO(3)-projected poses. For each window and raster, run one frozen RGB VGGT forward and one fresh ordinary, uncompressed TCO40 adaptation with the existing checkpoint and workers. Register seed 7, 40 full-decoder LoRA updates, rank 4, alpha 16 and learning rate 0.0003. TCO receives the supplied camera priors during adaptation. The factorial intervention changes only the final projection. Save the axial depth, cameras, native point map and execution receipts. GPU input packets contain RGB and allowed camera priors. GT depths and masks are reserved for the CPU evaluator.

## Five scored readouts per completed window

| Readout | Depth | Focal lengths (fx, fy) | Principal point (cx, cy) | Pose |
| --- | --- | --- | --- | --- |
| FrozenSupplied, common reference | Frozen VGGT | Supplied | Supplied | Supplied |
| TCO40 native, control | Adapted | Predicted | Predicted | Predicted |
| TCO40 focal only | Same adapted depth | Supplied | Predicted | Same predicted pose |
| TCO40 principal point only | Same adapted depth | Predicted | Supplied | Same predicted pose |
| TCO40 both | Same adapted depth | Supplied | Supplied | Same predicted pose |

Use the unchanged per-view pinhole unprojection and keep the predicted depth scale and extrinsics identical across all four adapted arms. Only the specified entries of K may change. FrozenSupplied uses the original median ratio of supplied to predicted camera-center distances to put frozen depth in the supplied trajectory's units. Verify zero skew, the homogeneous matrix row, source/camera/point-map hashes, native reconstruction parity and common mask support.

The VGGT decoder puts the principal point at the raster center. Under the supplied calibration the expected displacement is only about 0.132 pixels at 392 × 518 and 0.380 pixels at 224 × 294. Report the observed difference in pixels and the focal ratios separately. This design measures the value of correcting the small observed principal-point discrepancy; cameras with large off-center principal points require an independent test.

## Endpoints and analysis

Score five-view upstream aligned point-cloud accuracy and completeness errors, in mm, with the original similarity alignment, rigid ICP at 0.1 m and GT-valid masks. The scorer uses the same seed and pixel support for every arm within a window. Store per-window absolute errors, timing scope, source receipts and validation checks.

1. For each readout and endpoint compute `100 × (1 − candidate_error / FrozenSupplied_error)`. Positive means less error. Report accuracy and completeness separately, counts improving both, and counts worsening by more than 5%. Give every window its own result.
2. For the two focal-bearing arms, report the paired difference between both and focal only on the common denominator above. Also compare principal point only with native, and focal only with native on the same saved depth. Show the distribution across rooms as well as the average so a single recording cannot hide opposite effects.
3. For each raster, show completed/registered counts, per-stride results and the equal-window mean over available windows. Also report room-balanced means if coverage becomes uneven. Flag any cross-resolution comparison that uses different windows; use the shared completed window IDs for any paired comparison between rasters. Keep original resource failures in the ledger. The lower-resolution panel has its own baseline.
4. Six rooms and one optimizer seed limit generalization. The main question is whether focal-only beats the strong frozen supplied-camera reference on fresh windows, and how much incremental benefit adding the principal point provides. A numerical gain on one endpoint does not imply the other improved.

## Resource policy

All GPU work runs serially on the local RTX 3080 with the established 8.75 GiB process allocation cap. The first attempt has a 210-second occupied ceiling including 30 seconds reserved for teardown. Frozen and adapted runs start from fresh state, and CPU scoring is kept out of GPU timing. A failed full-resolution TCO40 endpoint is missing unless the user explicitly authorizes a separately labeled local completion retry. Preserve first-pass status and report any recovered cohort separately. Never select a retry by quality. No rental GPU or cloud expenditure.
