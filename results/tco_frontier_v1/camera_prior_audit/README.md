# Camera priors and predicted camera geometry

The five supplied camera packets reproduce their public-data preprocessing. The prepared files and the model packets have identical world-to-camera extrinsics in all five windows. The largest intrinsic difference in this replay was 0.0000153 pixels, from floating-point rounding in 7-Scenes. Courtyard and Electro matched exactly. The audit used all five frozen VGGT references and 32 available adapted runs from the three-pair forty-update release. It retained the registered timeout and unreleased rows. [Per-frame source hashes, camera values and scores](pilot_03.json) · [Paired release](../forty_step/pairs_03.json)

## Courtyard differs from Electro

Pair rotations show that the predicted Courtyard camera rig is difficult before adaptation and after ten updates. Forty updates greatly reduce the rotation discrepancy in the available seed. The packed forty-update run still disagrees more with the supplied camera centres. These measurements compare the model to its supplied calibration using the five identical frames.

| Courtyard arm | Seeds | Median relative rotation error | Median camera-local baseline direction error | Median centre-aligned baseline direction error | Worst absolute baseline length error after scaling |
|---|---:|---:|---:|---:|---:|
| Frozen VGGT | Identical camera output over 3 | 92.92° | 10.27° | 23.56° | 173.57% |
| Full10 | 3 | 62.78° | 13.35° | 8.32° | 58.92% |
| PackedStorage10 | 3 | 64.30° | 15.65° | 7.88° | 54.32% |
| Full40 | Seed 17 | 3.79° | 3.11° | 2.01° | 22.36% |
| PackedStorage40 | Seed 17 | 1.69° | 9.77° | 5.75° | 50.65% |

Rows with three distinct predictions report the median of the per-seed statistics. For the last column, this means the median of each seed's largest pair error. For seed 17, camera-centre position RMSE after scaling and rotation was 0.281 m in Full40 and 0.429 m in PackedStorage40. PackedStorage40 underestimated the supplied distance between frames 10 and 15 by 50.65% after scaling. Its fitted multiplier for final depths fell to 6.904 from the common starting estimate of 10.737. Full40 ended at 9.257. The packed final prediction had relative focal errors of −0.10% and +0.64% in median across views. The model's principal point is fixed at the image centre by its parameterization. The largest Courtyard discrepancy from supplied calibration is 4.24 pixels horizontally and 0.69 pixels vertically. [Predicted and supplied camera pairs](pilot_03.json)

At seed 17 on Electro, the median relative rotation error was 0.93° for Full40 and 0.84° for PackedStorage40. The median camera-local direction error was 1.56° and 0.66°, respectively. The corresponding camera-centre position RMSE was 0.120 and 0.047 m, with nearly identical depth multipliers of 7.577 and 7.583. Surface distances improved in the packed case. The two scenes exhibit different camera and depth behavior at the same update budget. [Electro camera geometry and sealed scores](pilot_03.json)

## The input resize changes horizontal calibration slightly

The released loader rounds the output height to a multiple of 14, resizes the image to the two resulting dimensions, and then uses the larger of the two resize factors for both rows of the intrinsic matrix. The vertical factor is larger in the audited windows. Relative to scaling each intrinsic matrix row with its corresponding image dimension, the supplied horizontal focal length is 1.34–1.47% higher and $c_x$ is 3.47–3.81 pixels larger on Courtyard. The discrepancy is comparable on Electro at 1.35–1.42% and 3.52–3.69 pixels. The corresponding three 7-Scenes windows each show 0.90% and 2.34 pixels. Every matched arm received the same packet. This is a shared preprocessing discrepancy that could interact with optimization. A controlled experiment would be needed to attribute any of the Courtyard surface gap to it. [Pinned resize implementation](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/datasets/utils/cropping.py) · [Per-frame resize factors](pilot_03.json)

## How priors enter adaptation and scoring

All the Full and PackedStorage arms render with predicted camera poses and intrinsics during adaptation. The supplied calibration contributes to pose and intrinsic supervision. At readout, the native endpoint uses the final predicted cameras. The two supplied-camera endpoints both use the exact same supplied cameras and final predicted depth. Their sole difference is whether the camera-centre depth multiplier comes from the starting or final predictions. [Production path](../../../scripts/run_tco_fixed_camera.py)

On Courtyard at seed 17, changing the packed forty-update output to the starting multiplier improved accuracy error from 974.88 to 892.93 mm and completeness error from 803.04 to 743.92 mm. Under that same starting-multiplier policy, Full40 achieved 479.67 and 393.19 mm. The gap that remains under a matched multiplier policy and identical supplied cameras calls for studying the adapted depth and the preceding trajectory. The camera geometry comparison establishes disagreement with the supplied rig. Checking the physical accuracy of that rig would require independent cross-view observations. [Seed-matched depth-scale scores](../forty_step/courtyard_scale_01.json)

## Same-pixel depth exposes conflicting view scales

In a post hoc diagnostic at seed 17, we compared the network's axial depth with reference axial depth at the same 2,000 valid pixels per view. The same pixels were used for frozen VGGT, Full40 and PackedStorage40. This measurement uses the sealed raster correspondence and does not place network predictions with predicted camera poses or align point clouds. Each arm in a scene uses the same starting multiplier in the table. Median ratios above one mean that depths are too large. [Per-frame and group depth results](axial_depth_seed17.json)

| Courtyard arm | Frames 0, 5, 10 depth/reference | Frames 15, 20 depth/reference | Starting-scale MAE, all five views | MAE after independent oracle scale per view |
|---|---:|---:|---:|---:|
| Frozen VGGT | 0.991 | 0.796 | 1,015 mm | 117 mm |
| Full40 | 1.250 | 0.882 | 1,240 mm | 112 mm |
| PackedStorage40 | 1.430 | 0.813 | 2,054 mm | 124 mm |

The first three views become too deep and the last two remain too shallow. Packing amplifies this conflict at 40 updates. Switching to the model's final multiplier brings the packed ratios to 0.919 and 0.523, which increases the underestimation in the last two views. The oracle uses one reference-fitted multiplier per view, so its residual measures the remaining depth-shape error. It removes most of the absolute-error gap between Full40 and PackedStorage40. The packed result still has greater residual error on the last two views, 239 mm versus 202 mm. [Per-frame and group depth results](axial_depth_seed17.json)

On Electro the two methods' depths are too large by similar proportions across the views under the common starting multiplier. The scene median ratios are 1.361 and 1.365. Their own final multipliers bring these ratios to 0.986 and 0.989, with MAEs of 132 and 111 mm. Thus a single scale works much better there. An error in predicted camera placement at final readout cannot account for the measured Courtyard depth ratios. Camera-dependent adaptation could still affect how the depth predictions got there. This is a two-scene, one-seed diagnostic on exposed inputs, with group definitions chosen after inspecting Courtyard. [Per-frame and group depth results](axial_depth_seed17.json)

Run `python -B scripts/audit_tco_frontier_camera_priors.py --pairs 3 --publish` from the repo with the same locally archived payloads. Replace `3` with a later committed forty-update pair milestone to extend coverage. The command verifies source hashes and computes camera geometry on the CPU. It joins existing surface scores and did not use extra GPU or rental compute. [Replay](../../../scripts/audit_tco_frontier_camera_priors.py)

Run `python -B scripts/audit_tco_frontier_forty_axial_depth.py` from the same checkout to replay the axial-depth audit. It ran below normal priority with one CPU numerical thread and used no model inference or surface scoring. [Axial-depth replay](../../../scripts/audit_tco_frontier_forty_axial_depth.py)
