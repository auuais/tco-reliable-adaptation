# PackedStorage10 supplied-camera readout experiments

## Design

Dense axial consensus uses final PackedStorage10 depth and the supplied external pose and intrinsic calibration for each of the five images. Each pixel requires reciprocal reprojection and at least two corroborating donor depths. Where supported, the rule takes a bounded step toward the donors' median axial depth in log space. Every pixel stays in the supplied point map. An earlier sparse consistency diagnostic operated on sampled point sets and selected between existing maps. A separate forty-step experiment applied centered SIFT per-view scales and worsened Electro. The dense candidate uses Packed's own depth as the donor and query in a single simultaneous update. [Frozen protocol](protocol.json) ? [Model-only seal](model_only.json) ? [Previous sparse diagnostic](../../docs/FROZEN_CROSS_VIEW_SUPPORT.md) ? [Previous SIFT result](../tco_frontier_v1/forty_step/sift_view_scale/SURFACE_RESULTS.md)

The follow-up isolates the final metric multiplier after crossed readouts implicated it in Pumpkin and Red Kitchen. Among each subset of four views selected by omitting one of five cameras, it fits the positive scale that minimizes squared pair-distance discrepancies between the Packed predicted and supplied camera centres. The median of the five fits sets the multiplier, with the existing scale used when any fit is degenerate. Algebraically the replay scales the original supplied points around the calibrated camera centres. The archived median-ratio policy and the previously tested starting/final-scale selector are distinct rules. [Frozen follow-up protocol](../tco_packed_loo_trajectory_scale_v1/protocol.json) ? [Model-only seal](../tco_packed_loo_trajectory_scale_v1/model_only.json) ? [Previous scale selector](../tco_frontier_v1/scale_choice/README.md)

The success rule requires at least 1% lower equal-scene mean error versus PackedStorage10 in both directions in both datasets, no increase in scenes with either error more than 5% above Full10, no degradation above 2% versus Packed in scenes already within 5% of Full10 in both errors, and a median incremental CPU readout of at most one second. Both screens use the same ten previously evaluated scenes at seed 7 and apply the rule independently. Both freeze their methods and model-only predictions before opening reference files for the new candidate's scoring.

## Replay and evidence

All readout changes use the same supplied camera input and every pixel in the archived scoring population. Each score first reproduces the unmodified Packed result within 0.02 mm, then evaluates the candidate using the registered similarity fit, 0.1 m rigid ICP and bidirectional mean nearest-neighbor distance. The evaluator runs on Windows CPU with Open3D 0.15.1. Three Full10 geometry controls come from NVIDIA A40 recoveries after local timeouts. The other seven Full10 and all Packed depth sources come from the local RTX 3080. Those sources are joined by seed, ordered input hash and reference hash. [Transfer reporter](../../scripts/report_tco_ten_transfer_210.py) ? [Dense candidate code](../../scripts/tco_packed_depth_consensus.py) ? [Dense replay](../../scripts/run_tco_packed_depth_consensus.py) ? [Scalar candidate code](../../scripts/tco_packed_loo_trajectory_scale.py) ? [Scalar replay](../../scripts/run_tco_packed_loo_trajectory_scale.py)

The model-only seals record single-thread CPU wall time on in-memory inputs during ordinary host activity. Dense timing includes 20 reprojections and the ray update. Scalar timing includes all scalar fits and a full FP32 ray update for archive replay. Each timing excludes file reads, GPU model run and reference evaluation. Both screens reuse saved model tensors and incurred USD 0 rental spend. The dense model-only run logged a NumPy invalid-multiply warning for out-of-view reprojections. The finite-vote and reprojection checks reject those samples, and the scorer verified finite point maps with unchanged reference support.

## Outcomes

Neither candidate passed the frozen rule. Dense consensus slightly lowered mean accuracy error and increased mean completeness error in both datasets. The scalar fit improved both scene-mean errors in both datasets and cleared two 7-Scenes flags. Its mean gains missed the 1% requirement in either direction on ETH3D, and its Playground regression exceeded the good-scene guard. The screens ended after the ten paired replays.

| Method | Dataset | Mean accuracy / completeness vs Packed | Mean accuracy / completeness vs Full10 | Scenes over 5% vs Full10, Packed to candidate | Good-scene guard failed |
| --- | --- | ---: | ---: | ---: | --- |
| Dense consensus | 7-Scenes | -0.071% / +0.220% | +1.920% / +3.178% | 3 to 3 | None |
| Dense consensus | ETH3D | -0.090% / +1.112% | +1.490% / +2.627% | 1 to 2 | Facade |
| LOO scale | 7-Scenes | -0.948% / -1.217% | +1.016% / +1.650% | 3 to 1 | None |
| LOO scale | ETH3D | -0.281% / -0.263% | +1.318% / +1.237% | 1 to 1 | Playground |

Median additional CPU time was 0.519 s for dense consensus and 18.56 ms for LOO scale, including the full ray update. The five scalar fits took 0.469 ms at the median. Maximum baseline replay discrepancies were 4.8e-12 mm and 4.8e-12 mm, respectively. Both candidates preserved every archived reference support count. [Dense results](results.json) · [LOO results](../tco_packed_loo_trajectory_scale_v1/results.json)

All surface cells report **accuracy / completeness in mm**, with lower values preferred.

| Dataset | Scene | Full10 | PackedStorage10 | Dense consensus | LOO scale |
| --- | --- | ---: | ---: | ---: | ---: |
| 7-Scenes | chess/seq-03 | 16.319 / 19.964 | 16.951 / 21.585 | 16.900 / 21.831 | 16.977 / 21.581 |
| 7-Scenes | heads/seq-01 | 13.739 / 14.523 | 13.353 / 13.390 | 13.351 / 13.397 | 13.321 / 13.383 |
| 7-Scenes | pumpkin/seq-01 | 26.142 / 27.255 | 26.794 / 29.134 | 26.794 / 29.133 | 26.104 / 28.146 |
| 7-Scenes | redkitchen/seq-03 | 37.015 / 32.367 | 38.685 / 34.075 | 38.674 / 34.015 | 37.843 / 33.181 |
| 7-Scenes | stairs/seq-01 | 34.007 / 64.536 | 34.652 / 65.966 | 34.649 / 66.025 | 34.689 / 65.963 |
| ETH3D | delivery_area | 142.047 / 145.913 | 137.618 / 141.912 | 137.618 / 141.912 | 131.901 / 136.986 |
| ETH3D | facade | 407.181 / 273.691 | 404.389 / 272.967 | 403.944 / 283.203 | 409.152 / 274.199 |
| ETH3D | kicker | 27.225 / 25.477 | 29.282 / 27.505 | 29.264 / 27.481 | 29.149 / 27.368 |
| ETH3D | office | 31.257 / 28.810 | 32.566 / 30.195 | 32.476 / 30.768 | 32.496 / 30.177 |
| ETH3D | playground | 238.147 / 227.796 | 238.076 / 222.629 | 238.076 / 222.629 | 243.421 / 227.672 |

Dense consensus moved 0 to 22.91% of raster points across scenes and 2.61% in Kicker, where both errors improved by under 0.1% versus Packed. Facade completeness increased 3.75%, and Office became a new scene over the Full10 threshold. LOO scale lowered Pumpkin accuracy and completeness by 2.58% and 3.39% and Red Kitchen by 2.18% and 2.62%, while increasing Playground by 2.24% and 2.27%. Kicker and Chess stayed above the Full10 error threshold in at least one direction after each intervention.

The unchanged LOO scale also underwent a separate descriptive seed-7 replay across six ARKitScenes and six Hypersim sites. It increased mean accuracy error versus Packed on both datasets and added a Hypersim threshold flag. [External portability replay](../tco_packed_loo_external_seed7_v1/README.md)
