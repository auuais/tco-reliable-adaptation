# Leave-one-camera-out scale portability replay

This descriptive replay applies the same five leave-one-camera-out least-squares fits used in the ten-scene intervention to all six ARKitScenes sites and six Hypersim sites at seed 7. The original ten-scene decision remains failed. The external reconstruction receives only the saved PackedStorage10 data and supplied calibration. The roster, scale formula and model-only outputs were sealed before candidate reference scoring. [External protocol](protocol.json) ? [Model-only seal](model_only.json) ? [Original intervention and results](../tco_packed_depth_consensus_v1/README.md) ? [Replay code](../../scripts/run_tco_packed_loo_external_seed7.py)

Nine Full10 geometry controls are local RTX 3080 outputs, five for ARKitScenes and four for Hypersim. Three existing NVIDIA A40 recoveries supply geometry for the original local timeouts. The comparison retains the RTX 3080 statuses and also reports the same-device subset separately. No model was rerun and no rental spend was incurred in this analysis. [Original registration](../../manifests/tco_ten_fresh_fixed_v1.json) ? [Original signed scores](../tco_ten_fresh_fixed_v1/fresh_rows.json) ? [A40 recovery scores](../tco_ten_fresh_fixed_v1/cuda_recovery/0516ebb24052439e837c52b5649aab75/surface.json)

Two scoring-ledger fixes were recorded before any scores were read from new references. The first recognizes timeout rows recorded only in the native ledger. The second replays the unchanged Packed baseline when an independent rescore was absent from the signed archive. Both retain the original method, roster, model-only seal, score definition and 0.02 mm baseline reproduction tolerance. [Timeout ledger fix](scorer_amendment.json) ? [Baseline ledger fix](scorer_amendment_02.json)


## Outcomes

| Dataset | Mean accuracy / completeness vs Packed | Mean accuracy / completeness vs Full10 | Mean vs same-device Full10 | Scenes over 5% vs Full10, Packed to LOO |
| --- | ---: | ---: | ---: | ---: |
| ARKitScenes | +0.457% / +1.474% | -6.584% / -5.107% | -9.489% / -6.829% (5/6) | 2 to 2 |
| Hypersim | +1.208% / -0.374% | +1.651% / +1.149% | +6.485% / +5.563% (4/6) | 2 to 3 |

The fit increased accuracy and completeness errors versus Packed at ARKitScenes 382321 by 3.88% and 9.20%. On Hypersim ai_003_007, accuracy worsened by 9.19%, creating a new scene above the 5% threshold against Full10. Median incremental single-thread CPU time was 19.35 ms including ray update, and 0.484 ms for the scalar fits alone. The largest reproduced Packed discrepancy was 5.42e-05 mm, inside the 0.02 mm tolerance. [All paired scores and flags](results.json)

Each surface entry reports **accuracy / completeness in mm**.

| Dataset | Site | Full10 device | Full10 | PackedStorage10 | LOO scale | LOO change vs Packed |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| ARKitScenes | 381879 | NVIDIA A40 | 22.958 / 35.219 | 24.759 / 36.463 | 24.782 / 36.454 | +0.092% / -0.025% |
| ARKitScenes | 381888 | RTX 3080 | 13.346 / 29.195 | 13.714 / 29.285 | 13.719 / 29.274 | +0.032% / -0.039% |
| ARKitScenes | 381893 | RTX 3080 | 8.651 / 13.532 | 8.540 / 12.912 | 8.543 / 12.917 | +0.035% / +0.033% |
| ARKitScenes | 382319 | RTX 3080 | 8.653 / 7.052 | 3.308 / 2.501 | 3.309 / 2.504 | +0.020% / +0.137% |
| ARKitScenes | 382320 | RTX 3080 | 3.865 / 2.694 | 3.399 / 2.442 | 3.354 / 2.431 | -1.316% / -0.469% |
| ARKitScenes | 382321 | RTX 3080 | 1.819 / 1.838 | 2.206 / 2.431 | 2.292 / 2.654 | +3.878% / +9.203% |
| Hypersim | ai_003_007 | RTX 3080 | 33.359 / 21.971 | 33.703 / 22.494 | 36.801 / 22.329 | +9.192% / -0.734% |
| Hypersim | ai_005_001 | RTX 3080 | 40.465 / 22.245 | 39.926 / 21.867 | 40.013 / 21.812 | +0.220% / -0.254% |
| Hypersim | ai_008_005 | NVIDIA A40 | 18.463 / 11.721 | 17.736 / 11.376 | 17.653 / 11.326 | -0.467% / -0.443% |
| Hypersim | ai_010_003 | RTX 3080 | 111.028 / 78.911 | 124.529 / 89.621 | 124.562 / 89.707 | +0.026% / +0.095% |
| Hypersim | ai_011_007 | NVIDIA A40 | 9.085 / 7.443 | 8.006 / 6.543 | 8.027 / 6.551 | +0.254% / +0.130% |
| Hypersim | ai_013_010 | RTX 3080 | 8.125 / 6.371 | 8.666 / 7.011 | 8.495 / 6.938 | -1.976% / -1.041% |
