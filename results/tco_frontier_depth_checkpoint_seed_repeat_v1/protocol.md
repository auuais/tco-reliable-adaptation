# PackedStorage10 and packed depth checkpointing across seeds

## Comparison

Repeat the [Office and Courtyard pilot](../tco_frontier_depth_checkpoint_paired_v1/README.md) with six fresh matched runs per method in each room. Use seeds 17, 117, 1017, 2017, 3017 and 4017. The first three are the project's historical replication seeds. The remaining three extend that list before observing the outcomes. Seed 17 is rerun in both arms. Its earlier pilot is contextual evidence and contributes no observations to this panel.

The 24 scheduled runs use the local RTX 3080, five views, the frozen room packets and camera priors, the same packed projection weights and ten full-scope adapter updates. Each room and seed receives both methods. Alternate the room running first and balance the method running first within each room. Check actual optimizer counts and paired source-view order. The process allocation cap is 8,960 MiB, each attempt has a 210-second occupied-time limit, and rental compute is zero. Retain failed attempts and state the denominator for each result.

## How to decide

For every room and seed, divide the PackedStorage10 error by the packed depth-checkpoint error, separately for accuracy and completeness. Both errors are ground-truth distances in millimetres. A ratio at or below 1.05 passes the practical margin. An improvement of any size passes. The supplied-camera readout is primary. Report the same decisions separately with model-estimated cameras.

Within each seed, average the two rooms' log ratios. Average those six seed values and exponentiate to obtain the equal-room paired geometric mean ratio. Compute a one-sided 95% upper bound by adding the 95th-percentile Student-t critical value with five degrees of freedom times the standard error of the six seed values before exponentiating. Treat the rooms as fixed. This is an approximate interval over seed variation on these rooms.

Report three conclusions for each camera readout. Show whether the two mean ratios meet the margin, whether both upper bounds meet it, and how many of the 12 matched room/seed pairs meet both individual margins. Report per-room effects and the raw error scale so that cancellation across rooms is visible. An incomplete panel cannot establish the planned full-panel result.

The primary memory check asks whether peak allocated GPU bytes are strictly lower for PackedStorage10 in every matched pair. Report reserved memory and warm reconstruction time separately. One speed observation per arm and seed also contains session timing variation. Compare the fresh seed-17 measurements with the prior pilot outside the primary analysis.
