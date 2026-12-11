# Do supplied cameras preserve the benefit of TCO's adapted depth?

This CPU replay follows the [matched frame-spacing study](../results/tco_matched_spacing_v1/README.md). Its lower-resolution TCO40 depth improved on the fixed center image while its five-view surface scored worse than frozen depth placed with the supplied cameras. This registration asks whether camera calibration, camera pose, or their combination explains that gap for the saved depths. Freeze this design on GitHub before opening predictions for this replay.

## Data and execution

Use the complete published roster at commit `a2aff278024649fc2a2ada075575de9829f0922d`. Each resolution contains four 7-Scenes recordings and the same three five-view windows per room (native strides 4, 20, 80, center 250). Replay *all* existing TCO10 and TCO40 endpoints. The 392 × 518 archive contains 7 TCO10 and 3 TCO40 endpoints. The 224 × 294 archive contains all 12 of each. Keep the original 14 full-resolution timeouts explicitly missing in every camera-swap comparison. Never substitute a partial optimization or a different resolution. No model inference or weight updates are needed. Run CPU-only with RunPod spend fixed at $0.

## Camera swaps on one saved depth

For each completed endpoint hold fixed the five saved axial-depth maps, pixel grids and view order. Let predicted and supplied cameras each contain intrinsics K and a world-to-camera pose (R,t). For an image pixel u and depth z, its reconstructed world point is R-transpose applied to (z K-inverse u minus t), using homogeneous image coordinates. In the table, poses always include both rotation and camera center.

| Readout | Intrinsics | Poses | Scale applied to saved axial depth |
| --- | --- | --- | --- |
| Native control | predicted | predicted | 1 |
| Supplied intrinsics only | supplied | predicted | 1 |
| Supplied poses only | predicted | supplied | camera-center distance ratio |
| Both supplied | supplied | supplied | same ratio as the poses-only arm |

Estimate one scale per window and saved depth source using the registered median ratio of pairwise supplied to predicted camera-center distances. Keep pairs with both baselines above 1e-6 and finite ratios, with at least two eligible pairs. An unobservable scale is reported for the affected arms. Never estimate it from reference depth, reconstruction errors, or the frozen arm's trajectory. Predicted and supplied coordinate frames have arbitrary global gauges. The pose swap therefore includes the conversion to supplied units. The intrinsics swap includes both focal lengths and the principal point.

The common reference at each raster/window is the original **FrozenSupplied** readout, with its own registered camera-derived scale. The both-supplied contrast isolates the value of the adapted depth readout *including its scale estimate*. Native versus both-supplied on a fixed adapted depth measures the camera/readout contribution. The two single swaps can interact. Their gains need not sum to the gain from swapping both.

## Scoring and checks

Reuse both upstream aligned point-cloud metrics in mm, the original GT-valid surface mask, seed 7, similarity alignment and rigid ICP at 0.1 m. Accuracy measures reconstructed-to-reference distance and completeness measures reference-to-reconstructed distance. Geometry generation must use only depth, cameras and camera-derived scale. Reference geometry enters only during scoring. Use the original CPU container and seal results per source. Verify original file and decoded-array identities against the published evidence and receipts. Check the two corner reconstructions against the archived native and both-supplied clouds and record numerical differences. Replay the archived frozen-supplied and native scores as controls. Investigate any parity discrepancy before interpreting a result. Never select a camera/scale rule by its score.

## Predefined comparisons

- For every window, optimizer horizon and readout report absolute accuracy and completeness and the respective percentage gain `100 × (1 − swap_error / FrozenSupplied_error)`. A positive value means less error. Primary endpoint pair: **both-supplied TCO depth versus FrozenSupplied**, separately for TCO10 and TCO40 at each resolution. Report counts improving both errors, and counts exceeding 5% worsening on each.
- Score both single swaps and native on identical windows. For each, also show the paired gain versus native TCO at the same horizon and raster. Where effects disagree by endpoint or change with spacing, show the per-room figures rather than choosing one endpoint.
- At 224 × 294 average the per-window gains equally by room and stride. At 392 × 518 report conditional means by stride with exact denominators and individual rooms. Any pooled available-window number is descriptive and must say which windows contributed. Direct TCO10 versus TCO40 comparisons require matching cases. Report resolution-specific results and retain the original completion ledger.
- Four historically exposed rooms, a single optimizer seed and evaluation after alignment limit generalization. This study evaluates supplying the benchmark cameras at readout; it does not measure sensor noise, causal effects of training losses, or independent site replication.
