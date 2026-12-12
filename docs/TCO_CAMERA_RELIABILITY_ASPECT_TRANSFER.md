# Does focal aspect repair transfer without another model pass?

This addendum fixes the aspect repair and comparisons before scoring it on these panels. The recipe was identified on the 12 fresh 224 × 294 7-Scenes windows. They remain the development panel and are excluded from the new transfer results. The replay uses cached predictions and head outputs. It authorizes no new model runs or rental spending.

## Locked comparisons

| Panel | Registered denominator | Exposure and source |
| --- | ---: | --- |
| Earlier 7-Scenes, 224 × 294 | 12 | All 12 windows in the earlier spacing manifest. They supplied published camera-swap comparisons. This is an exposed replication. |
| Fresh 7-Scenes, 392 × 518 | 12 | Identical source frames to the 224 × 294 development panel. Stairs/04 at stride 20 already had standard-raster native and supplied-focal results. Preserve that original anchor and first-pass statuses. Read the remaining windows from the registered local/A40 recovery, with hardware visible per row. This tests a raster change within known windows. |
| Held-out policy panel | 6 | All three presealed ARKitScenes groups and all three presealed Hypersim groups. Reuse each clean frozen and clean TCO40 prediction. These sites were selected for the prior policy experiment. This is a secondary endpoint on that fixed panel. |

For the fresh standard-raster panel, use the original successful prediction first, then the first registered eligible local recovery, then the registered A40 recovery with a verified matching A40 anchor. Keep duplicate hardware anchors as separate diagnostics. Apply the same prediction to all adapted readouts for a given window. Keep the historical frozen/supplied comparator even where adapted inference ran on A40, and label hardware. Report partial coverage and all unavailable or ineligible windows by reason. No replacement windows.

## Projection and eligibility

Use adapted axial depth, adapted extrinsics, adapted principal point and adapted vertical focal `fy` throughout. Modify only horizontal focal, setting `fx = fy × r`. For 7-Scenes, the source camera model has square pixels. Given the registered axis-specific half-pixel resize from 640 × 480 to W × H, set `r = (W/640)/(H/480)`. This is 0.984375 at 224 × 294 and about 0.99107 at 392 × 518. These are fixed geometry factors.

For the six policy sites, define `r` per view from publisher camera metadata and the locked input sampling transform. With ARKitScenes, use the released native camera calibration focal ratio `fx_native/fy_native` and multiply by the packet's effective resize ratio `sx/sy` after confirming the original calibrated grid. With Hypersim, derive the ratio from the diagonal central derivative of the publisher's native rectilinear ray-to-pixel projection and multiply by the packet's resize ratio `sx/sy`. The recorded rectification zoom is uniform and cancels. These arms use a dimensionless publisher-camera aspect and the adapted vertical focal. The physically square-pixel source assumption is specific to the two 7-Scenes panels.

Eligibility is decided on the model input side alone. Require pinned publisher calibration and transform provenance, finite positive diagonal focal scales, a supported zero-skew rectified output mapping, and agreement between the camera aspect reconstructed from metadata and the sealed prepared input aspect within relative tolerance `1e-5` for every view. A clean completed and sealed frozen/adapted pair is then required to score. Record the reason if metadata, transform closure, or prediction is unavailable. Reference RGB-D labels, reconstruction errors, model confidence and the policy trigger never select sites or estimate `r`. No fallback assumption for an unknown aspect.

## Evaluator and reporting

For each completed eligible pair, use the original fixed reference, GT-valid support, seed, dataset evaluator, and similarity alignment with 0.1 m rigid ICP used by the cached panel. Compare four readouts on every scored window: frozen VGGT depth placed with supplied cameras and the existing camera-derived scale, native TCO40, TCO40 with both supplied focal lengths and native extrinsics/principal point, and the aspect repair. Save prediction and reference hashes and verify saved native reconstruction parity. Reuse already scored controls only when their source receipts and support match. Keep any scores from a duplicate A40 anchor separate from the primary paired mean.

Report per-window absolute accuracy and completeness errors in millimetres, equal-window and room/dataset-balanced means, paired gains against all three comparators, improvement of both endpoints, worsening by more than 5% on either endpoint, and coverage per panel and hardware. Summarize whether the repair beats native and frozen/supplied on both mean endpoints and lies within 5% relative error of supplied focal on each. The wider set is descriptive and secondary, especially where the same frames or the same sites have other published comparisons. No new latency is claimed here. The intervention uses one cached focal coordinate and a known dimensionless aspect, with zero additional forwards.
