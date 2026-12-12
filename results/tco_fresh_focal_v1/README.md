# Which camera intrinsics explain the change in TCO40 reconstruction error?

On 12 fresh five-view windows from six 7-Scenes recordings at 224 × 294, using the supplied focal lengths when projecting the saved TCO40 depths reduced mean paired accuracy error by **28.11%** and completeness error by **19.56%** against frozen VGGT with supplied cameras. Using the supplied principal point as well changed those gains by less than 0.14 percentage points. TCO40 ran once per window and resolution. All four TCO40 readouts used the same adapted depths, predicted poses and depth scale.

| TCO40 projection | Accuracy gain at 224 × 294 | Completeness gain at 224 × 294 | Accuracy gain at 392 × 518 | Completeness gain at 392 × 518 |
| --- | ---: | ---: | ---: | ---: |
| Native camera | −14.53% | −18.56% | +9.22% | +9.60% |
| Supply focal lengths | +28.11% | +19.56% | +10.29% | +9.88% |
| Supply principal point | −14.61% | −18.66% | +9.20% | +9.59% |
| Supply both | +27.98% | +19.50% | +10.27% | +9.88% |
| Paired windows | 12/12 | 12/12 | 1/12 | 1/12 |

Gains are the mean of each window’s percentage error reduction relative to its own frozen VGGT result with supplied intrinsics and poses. Positive values mean lower error. At 392 × 518 the only paired result was Stairs/04 at stride 20. Frozen VGGT finished all 12, and 11 TCO40 attempts hit the 210-second local limit. All attempts used the RTX 3080. RunPod spend was $0.

![Accuracy and completeness gains with supplied focal lengths on each of the 12 windows at 224 × 294](focal_only_gains.png)

Both errors fell on 10 of 12 reduced-resolution windows. Completeness error rose on the widely spaced Office/09 (+8.09% error) and Stairs/04 (+25.03% error) windows, even as accuracy error fell. Omitting any one room left mean focal-only gains of 24.43–32.24% for accuracy and 14.44–24.34% for completeness.

The projection geometry helps explain the difference. At a given depth, horizontal displacement from the camera axis is proportional to `(u − cx) / fx`. At 224 × 294, supplied `fx` was 22.12–50.69% larger than predicted `fx` across the scored views. A larger `fx` contracts the reconstructed horizontal extent. The principal-point offset was only 0.38 pixels. At 392 × 518, the one completed window needed less than a 1% adjustment in either focal component. These observations motivate separate tests of `fx`, `fy` and the image resize/crop coordinate mapping. Coverage at full resolution and larger principal-point offsets remain open questions.

[Registered protocol](../../docs/TCO_FRESH_FOCAL.md) · [Full tables and per-window scores](factorial_report.md) · [Machine-readable results](factorial_results.json) · [Attempt ledger](execution.json) · [Frame exposure audit](input_audit.json)
