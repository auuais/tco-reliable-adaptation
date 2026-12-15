# Camera gradients on the historical RTX 3080 stack

The [registered protocol](../../docs/TCO_COORDINATE_INVARIANCE.md) uses 16 five-camera rigs. For each rig the probe holds the physical camera prediction fixed, then changes the world coordinates of all five supplied poses. The prediction comes from the archived frozen VGGT output, expressed as a common BF16-rounded pose encoding. Differentiation measures how the loss would move the camera centre and rotation. The reference evaluates the same physical perturbations in FP64. The upstream pose objective uses the angle loss plus twice the normalized translation loss.

| Camera arithmetic | Maximum target drift after a 1 m shift on each axis | Median angular gradient cosine to FP64 at the original origin | Median translation gradient cosine to FP64 at the original origin |
|---|---:|---:|---:|
| Released mixed precision | 379.575 mm | 0.57738 | 0.59145 |
| FP32 camera operations | 0.00443 mm | 0.99998 | 1.00000 |
| Early recentering only | 0 mm | 0.59478 | 0.999998 |
| Early recentering and FP32 pose loss | 0 mm | 0.99999 | 1.00000 |

The worst original-to-translated target drift under the combined method was exactly zero at the FP32 output on these rigs. Comparing outputs to FP64 still leaves rounding error. Maximum translation-gradient relative L2 error was 1.38 × 10⁻⁷ across the four coordinate frames. For angular gradients, the worst cosine was 0.99715 and the worst relative L2 error was 0.08051. A cosine of one measures agreement in direction. L2 measures the change in the vector, including its magnitude.

Stable and FP64 each yielded zero angular gradient on 16/80 views at the original origin. Stock yielded zero on 48/80 and on all five views of three rigs. The stock pose product ran in BF16 inside the upstream wrapper despite FP32 input extrinsics. The observations reproduce the earlier [small-angle experiment](../rotation_precision_v6/RESULTS.md) and extend it to supplied-camera translations and poses drawn from actual predictions.

These are camera-space derivatives. The end-to-end experiment separately captures the signed gradients applied to all trainable LoRA parameters after clipping and compares final reconstructions against fixed reference geometry. The [complete 16-rig measurements](pose_gradient.json) include clamp and zero counts, all transform controls, per-component signs, input hashes and runtime. [Probe](../../scripts/audit_tco_coordinate_invariance.py) · [Stable pose arithmetic](../../scripts/tco_coordinate_pose.py)
