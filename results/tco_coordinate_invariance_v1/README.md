# Does a numerically stable camera prior improve TCO?

Moving the origin of a map should have no effect on the distances and angles between its cameras. We tested this on the historical TCO software stack, using an RTX 3080 and five images per window. The [prospective protocol](../../docs/TCO_COORDINATE_INVARIANCE.md) and [machine-readable registration](../../manifests/tco_coordinate_invariance_v1.json) were published before the first experiment.

## What changes in the loss

Let $W_i=[R_i,t_i]$ map world coordinates into camera $i$. TCO uses camera 0 as its reference. Translating the world origin by $a$ gives $W'_i=W_iT(a)$. The common change of coordinates cancels in the relative transform.

```text
W'₀ (W'ᵢ)⁻¹ = W₀ T(a) T(a)⁻¹ Wᵢ⁻¹ = W₀ Wᵢ⁻¹
```

Stock TCO can round the large world-coordinate quantities before their difference gives the small camera displacement. Its BF16 rotation products can also push a small residual into the flat part of the clamped angle loss. Our change constructs the relative transforms once in FP64 from each original camera packet. It then computes the predicted camera pose and the angle and translation losses in FP32 with autocast disabled for that branch. The same model uses the original intrinsics and RGB losses, LoRA initialization, optimizer settings and view schedule. Both arms make ten Adam updates.

## What the camera gradients show

On 16 rigs, adding one metre to each axis of the world origin moved the stock translation target by up to **379.575 mm**. Computing the camera operations in FP32 alone reduced that maximum to **0.00443 mm**. Computing the relative targets first in FP64 yielded **zero measurable shift at the FP32 output**. At the original origin, the median signed cosine to the FP64 gradient rose from **0.577 to 0.99999** for rotation and **0.591 to 1.00000** for translation. A cosine of one means the two gradients point in the same direction. [All four arithmetic configurations and controls](POSE_GRADIENT.md)

Absolute position matters for the numerical mechanism. At the original origin, the largest stock target errors relative to FP64 on the two selected Hypersim rigs were **174.90 and 53.29 mm**. On the two selected ARKitScenes rigs they were **0.34 and 0.56 mm**. Surface distances are a separate measurement taken after the model has adapted. [Per-rig readings](pose_gradient.json)

## Reconstruction endpoint

Four previously studied sites contribute equally. The primary comparison pairs stable and stock at the original origin for seeds 7, 17 and 42. Each reconstructed cloud is compared to the same ground truth after the registered alignment. Accuracy is mean distance from predicted points to reference points. Completeness reverses the direction. A negative percentage means a lower distance error for the first method named. Reconstructing again with translated cameras tests sensitivity to the origin. Eight fresh executions at seed 7 estimate how much the same method can change when repeated.

The secondary readout places each depth prediction into the original supplied cameras using the historical frozen scale and a label-free median depth normalization. The frozen control reproduces the earlier published scores to within 0.0001 mm on all four sites. The GPU worker only receives RGB and its camera priors. Reference surfaces go to a separate CPU scorer.

### First completed four-way comparison

Hypersim ai_024, seed 7, was the first registered site and seed. At the original camera origin, switching from stock to stable increased native accuracy error **4.05%** and reduced completeness error **6.81%**. Changing only the origin gave a much larger difference between methods.

| Effect of adding 1 m on each world axis | Change in native accuracy error | Change in native completeness error | First applied LoRA gradient cosine to original |
|---|---:|---:|---:|
| Stock TCO10 | +155.53% | +84.18% | 0.754230 |
| Stable TCO10 | −5.64% | +0.47% | 0.999948 |

The comparison uses identical initial LoRA values, sampled views, image bytes and reference mask. The first applied LoRA gradient includes 3,145,728 signed coefficients across 384 trainable tensors.

### First complete seed across four sites

Each entry gives the percent change in native accuracy error, then completeness error, for stable versus stock TCO10 on the same site and seed 7.

| Site | Original origin | Translated origin |
|---|---:|---:|
| Hypersim ai_024 | +4.05%, −6.81% | −61.58%, −49.17% |
| Hypersim ai_044 | −0.23%, +7.48% | +3.01%, +1.01% |
| ARKitScenes 434650 | +27.89%, +31.77% | +63.56%, +42.24% |
| ARKitScenes 434659 | +0.38%, +0.38% | +0.22%, +0.22% |
| **Equal-site geometric mean** | **+7.44%, +7.29%** | **−10.25%, −7.50%** |

The camera-head replay reproduced every captured first-step pose and both pose-loss terms exactly across these 16 fits. The stabilized gradient of their weighted sum had cosine at least 0.99897 to the FP64 reference. The site with the largest nominal reconstruction regression had a stock camera-head gradient cosine of 0.99988 even before the correction. This seed establishes a difference between numerical fidelity and surface quality. The registered reconstruction decision pools three seeds and checks eight independent execution repeats. [Captured camera-head gradients](LIVE_POSE.md)

### Local recovery policy

Every condition receives the registered 210-second first attempt, including a 15-second allowance for stopping the container. On 16 December a native ARKitScenes fit reached its tenth loss evaluation but timed out before its tenth verified optimizer update at the extended 1,200-second limit. Subsequent native retries may use 1,800 seconds, with a deferred 2,400-second recovery available symmetrically to both arms. The run ledger retains earlier cutoffs. The longer allowance changes scheduling only. [Local supervisor](../../scripts/run_tco_coordinate_queue.py)
