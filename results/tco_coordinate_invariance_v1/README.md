# Does a numerically stable camera prior improve TCO?

Moving the origin of a map should have no effect on the distances and angles between its cameras. We tested this on the historical TCO software stack, using an RTX 3080 and five images per window. The [prospective protocol](../../docs/TCO_COORDINATE_INVARIANCE.md) and [machine-readable registration](../../manifests/tco_coordinate_invariance_v1.json) were published before the first experiment.

## Reconstruction verdict

At the original world origin, the precision fix reduced native accuracy error by **6.12%** and completeness error by **6.65%** relative to stock TCO10. These are paired geometric means over three seeds at each site, with equal weight for each of the four sites. Each method was scored against the same ground truth. The registered aggregate target was at least 5% lower accuracy error with at most 5% higher completeness error. **The aggregate met the target.** Five of the 12 site–seed pairs improved on both errors, and two pairs exceeded +5% on at least one error. [All scores and paired comparisons](geometry_summary.json)

| Site, three seeds each | Native accuracy error | Native completeness error | Accuracy with the supplied cameras and normalized depth | Completeness with the supplied cameras and normalized depth |
|---|---:|---:|---:|---:|
| Hypersim ai_024 | −18.22% | −25.54% | +2.67% | +2.02% |
| Hypersim ai_044 | −1.01% | +3.50% | −1.61% | −2.00% |
| ARKitScenes 434650 | −2.81% | −0.30% | +2.44% | +2.39% |
| ARKitScenes 434659 | −1.29% | −1.15% | −0.61% | −0.63% |
| **Four-site mean** | **−6.12%** | **−6.65%** | **+0.70%** | **+0.43%** |

![Stable versus stock TCO10 error changes for every original-origin site and seed](native_geometry.png)

The aggregate native result survives each of the **256** ways to substitute the independent seed-7 executions, choosing either run separately for each method and site. Accuracy reductions range from **5.91% to 11.72%** and completeness reductions from **6.00% to 14.21%**. These are descriptive ranges for the observed executions. The estimate remains sensitive to which sites are included. Omitting ai_024 leaves **1.70% lower accuracy error** and **0.66% higher completeness error** across the other three sites. At ARKitScenes 434650, seed 7, native errors increased **27.89% and 31.77%**. Every registered site and seed is included in the primary result.

The native point cloud combines the fitted depth, camera poses and intrinsics. Placing both depth maps in the same original supplied cameras and normalizing their global depth scale gives **+0.70% accuracy error** and **+0.43% completeness error** for stable versus stock. This result supports a benefit in the jointly estimated reconstruction. It gives little evidence of a standalone improvement to depth shape. The readout changes cameras and scale together, so it cannot identify their individual contributions. The four sites were selected from earlier outcomes and give a mechanism test. A claim across unfamiliar sites requires a locked, fresh cohort.

### What changed when we moved the origin

The same physical rig was expressed with an offset of $(1,1,1)$ metres. Stock TCO10's median absolute change in native accuracy and completeness errors was **5.19% and 8.26%**. The stabilized version's was **2.19% and 1.46%**. Here absolute change treats two ratios that are reciprocals as equally far from parity. With the translated origins, stable versus stock lowered the two errors by **9.86% and 12.18%** on average. Individual shifted-origin comparisons included a worst accuracy regression of **94.68%**. [All paired and repeat comparisons](geometry_summary.json)

The applied LoRA gradients include the pose, intrinsics and RGB losses. These are signed comparisons of the entire post-clipping vector at identical site, seed and step. A cosine of one is perfect directional agreement. At the first update, the stable version's residual origin effect was about the size of an ordinary repeat. Later optimization steps still diverged.

| Pairs compared, median signed cosine | Update 1 | Update 3 | Update 10 |
|---|---:|---:|---:|
| Stock, original versus shifted origin, 12 pairs | 0.91773 | 0.34682 | −0.13512 |
| Stable, original versus shifted origin, 12 pairs | 0.99995 | 0.85446 | 0.50412 |
| Stock, same-condition repeats, 4 pairs | 0.99995 | 0.92385 | −0.02755 |
| Stable, same-condition repeats, 4 pairs | 0.99994 | 0.83593 | 0.79653 |

The median first-update relative L2 difference across origins fell from **44.97% to 1.00%** with the correction. These comparisons measure invariance of the full update. The FP64 reference is available for the camera branch. [Signed LoRA evidence](lora_gradient_pairs.json) · [Exact camera-head replay](LIVE_POSE.md)

## What changes in the loss

Let $W_i=[R_i,t_i]$ map world coordinates into camera $i$. TCO uses camera 0 as its reference. Translating the world origin by $a$ gives $W'_i=W_iT(a)$. The common change of coordinates cancels in the relative transform.

```text
W'₀ (W'ᵢ)⁻¹ = W₀ T(a) T(a)⁻¹ Wᵢ⁻¹ = W₀ Wᵢ⁻¹
```

Stock TCO can round the large world-coordinate quantities before their difference gives the small camera displacement. Its BF16 rotation products can also push a small residual into the flat part of the clamped angle loss. Our change constructs the relative transforms once in FP64 from each original camera packet. It then computes the predicted camera pose and the angle and translation losses in FP32 with autocast disabled for that branch. The same model uses the original intrinsics and RGB losses, LoRA initialization, optimizer settings and view schedule. Both arms make ten Adam updates.

For the rounded input rotations the stable construction solves for the relative rotation in FP64. The upstream path uses the rotation transpose as its inverse. The full-model comparison therefore tests the entire camera-precision change together. The separate 16-rig probe measures the contribution of early recentering and higher-precision arithmetic.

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

## Coverage and reproduction

All **48 primary fits and eight same-condition repeats** completed all ten Adam updates. Of 56 first attempts, 52 completed. In total, 61 attempts included five timeouts, all retained in the evidence. The completed runs used at most **7.82 GiB allocated** and **8.67 GiB reserved** against an 8.75 GiB cap. All experiments ran locally on the GeForce RTX 3080. **RunPod spend was $0.** [Fit, attempt and scoring evidence](fits.json) · [Local model code](../../scripts/run_tco_coordinate_model.py)

The following checks use public artifacts and Python 3.11 or later. The independent geometric-mean checker recomputes the distances' ratios and enumerates all 256 repeat substitutions. The signed-gradient checker validates the 56 matched gradient comparisons and reconstructs their cosines from the published norms and vector differences. The original images, predicted clouds and full gradient arrays stay in the experiment archive. The release includes their hashes.

```sh
python -B -S scripts/report_tco_coordinate_invariance.py check
python -B -S scripts/check_tco_coordinate_geometry.py
python -B -S scripts/verify_tco_coordinate_gradients.py
```
