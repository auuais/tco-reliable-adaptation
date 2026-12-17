# Which part of the camera precision fix changes five-view TCO10 reconstruction?

**Higher-precision camera targets accounted for most of the accuracy gain and completeness penalty on these four sites.** With supplied cameras, target-only reduced accuracy error by 2.74% and increased completeness error by 4.96% against stock. Higher-precision pose decoding and loss alone reduced both errors, by 0.53% and 0.99%. Both passed the registered screening rule. Its accuracy ranking selects target-only for fresh-site testing. The stronger target of 5% lower accuracy error with at most 5% higher completeness error remains open. [Preregistration](../../docs/TCO_PRECISION_COMPONENTS.md) · [Numerical results](geometry_summary.json)

## What we measured

All 32 new RTX 3080 fits completed and received independent Faro scan scores. Each of the two partial fixes ran on the same five images at four physical ARKitScenes sites with seeds 7, 17 and 42. The comparison uses the 24 archived primary stock/full fits at the matching sites and seeds. Eight new seed-7 control fits measure repeat variation. All arms used ten Adam updates. The camera targets encode the supplied poses relative to the first view. Target-only changes how those targets are computed. Pose decode/loss-only changes how TCO reads its predicted camera parameters and calculates their disagreement with the original effective targets. [Fit and attempt records](fits.json)

The primary evaluation places each normalized depth map on the same supplied intrinsics and poses, then measures both directions of aligned surface distance. Accuracy measures predicted points to the scan. Completeness measures the scan to predicted points. Each site has equal weight after averaging the three matched log error ratios. Negative percentages indicate lower error. [Per-seed comparisons](paired_scores.csv)

| Arm | Accuracy (mm) | Completeness (mm) | Accuracy vs. stock | Completeness vs. stock | Accuracy vs. full | Completeness vs. full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock TCO10 | 5.985 | 4.992 | reference | reference | — | — |
| Target-only | 5.821 | 5.240 | −2.74% | +4.96% | +1.98% | +0.47% |
| Pose decode/loss-only | 5.953 | 4.943 | −0.53% | −0.99% | +4.30% | −5.22% |
| Full fix | 5.708 | 5.215 | −4.63% | +4.47% | reference | reference |

### Four different site responses

Each cell shows percentage changes in **accuracy / completeness error versus stock**.

| Physical site | Target-only | Pose decode/loss-only | Full fix |
| --- | ---: | ---: | ---: |
| 467306 | −8.25 / −5.51 | +3.28 / +0.97 | −13.53 / −10.60 |
| 466849 | +7.19 / +9.07 | −0.35 / −0.34 | +11.98 / +13.97 |
| 469021 | −0.10 / +9.65 | −1.02 / −3.13 | −3.36 / +10.09 |
| 470811 | −8.91 / +7.39 | −3.89 / −1.41 | −11.58 / +6.18 |

At 467306 the target change preserved the earlier improvement in both errors. At 466849 it reduced the earlier regression, but both errors still rose more than 5%. Pose decode/loss-only brought both slightly below stock there. At 469021 the target-only accuracy effect ranged from −6.84% at seed 7 to +7.11% at seed 42. Its completeness penalty reached +20.26% at seed 42. At 470811 pose decode/loss-only achieved lower accuracy error while also improving completeness. [All matched seeds and both controls](paired_geometry.png)

![Site and seed comparisons of both fixes against stock and full TCO10](paired_geometry.png)

## How stable is the result?

For each site we independently substituted its new seed-7 stock control for the archived stock control. Across the 16 possible assignments, target-only accuracy change ranged from −4.13% to −2.74%, and completeness from +3.68% to +4.96%. The corresponding pose decode/loss-only ranges were −1.95% to −0.53% and −2.20% to −0.99%. When the *older* seed-7 stock repeats were substituted instead, target-only completeness reached **+5.20%**. Omitting the strongest two-error win at 467306 also raised its pooled completeness penalty to **+8.70%**. The 0.04 percentage-point margin under the primary completeness limit is small.

These four sites were chosen because their known responses differed. The descriptive 95% intervals across sites for target-only were −13.98% to +9.98% for accuracy and −6.20% to +17.44% for completeness. For pose decode/loss-only they were −5.10% to +4.27% and −3.72% to +1.81%. With each model's **own estimated cameras**, target-only changed the two errors by **+1.46% / +8.45%** against stock. Pose decode/loss-only changed them by **−1.00% / −1.05%**. Camera choice therefore matters to the conclusion. [Control substitutions, leave-one-site-out results and native scores](geometry_summary.json)

## What changed inside TCO?

Averaging each intervention's log-scale effect across both settings of the other intervention, the target change gave **−3.43% accuracy / +5.23% completeness**. The decode/loss change gave **−1.24% / −0.73%**. Their interaction was **−1.42% / +0.53%**. Individual sites varied around these four-site averages. The full fix produced the lowest pooled supplied-camera accuracy error, and pose decode/loss-only produced the lowest pooled completeness error.

At the first update, all 24 partial-fix targets equaled their intended numerical targets exactly. Each partial fix also reproduced the camera encoding and candidate pose of its matched decoder control bit for bit. For the eight new stock/full controls, the target, candidate pose and camera encoding matched both sets of archived seed-7 comparisons exactly (16 comparisons). Full LoRA gradient vectors had a minimum signed cosine of 0.99995 against their archived counterparts. The archive also records measured first Adam displacements and signed rotation and translation gradients at the camera encoding, replayed after fit timing. [Tensor comparisons](step_one_boundary_checks.json) · [Worker](../../scripts/run_tco_precision_components_model.py)

## Local execution and replay

Eleven of 32 first attempts timed out. All eleven completed on the first registered retry. All 32 CPU scores completed on their first attempt. GPU jobs occupied 114.0 minutes including retries, and RunPod spend was **$0**. The maximum observed allocated memory was 7.822 GiB and maximum reserved memory was 8.705 GiB under the 8.75 GiB cap. On the four matched seed-7 sites the mean successful scene times were 49.9 s for stock, 50.2 s for target-only, 60.1 s for pose decode/loss-only and 59.6 s for the full fix. The run targeted reconstruction accuracy, and stalls affected timings. [Execution records](fits.json)

From the repository root run `python -B -S scripts/report_tco_precision_components.py check` to replay the public results. The replay verifies the archive, registered comparisons, method ranking and substitution bounds. The raw-archive checker additionally verifies the first-update tensors. [Public replay](../../scripts/report_tco_precision_components.py) · [Raw boundary checks](../../scripts/check_tco_precision_component_boundaries.py)
