# When camera calibration helps five-view TCO reconstruction

The study separates three operations that can change a reconstructed surface. Frozen VGGT estimates the scene and its cameras. TCO adapts the network to five images using supplied camera information. A final projection places the estimated depths in 3D. A camera error in this last operation can obscure a genuine gain in depth.

![The frozen camera's horizontal and vertical estimates converge near the supplied focal at standard size. Correcting horizontal focal reduces error mainly at reduced resolution.](focal_transfer.png)

## The same 12 windows at two resolutions

The 12 windows come from six 7-Scenes recordings. Each covers five frames. Eleven standard-resolution TCO40 cases exceeded the original 210-second RTX 3080 limit. Recovering all eleven on an A40 allowed every frame set to enter the comparison. One repeated cross-device window differed by at most 0.8% on either endpoint across the three readouts. This control measures a single paired execution and cannot establish cross-GPU equivalence for all scenes.

| Five-view reconstruction | Accuracy gain vs frozen/supplied | Completeness gain vs frozen/supplied |
| --- | ---: | ---: |
| Native TCO40 at 224 × 294 | −14.53% | −18.56% |
| TCO40 with supplied focal at 224 × 294 | +28.11% | +19.56% |
| TCO40 with the pixel-aspect correction at 224 × 294 | +28.71% | +20.06% |
| Native TCO40 at 392 × 518 | +19.55% | +9.75% |
| TCO40 with supplied focal at 392 × 518 | +19.54% | +9.53% |
| TCO40 with the pixel-aspect correction at 392 × 518 | +19.76% | +9.65% |

At reduced resolution, repairing horizontal focal alone recovered almost all the benefit. When frozen and adapted depths were placed with *identical supplied cameras* and a label-free scale, adaptation reduced the two errors by 30.13% and 20.26%. Changing which camera rig renders both depths changes that contrast. At standard resolution, the aspect correction's incremental benefit versus native TCO40 was +0.28% accuracy and −0.08% completeness in paired percentages. Office/09 at stride 20 still exceeded the 5% harm threshold on both endpoints.

We also examined the external reviewer's suggestion that pre-adaptation horizontal focal disagreement might predict the size of the repair. The two resolutions separated clearly. Within either resolution, ranking the 12 windows by this disagreement gave only weak correlations with the benefit of substituting supplied focal lengths (Spearman 0.15 / 0.08 at small resolution and 0.17 / 0.06 at standard resolution, accuracy / completeness). The combined pattern supports a resolution-dependent failure mode. The within-resolution numbers offer little basis for selecting individual windows. This is an exploratory analysis of six rooms. [Matched diagnostics](focal_disagreement.json)

The earlier spacing panel adds 12 windows from four recordings. With full coverage, standard-resolution native TCO10 reduced accuracy and completeness error by 6.46% and 3.00% versus frozen/supplied. TCO40 reduced them by 12.90% and 8.50%. On the fresh standard-resolution panel Office/09 at stride 20 had 22.36% higher native accuracy error and 42.35% higher completeness error than frozen/supplied. Repairing focal aspect left these increases at 22.20% and 42.69%. On another window from the same recording, stride 80, the correction beat frozen/supplied by 20.56% and 15.30%. Changing spacing also changes which images enter the window. [Per-recording evidence and original timeout ledger](recovery/RESULTS.md)

On the local RTX 3080 we also ran frozen VGGT at five input sizes on every one of the 12 fresh windows. The median horizontal focal ratio changed from 0.696 to 0.767, 0.855, 0.937 and 1.023 as width rose from 294 to 518 pixels. The corresponding vertical ratios were 1.284, 1.160, 1.093, 1.047 and 1.013. Median relative rotation error fell from 4.00° to 1.53°. At either endpoint, the median absolute change in paired focal ratio when switching interpolation filters was at most 0.019. [Per-window curves and filter control](resolution/RESULTS.md)

## What happens when the supplied camera is wrong?

We changed one camera parameter at a time on four fixed sets of images. Each of six perturbations was applied during adaptation, during final projection, or at both stages. Changing relative camera rotation by 2° only at projection raised accuracy error by 13.21% and completeness error by 2.87%. Corrupting only the training priors by that amount changed the same errors by −1.40% and +0.72%. Decisions based on frozen camera disagreement chose adaptation in all 24 cases, including the one window-condition pair where the supplied-rig result exceeded the 5% harm threshold. [Controlled perturbations](noise/RESULTS.md)

Four clean repeats with the same model seed changed the supplied-focal accuracy and completeness errors by 3.64% and 7.01% on average in absolute terms. Across the 24 noisy-training cases, clean-camera reprojection put both errors above both clean runs in 9 cases using the entire supplied rig and in 11 cases using supplied focal only. The average focal-only completeness change even switched sign depending on which clean execution served as reference. A single small change between independent adaptations can readily be the size of the repeat variation. Each projection-only comparison uses the same saved prediction. [Two-clean-run sensitivity analysis](noise/clean_reference_sensitivity/README.md)

## Can camera disagreement decide whether to adapt?

We locked three ARKitScenes visits and three Hypersim groups before inference, with one five-view window per site. The rule adapted at a mean rotation disagreement of at least 1° or a mean absolute log focal disagreement of at least log(1.10). It adapted on all three ARKitScenes visits and skipped all three Hypersim windows.

| Method, six sites | Mean accuracy error (mm) | Mean completeness error (mm) | Mean post-checkpoint scene time (s) |
| --- | ---: | ---: | ---: |
| Frozen VGGT with supplied cameras | 30.113 | 18.551 | 3.41 |
| Always TCO40 with supplied focal | 22.464 | 14.602 | 217.46 |
| Decide from frozen camera disagreement | 24.069 | 16.686 | 139.70 |

The rule saved an estimated **35.76%** of scene time. Mean paired errors increased **0.23% / 5.02%** versus always adapting. Calculating the percentage from the raw six-site means gave **7.14% / 14.27%** increases. Always adapting exceeded the 5% harm threshold versus frozen/supplied on two sites. The rule removed both harms, but also skipped a beneficial adaptation on Hypersim ai_022, where completeness error rose from 33.99 to 51.83 mm. It failed the registered requirement to reduce both mean errors. With the same adapt/skip choice everywhere within each dataset, this pilot provides no within-dataset evidence that the rule can distinguish individual sites.

The timer includes model placement after checkpoint loading. The selective and focal-only times combine measured components and exclude unmeasured GPU-to-host transfers and serialization. The maximum sequential peak allocation proxy was 7.82 GiB for both the policy and always-adapt route. The original 1,500-second local timeout is preserved. All six sites ultimately produced both required model outputs on the RTX 3080. [Held-out decisions, scoring and resources](policy/RESULTS.md)

The baseline changes the interpretation. Against *native frozen VGGT*, TCO40 with supplied focal reduced mean paired accuracy error by **14.71%** and increased mean paired completeness error by **1.19%**. Relative to the raw means it reduced completeness error by **31.13%**, reflecting the larger millimetre-scale errors at some sites. The per-site ratios give each site's percentage change equal weight. The ratio of means gives more weight to larger baseline errors. All three camera choices and both summaries are available in the [six-site data](policy/summary.json).

## Research verdict

The strongest contribution is the paired evidence that camera readout and input resolution can conceal or reveal a depth improvement. Present the horizontal focal correction as a cheap remedy for a documented low-resolution failure, and the standard-size and independent-site results as limits on its incremental value. Frozen-to-prior disagreement alone missed an important depth improvement. A prospective follow-up could compare camera disagreement alone with a depth signal, such as cross-view depth agreement on the overlapping pixels of the frozen reconstruction. Freeze that comparison on development data and test on new sites, recording native VGGT and frozen/supplied together.

The paid portion comprised 25 timeout recoveries and one device control. All 26 outputs were downloaded and hash-verified. The displayed RunPod balance decreased by **$0.48** against a **$2.40** ceiling, and the stop was verified at **$0.00/hour**. The resolution sweep, noise tests and six-site pilot ran locally. [Rental accounting](recovery/rental.json)

The pixel-aspect correction changed mean paired accuracy and completeness errors versus native TCO40 by less than 0.13% each across the six independent sites. In the low-resolution development cohort, leaving out any one room still gave 24.82%–32.91% lower accuracy error and 14.83%–24.85% lower completeness error versus frozen/supplied. These ranges describe sensitivity to which of the six rooms was included. [Room-level sensitivity and per-site results](room_sensitivity.json)

## How to read the comparisons

Accuracy measures the distance from the reconstruction to the reference surface. Completeness measures the reverse distance. In this report a 10% gain means the corresponding error fell by 10% on average across matched comparisons. The denominator is identified in each table. Each comparator uses the same five frames, reference and valid pixels. All attempted runs count toward coverage.

Across resolutions the source views match, while the raster and its valid reference samples change. Each percentage uses the baseline evaluated at that same resolution. The 7-Scenes depth reference retains the 525-pixel native focal convention. The geometric closure check reproduced valid pixel positions to within 0.00011 pixels. We evaluated an alternative loader convention against the same reference. Independent measurement of the physical lens remains an open question.

The camera correction uses a property of the original pixels. A point at depth $Z$ and horizontal pixel position $u$ projects to $X=(u-c_x)Z/f_x$. Underestimating $f_x$ stretches the reconstruction sideways. For a camera with equal source focal lengths in pixel units, and resize scales $s_x,s_y$, the corrected value is $f_x=f_y s_x/s_y$. A known source focal ratio scales the same formula for other cameras. This requires the source pixel geometry and resize transform. It leaves the depth, vertical focal length, principal point and pose untouched and adds zero neural evaluations.

## Underlying experiments

| Question | Evidence |
| --- | --- |
| Which focal axis matters? Does depth improve when cameras are held identical? | [Calibration audit, readout costs and per-window errors](calibration/README.md) |
| How does frozen focal disagreement change with the number of input pixels? | [Resolution sweep and upstream preprocessing check](resolution/RESULTS.md) |
| What happens to the standard-size cases that originally timed out? | [Original and recovered coverage, hardware and geometry](recovery/RESULTS.md) |
| Does a correction inferred from pixel geometry transfer to other windows and sites? | [Cached aspect correction with matched controls](aspect_transfer/README.md) |
| What happens when the prior is perturbed before or after adaptation? | [Complete perturbation results](noise/RESULTS.md) |
| Can the frozen model's disagreement with supplied cameras decide when to adapt? | [Held-out decisions and outcomes](policy/RESULTS.md) |

The [study plan](../../docs/TCO_CAMERA_RELIABILITY.md) records the primary endpoints. The [secondary transfer plan](../../docs/TCO_CAMERA_RELIABILITY_ASPECT_TRANSFER.md) identifies previously examined windows, the cross-device duplicate, and the independently selected sites.
