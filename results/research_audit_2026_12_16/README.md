# When does test-time adaptation improve a 3D reconstruction?

**Research audit · 16 December 2026**

Evidence through [ff68393](https://github.com/auuais/tco-reliable-adaptation/tree/ff68393), plus retrospective diagnostics below. The original studies retain their primary outcomes, including timeouts and large errors. This audit adds no model fits. It checks the released scores, camera packets and selected implementation paths. It does not repeat every forward pass or independently rebuild every reference.

**Verdict.** TCO can substantially improve where reconstructed points land. Its extra benefit for covering the reference surface is much less certain once frozen VGGT can use the supplied cameras too. PackedStorage has a real capacity advantage. Its time and quality tradeoffs depend on the baseline, learning rate and hardware. The current depth-based decision rule failed.

## 1. Give the baseline the same camera information

Accuracy error measures how far a predicted point lies from the reference. Completeness error reverses the direction and penalizes missed surfaces. **Each percentage pair is accuracy / completeness error change. Negative is better.** A percentage compares errors measured against reference geometry. It is not a fraction of points reconstructed correctly.

Three frozen VGGT outputs answer different questions. The direct point head predicts 3D points. The native depth output places predicted depths using predicted cameras. The supplied-camera control keeps the frozen depth, estimates a single depth scale from the median ratio of supplied to predicted camera-centre distances, then places points with the supplied intrinsics and poses. No reference depth is used to choose this scale.

| TCO40 comparison | vs direct VGGT | vs frozen depth, native cameras | vs frozen depth, supplied cameras |
|---|---:|---:|---:|
| Official 7-Scenes, rate 0.001 | −52.35 / −49.83% | −53.02 / −44.45% | **−25.04 / −0.75%** |
| SIX120, rate 0.001 | −3.86 / −2.06% | −5.74 / +6.61% | **−7.45 / +12.18%** |
| SIX120, rate 0.0003 | −11.10 / −16.68% | −13.02 / −9.04% | **−14.67 / −3.62%** |

The supplied-camera column compares practical strategies with access to the same information. TCO retains its own final predicted cameras. Isolating its **depth** change requires projecting both depth fields through exactly the same rig and controlling the global scale.

**Official replay.** [18 recordings](../tco_official_7scenes_a40_v1/README.md) represent seven rooms, with 16 five-view windows and two three-view Stairs windows. The original [TCO paper, Tables 1 and 3](https://arxiv.org/html/2604.03878v1) already includes a raw-depth plus prior-camera control on ETH3D. Its rounded 7-Scenes VGGT to TCO means imply error reductions of 56.52 / 54.39%. We reproduced a large reduction on this benchmark. We did not reproduce all four published datasets. Our frozen run used the RTX 3080 and the adaptation run used an A40 with four retained transformer outputs. Table 3 alone does not identify the exact frozen readout. See [frozen scores](../tco_official_7scenes_a40_v1/frozen_vggt/summary.json) and [independent substitution analysis](../independent_review_2026_12/README.md).

- Office sequences 02, 06 and 07 supplied 67.87 / 69.09% of the total decrease versus the direct head. Excluding **all four** Office recordings as a sensitivity check still gives −29.53 / −24.99% versus the direct head and −24.33 / +0.40% versus frozen/supplied. All 18 remain primary.
- With pairwise scale, substitution alone recovers 70.40 / 99.06% of the **aggregate reduction from frozen native depth**. These are ratios of differences. They do not attribute causation. TCO40 still beats this supplied control on both errors in 13/18 recordings. The size of losses on other recordings matters.
- The release supports benchmark sensitivity. It cannot establish selective reporting by the original authors. View count, frame spacing, scene content, camera quality, reference support, optimizer settings and averaging all deserve separate controls.

## 2. What transfers to six datasets?

[SIX120 A40](../tco_six120_a40_v1/README.md) contains 1,080 first-attempt primary scores and 60 diagnostics on the same five-view roster. The 120 windows span 104 recordings and 103 site groups. In particular, 20 TUM RGB-D windows represent four recordings in three groups. For each method, average raw errors over windows within a recording, recordings within a site, then sites within each dataset. Compute the percentage change per dataset and average the six changes equally. Driving scores describe measured LiDAR support.

| TCO40 at 0.0003 vs frozen with supplied cameras | Accuracy | Completeness |
|---|---:|---:|
| Argoverse 2 | +0.84% | −0.40% |
| ARKitScenes | −1.43% | +8.48% |
| KITTI | −12.70% | +17.10% |
| SceneNN | −30.53% | −6.99% |
| SUN3D | −21.37% | −10.17% |
| TUM RGB-D | −22.84% | −29.77% |
| **Equal dataset average** | **−14.67%** | **−3.62%** |
| 95% paired site bootstrap interval | [−20.59, −7.93]% | [−12.22, +8.86]% |

The reconstruction improved both errors in 62/120 windows, worsened both in 30, and traded one against the other in 28. In 48 windows at least one error rose by more than 5%. Replacing pairwise scale with a camera-centre fit gave −14.76 / −3.50% overall. A consistency check on aggregation recovered the original published low-rate gains versus both RGB-only controls.

The comparable 10-update change was −11.74 / −3.12%. Going from 10 to 40 updates at 0.0003 changed errors by −3.57 / −0.46% relative to TCO10. The two effects need to be computed directly because the denominators differ. Intervals use 10,000 paired site resamples within the six fixed datasets, conditional on the recorded executions. They are exploratory marginal intervals. They do not include new optimizer runs or uncertainty about sampling six datasets.

## 3. Which efficiency claims survived?

| PackedStorage vs matched update count | Warm time | Allocated peak | Accuracy / completeness change |
|---|---:|---:|---:|
| [3080, ten updates](../tco_six120_v1/README.md), 120 earliest complete triplets, supplied readout | −48.60% | −21.28% | +0.21 / +0.45% |
| [3080, forty updates](../tco_six120_forty_v1/README.md), 99 matched, supplied readout | −14.47% | −21.28% | +0.91 / +1.05% |
| [A40, ten updates](../tco_six120_a40_v1/README.md), strict, 0.0003, native | −21.63% | −46.20% | +0.11 / −0.84% |
| A40, forty updates, strict, 0.0003, native | −8.22% | −46.20% | +0.42 / −2.77% |
| [A40, official ten](../tco_official_7scenes_a40_v1/README.md), four retained outputs, 0.001 | 1.29× speed | −21.47% | +26.52 / +40.63% |
| A40, official forty, four retained outputs, 0.001 | 1.09× speed | −21.47% | +0.93 / −9.13% |

- On the 3080, PackedStorage40 finished 120/120 first attempts versus 51/120 for standard TCO40. The 99 matched pairs after retries exclude 21 missing controls. At ten updates only 77/120 complete triplets came from the initial pass. Each study retains its registered aggregation and timeout policy.
- The strict A40 comparison bundles BF16 storage of frozen projections, restoration, intermediate output retention, module placement and depth storage. On the same six pilot windows the saving against the lean four-output control was about 21%, versus 46% against strict TCO. [Standard and packed paths](../../scripts/run_tco_six120_a40_model.py) · [Official four-output control](../../scripts/run_tco_official_7scenes_a40_model.py)
- The two low-rate A40 comparisons passed the registered aggregate +5% bounds. Only 106/120 and 95/120 individual windows passed both limits at 10 and 40 updates. Both high-rate comparisons failed the aggregate bounds. In [Office 06](../tco_official_7scenes_a40_diagnostic_v1/README.md), an extreme ten-update completeness gap disappeared on a same-seed repeat. The data do not assign that failure uniquely to compression. A two-recording strict-control substitution [reversed the sign](../tco_official_7scenes_a40_v1/README.md) of the official 40-update completeness difference.
- The [KITTI profiles](../tco_kitti_update_profile_v1/README.md) found substantial one-time savings in parameter restoration. More updates dilute fixed savings. Memory pressure and raster size also differ. [Caching extra work](../tco_robot_latency_v1/README.md) did not establish real-time mapping. The older [4× result](../tco_one_percent_v1/README.md) used ten cached updates against forty full ones, with substantial quality losses.

## 4. Which mechanisms survived?

| Investigation | What the evidence supports |
|---|---|
| [Focal selection](../dense_focal_pilot/RESULTS.md) and [sparse depth](../tum_sparse_depth/README.md) | A more accurate calibration estimate does not ensure a better surface. Sparse-depth follow-up on TUM was close to neutral. |
| [MASt3R transfer](../mast3r_neural_transfer/README.md) and [step selection](../native_lora_step_v1/README.md) | The apparent 9.5–11.4% benefit versus ordinary MASt3R disappeared against stronger matched alignment controls. The geometry-only and neural corrections require separate attribution. |
| [Shuffled depth corrections](../source_frame_spacing/WEIGHTED_SURFACE_RESULTS.md) | In three rooms, scrambling where corrections land could improve registered distances while making axial depth or normals worse. Retain pre-registration and local shape metrics. |
| [Fixed cameras during training](../tco_fixed_camera_cache10_v1/VERDICT.md), [LayerNorm](../tco_final_global_layernorm_v1/README.md), [step averaging](../tco_five_view_avg_lora_shared_trajectory_v1/report.md) | Fixed10 raised errors by 60.83 / 25.99% on three development windows. The other variants lack confirmatory superiority. Changing the output rig is a different intervention from changing the optimization. |
| [Packed depth checkpointing](../tco_frontier_depth_checkpoint_seed_repeat_v1/README.md) | Storage won on memory in all 12 room-seed pairs, but six seeds in two rooms did not establish both +5% quality bounds. |
| [Matched spacing and resolution](../tco_camera_reliability_v1/README.md) | In 12 five-view windows, native TCO40 vs frozen/supplied went from +14.53 / +18.56% at 224×294 to −19.55 / −9.75% at 392×518. Supplying focal alone gave −28.11 / −19.56% at low resolution and −19.54 / −9.53% at standard resolution. The small-raster repair has little incremental value at standard size. |
| [Training vs projection perturbations](../tco_camera_reliability_v1/noise/RESULTS.md) | Four clean repeats differed by 3.64 / 7.01% on average in absolute terms. This motivates matched repeats. It does not define a universal noise floor or prove priors act only at projection. |

## 5. Correcting the ARKit pilot interpretation

The [six-window pilot](../tco_camera_reliability_v1/policy/RESULTS.md) adapted on three ARKitScenes visits and skipped three Hypersim groups. The ARKit visits have distinct identifiers but all three first windows show the same printed target design. Treat them as repeated observations of one visual condition. A single plane fitted to each visit covered **99.43–99.92%** of its reference points within 10 mm, compared with **0.70–2.98%** on the four later ARKit visits. The smallest variance fraction, which does not depend on units, shows the same separation. These measurements use reference geometry only for post-hoc diagnosis. They cannot prove that planarity caused the camera discrepancy.

The [earlier 120-window comparison](../tco_six120_v1/README.md#arkitscenes) had already adopted mid-capture ARKit windows. The warning concerns the subsequent six-window pilot. The common 256×192 image source alone cannot explain why the two ARKit cohorts behaved differently. Inspect content before freezing future splits and record the selection rule without looking at outcomes.

## 6. The value of choosing whether to adapt

The [latest 16-site test](../tco_cross_view_depth_policy_v1/README.md) checked 12 Hypersim prefixes and four ARKit visits. The original camera rule checked rotation and focal agreement. It never requested adaptation. The added depth rule requested 12 adaptations, improving both errors four times and worsening both eight times. Mean per-site errors rose **26.68 / 30.44%** versus camera-only. [Using a common rig and fixing one global depth scale](../tco_cross_view_depth_policy_v1/TRIGGER_ANALYSIS.md) preserved all 12 directions. The relative depth field changed. The cause during optimization remains open.

Two new **hindsight** calculations use reference labels and cannot run at inference.

1. On these 16 sites, every choice moved both errors in the same direction. Perfectly keeping only the four good TCO40 outputs with supplied focal could reduce the equal-site average by at most **2.07 / 1.52%** versus frozen/supplied. One mistaken acceptance of visit 434650 adds 15.52 / 11.96 percentage points to that average. This limit applies only to these two recorded outputs and this cohort.
2. Across SIX120, choose among frozen/supplied, native TCO10 and native TCO40 at 0.0003. Require neither error to exceed frozen/supplied, then minimize the product of both ratios. This retrospective choice kept frozen 50 times, ten updates 17 times and forty updates 53 times. Changes were **−20.74 / −17.46%** vs frozen/supplied and **−6.86 / −13.81%** vs always TCO40. This is a feasible choice with perfect labels, not an estimated generalization result or a runtime measurement. It still worsens at least one error by over 5% versus TCO40 in 21 windows.

The two cohorts use different readouts, site mixes and averages. The first calculation argues against further threshold tuning on the 16 sites. The second justifies testing whether the *benefit of a particular update* can be predicted in a wider population.

## 7. Does a change in coordinate origin alter the pose loss?

**Yes, in an isolated RTX 3080 test of the upstream pose function.** We held one ideal relative camera prediction fixed for each of the 16 saved rigs. Moving the coordinate origin by 1 m along every axis changes the numerical labels of the scene, while all pairwise camera geometry should stay the same. We recorded the translation targets inside [direct_pose_energy](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/constraints.py#L154-L250), before the translation loss normalizes their scale.

| Arithmetic | Median across 16 rigs | Maximum across 16 rigs |
|---|---:|---:|
| BF16 automatic mixed precision | 19.813 mm | 379.575 mm |
| FP32 | 0.000598 mm | 0.004428 mm |

Each rig contributes its largest translation target drift over five views. These distances measure **a change in the pose training target**, not point-cloud accuracy. On Hypersim ai_024_002 the fixed candidate's normalized translation loss changed from 0.03881 to 0.08043. At the original origin, 11/12 synthetic rigs and 0/4 real rigs exceeded 10 mm of target error relative to the unshifted FP64 computation. The largest real reconstruction failure, 434650, had only 0.34 mm of unshifted target error.

The check used the saved FP32 camera packets and the unmodified upstream function with local Torch 2.6.0+cu124. The historical model runs used 2.7.1+cu128. The full [loss wrapper](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/tco_loss.py#L76-L94) also casts priors to the predicted pose dtype. We did not measure that live dtype, model gradients or any change in reconstruction here. Test the historical path and the full training loop before attributing existing failures to this effect.

## Reproduce the score audit

Run from the repository root with Python and NumPy. The first command uses public scores only. The second needs the seven original reference packets in the corresponding study folders. It checks hashes before fitting a plane.

```sh
python -B scripts/audit_tco_prior_value.py --check
python -B scripts/audit_arkit_target_geometry.py <preparation-root> --check
python -B scripts/audit_pose_origin_precision.py <preparation-root> --check
```

The last command additionally needs the upstream TCO checkout at 6538733, the 16 model input packets and the recorded PyTorch and CUDA setup. Exact replay is device and version specific.

[Comparison data and intervals](prior_value.json) · [ARKit plane fits](arkit_geometry.json) · [Score audit code](../../scripts/audit_tco_prior_value.py) · [Plane fitting code](../../scripts/audit_arkit_target_geometry.py)

[Pose loss data](pose_origin.json) · [Pose arithmetic code](../../scripts/audit_pose_origin_precision.py)
