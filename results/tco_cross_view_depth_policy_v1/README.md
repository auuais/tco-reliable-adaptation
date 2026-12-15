# Can cross-view depth disagreement tell us when TCO40 will help?

The [December 15 CPU follow-up](TRIGGER_ANALYSIS.md) examines the four helpful and eight harmful triggers and proposes the next pre-update test on the RTX 3080.

**The registered depth rule failed as a reason to adapt when the cameras already agreed.** Across 16 fresh five-view sites, its extra adaptations increased mean paired accuracy error by **26.68%** and completeness error by **30.44%** relative to the camera-only policy. Four of its 12 extra adaptations improved both errors and eight worsened both. On this cohort the camera-only rule kept the frozen reconstruction on every site.

| Policy | TCO40 runs | Mean accuracy / completeness error (mm) | Paired accuracy / completeness error change vs camera-only | Estimated mean / median time per site (s) | Maximum allocated GPU memory (GiB) |
|---|---:|---:|---:|---:|---:|
| Camera only | 0/16 | 38.44 / 38.77 | Reference | 3.34 / 3.16 | 6.51 |
| Camera plus depth | 12/16 | 47.22 / 50.24 | +26.68% / +30.44% | 256.29 / 89.57 | 7.82 |
| Always TCO40 with supplied focal lengths | 16/16 | 47.83 / 50.75 | +32.80% / +35.60% | 457.40 / 88.71 | 7.82 |

Lower is better in each numeric comparison. Percentages give each site equal weight by computing its percentage change first. Taking the ratio of raw mean errors instead gives increases of 22.83% and 29.58% for camera plus depth versus camera only. The native-camera controls averaged 40.78 / 43.88 mm for frozen VGGT and 47.76 / 50.76 mm for TCO40. [Machine-readable comparisons](summary.json)

**Against always TCO40**, camera plus depth reduced mean paired accuracy error by **4.36%** and completeness error by **3.99%**. All four skipped adaptations would have worsened both errors. The other 12 outputs were identical by construction. The rule also used **44.0% less estimated mean time** than always adapting. Median time was slightly higher, 89.57 versus 88.71 s. One particularly expensive skipped visit accounted for much of the mean saving. The depth rule met the registered 5% comparison with always adapting and the mean-time requirement. It failed the primary requirement to improve both errors over camera only.

## What the decision saw

Each site contributed one five-view reconstruction at 392 × 518. Before any adapted prediction or reference scoring, the decision used the frozen VGGT output and the supplied camera rig. If the cameras agreed, it projected the frozen depth maps into neighboring views. A larger score meant that the observed depths disagreed more across overlapping views. The cutoff of **0.39490%** was the median of three eligible, previously exposed sites. The cutoff and the fresh source identities were committed before fresh inference. [Registered plan](../../docs/TCO_CROSS_VIEW_DEPTH_POLICY.md) · [Development calibration](development_threshold.json) · [Source lock](../../manifests/tco_cross_view_depth_policy_v1_sites.json)

The three policies share the same underlying predictions on each site. A skip returns frozen VGGT depth with supplied poses and intrinsics. An adaptation runs standard TCO for 40 updates and uses the adapted depth, pose and principal point with supplied focal lengths. The always-TCO40 comparator uses this same adapted readout. The study also scored each model with its own native cameras. The reference point clouds and depth masks were withheld from the decision and used for scoring. All error comparisons use identical reference-valid points within a site and the canonical similarity alignment followed by point-to-point ICP. They measure aligned surface errors. [Per-site results and exact frames](SITES.md) · [Evaluation code](../../scripts/score_tco_camera_reliability_policy_noise.py)

## Coverage and interpretation

The 12 Hypersim groups use distinct publisher-test scene prefixes. The four real ARKitScenes captures use distinct publisher visit/scan groups. The public metadata does not establish four distinct buildings. All 16 passed the original camera-agreement test. This experiment therefore tests the intended camera-agreeing subgroup directly. All 16 also contribute to the whole-cohort comparison.

The depth test had a connected five-view overlap graph on 11 of 12 synthetic sites and three of four real visits. It escalated nine of the 11 supported synthetic sites and all three supported real visits. On the other two sites, inadequate geometric support retained the frozen output. No site or frame was replaced. One locked Hypersim frame had zero reference pixels in the 0.2–10 m range. Its four neighbors supplied 49,541 scored pixels in total. [Reference support](fixed_reference_support.json) · [Exposure audit](source_exposure.json)

At the **same adaptation budget**, the rule did slightly better than random selection. Relative to the exact random-policy expectation, its excess accuracy error was smaller by **2.62 percentage points** and its excess completeness error by **0.51 points**. Of 55 admissible assignments, 9 matched or beat its accuracy and 13 matched or beat its completeness. Only Hypersim offered a choice among supported sites because all three supported real visits were selected. These marginal comparisons measure site selection at fixed cost. The additional adaptations still increased both errors relative to camera-only.

| Cohort | Extra TCO40 runs | Both-error wins / losses on extra runs | Paired error increase vs camera only, accuracy / completeness |
|---|---:|---:|---:|
| Hypersim, 12 sites | 9 | 3 / 6 | +14.52% / +21.83% |
| ARKitScenes, 4 visits | 3 | 1 / 2 | +63.14% / +56.27% |

Seven of the 12 switches worsened at least one error by more than 5%. Removing any one site leaves both aggregate errors worse. Without the largest real-site regression the increases are 11.91% and 19.71%. The descriptive 95% site-bootstrap intervals for the increases are 2.56–58.84% for accuracy and 5.48–62.22% for completeness. The resampling holds the observed 12:4 dataset mix fixed. Within supported Hypersim sites, Spearman correlations between the continuous disagreement score and adaptation benefit were −0.08 and −0.05. The three supported real visits gave −0.50 on both endpoints, with too few sites for a stable estimate.

![Adaptation benefit versus frozen depth disagreement on supported camera-agreeing sites](depth_selection.png)

Two cases show why detecting disagreement is easier than choosing a remedy. The largest synthetic disagreement, **42.93%** on `ai_031_008`, produced a small degradation after adaptation. On real visit `434650`, a much smaller disagreement of **0.92%** triggered a large degradation. Mean accuracy / completeness errors went from **18.23 / 28.04 mm** frozen to **63.48 / 81.72 mm** adapted. The native-camera readouts also worsened, from **18.66 / 29.70 mm** to **64.12 / 82.67 mm**. Changing the final focal-length readout alone cannot explain this case. The measurements do not isolate which change during adaptation caused it. [Real-site evidence](cells/arkit__434650__42898811.json) · [Synthetic-site evidence](cells/hypersim__ai_031_008__cam_00.json)

The reprojection score can respond to occlusions, calibration or translation error, and cross-view depth inconsistency. A consistent depth bias can also escape this test. These 16 sites were chosen to study the conditional question. They do not estimate how frequently a deployment will encounter camera agreement across datasets.

## Runtime and repeatability

The feature itself averaged **32.6 ms** per site after frozen outputs were resident in host memory. Most of the additional time came from the 12 TCO40 executions. The table composes measured model, screening and readout times after checkpoint loading. It includes the separate frozen screening pass on adapt branches. Disk staging, device-to-host transfer for the decision, process startup and score evaluation are outside the deployment estimates.

All 16 primary pairs and the two independently executed, prespecified seed-7 repeats completed on one local RTX 3080. ARKitScenes visit 434641 timed out after 45.0 minutes on its first attempt and finished in 50.6 minutes on a fresh attempt. Its unsupported depth check retained the frozen output. Adapting would have increased errors by 3.61% and 11.92%. Across 35 local model attempts the hardware was occupied for 248.82 minutes. Elapsed time through the final CPU score was 250.66 minutes. RunPod spend was **$0**.

Neither repeat reversed the direction of either error. Compared with its primary execution, the adapted output on `ai_024_002` worsened by 4.28 / 4.66 mm. On `ai_026_002` it worsened by 3.20 / 1.56 mm. The first repeat took 36.7 minutes versus 4.0 minutes on its primary execution. This limits claims about latency on a different workstation or even on a second run of the same site. [Full timing, failed attempt and repeat sensitivity](RESOURCES.md)

## Reproduction

The public CPU check recomputes the paired analysis and verifies decision, input, score and repeat provenance. Run these commands from the repository root.

```sh
python -B scripts/check_tco_cross_view_depth_release.py
python -B scripts/report_tco_cross_view_depth_policy.py
```

The local inference runner uses the published input checksums, original study image, VGGT checkpoint and separate model/reference packets. The first TCO40 execution admitted for each site supplies its primary scores. Independent repeats follow the fixed site order. The per-site appendix links the frozen decision and the matching scored geometry. [Packet roster](fresh_packets.json) · [Local runner](../../scripts/run_tco_cross_view_depth_policy.py) · [Timing and repeats](RESOURCES.md)
