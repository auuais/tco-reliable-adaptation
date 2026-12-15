# Does the camera-precision fix improve TCO10 on fresh sites?

**The fix reduced native reconstruction accuracy error by 1.77% and completeness error by 0.19%. It missed the registered target of at least 5% lower native accuracy error.** When both methods used the same supplied cameras and depth normalization, accuracy error fell 5.18% and completeness error changed by +0.006%. The 95% accuracy interval crossed zero in both camera settings. The supplied-camera result merits independent replication, particularly on real captures.

The RTX 3080 completed all 108 runs across 12 fresh five-view sites. All three seeds and all repeats are included. RunPod cost was **$0**. The evaluation plan was public before site selection, the sites and frames were public before reference decoding, and the input and reference hashes were public before inference. [Preregistration](../../docs/TCO_PRECISION_FRESH_SITES.md) · [Source selection](../../manifests/tco_precision_fresh_sites_v1_sites.json) · [Packet roster](fresh_packets.json)

## Errors relative to stock TCO10

Each method was measured against the same reference surface. Accuracy error is the average distance from a predicted point to its nearest reference point. Completeness error reverses the direction and measures how far the reference surface is from the prediction. A negative percentage favors the fix. Millimeters below are geometric means. For percentages, the analysis pairs the methods at each seed, averages log ratios within site and gives each dataset half the weight. The 12 sites are the units of uncertainty.

| Cameras used to reconstruct | Stock accuracy → fix (mm) | Accuracy change | Stock completeness → fix (mm) | Completeness change |
|---|---:|---:|---:|---:|
| Native model cameras, primary | 12.964 → 12.734 | **−1.77%** | 13.176 → 13.151 | **−0.19%** |
| Supplied cameras, shared frozen scale, normalized depth | 13.728 → 13.018 | **−5.18%** | 13.0036 → 13.0043 | **+0.006%** |
| Supplied cameras, shared frozen scale only | 13.899 → 13.100 | −5.75% | 13.105 → 13.004 | −0.77% |
| Supplied cameras, each output's fitted scale | 13.777 → 13.120 | −4.77% | 13.167 → 13.244 | +0.59% |

Only the camera-prior arithmetic changed during fitting. The fix constructs the first-camera-relative pose targets in FP64 and evaluates the predicted pose and its loss in FP32. Both arms used the same images, input camera priors, starting LoRA factors, view order, ten optimizer updates and original world origin. All four evaluations use the same final output from each fit. The normalized supplied readout uses the frozen VGGT camera scale and divides adapted depth by its median ratio to frozen depth. These scores measure surface shape after similarity alignment and rigid ICP. Absolute metric scale remains an open question. [Method and evaluation definitions](../../docs/TCO_PRECISION_FRESH_SITES.md) · [All 144 matched seed and readout rows](paired_scores.csv)

Frozen VGGT provides context. With native cameras, stock TCO10 lowered accuracy and completeness errors by **11.58% and 14.11%** relative to frozen VGGT. The precision fix lowered them by **13.15% and 14.27%** against the same baseline. The 1.77% and 0.19% above measure the additional change relative to stock TCO10. [Full comparisons with frozen VGGT](geometry_summary.json)

## How the result varied across sites

| Fresh validation sites | Native accuracy | Native completeness | Supplied, normalized accuracy | Supplied, normalized completeness |
|---|---:|---:|---:|---:|
| Hypersim, six rendered scene families | −2.48% | −0.99% | −2.42% | −1.85% |
| ARKitScenes, six real capture groups | −1.07% | +0.63% | −7.85% | +1.90% |

Native accuracy improved at six of 12 sites, and both native errors improved at four. The strongest native site was Hypersim `ai_047_009` at **−12.74% accuracy and −9.56% completeness**. ARKitScenes visit `468076` had the largest site-average native regression at **+5.28% and +3.75%**. It was the only site above +5% in either native error. Three of the 36 individual site–seed pairs exceeded +5%. The largest single-seed regression was `ai_006_007`, seed 7, at **+11.85% and +15.63%**. Its three-seed effect was **+1.75% and +3.10%**.

With supplied cameras and normalized depth, accuracy improved at eight of 12 sites, including five of the six real captures. ARKitScenes `471940` supplied the largest site-average accuracy gain, **−27.52%**, with **+2.18%** completeness error. Leaving that visit out reduced the pooled supplied-camera accuracy gain from **5.18% to 2.87%**. Visit `468076` showed the tradeoff between the two errors. Its supplied-camera accuracy error fell **6.85%**, while its completeness error rose **9.12%**. ARKitScenes uses device LiDAR and camera tracking from the same capture system. Independent scene metrology would strengthen a follow-up. [Per-site and per-seed values](paired_scores.csv)

![Paired changes in accuracy and completeness on each fresh site, with intervals across sites and repeat sensitivity](paired_geometry.png)

## Uncertainty and repeatability

| Paired error change | Two-sided 95% interval across sites | Range after dropping one site | Range across all observed seed-7 repeat substitutions |
|---|---:|---:|---:|
| Native accuracy | −4.94% to +1.50% | −2.38% to −0.67% | −2.92% to −0.25% |
| Native completeness | −2.77% to +2.46% | −0.59% to +0.72% | −1.40% to +1.11% |
| Supplied, normalized accuracy | −11.41% to +1.50% | −6.13% to −2.87% | −7.36% to −3.73% |
| Supplied, normalized completeness | −4.26% to +4.46% | −0.70% to +1.53% | −1.92% to +1.21% |

The one-sided 95% upper bounds for native accuracy and completeness were **+0.88%** and **+1.94%**. Completeness cleared its +5% ceiling. Native accuracy fell short of its −5% target on the point estimate, the upper bound, every site omission and every selection of the observed repeats. Across those substitutions the native accuracy advantage remained small and in the same direction. Intervals across independent sites also allow a small average increase in error. The 16,777,216 repeat substitutions exhaust the observed choices for the two arms at seed 7. They quantify sensitivity to these executions. Generalization to new sites is a separate uncertainty. [Estimates, confidence bounds and attaining repeat assignments](geometry_summary.json)

The preceding four-site experiment found **6.12% lower native accuracy error**, along with evidence that the fix stabilized the gradient when the coordinate origin changed. These 12 fresh sites support a smaller native reconstruction effect. The strongest follow-up is a predeclared fixed-camera comparison on fresh real sites with a surface reference acquired independently of the supplied camera trajectory. Keep stock TCO10 as the native comparison. [Earlier gradient and reconstruction evidence](../tco_coordinate_invariance_v1/README.md)

## Coverage and verification

- Six Hypersim validation families and six ARKitScenes validation capture groups contributed five images each. Hypersim has rendered metric reference geometry. ARKitScenes has device LiDAR reference samples. The real groups were separated with publisher visit and laser-scan linkage. Freshness is relative to this project's recorded experiments and source inventories. Foundation-model pretraining exposure is unknown. [Selection audit](source_exposure.json)
- There were 72 primary fits at seeds 7, 17 and 42, 24 independent repeats of both arms at seed 7, and 12 frozen VGGT controls. All 108 outputs have all four readouts. Every model used the local RTX 3080. Peak allocated memory was **7.82 GiB** and peak reserved memory was **8.71 GiB**, within the **8.75 GiB** cap. [Fit, resource and scoring evidence](fits.json)
- Two first attempts timed out. Hypersim `ai_019_008` stock at seed 17 reached update 6, and `ai_050_002` precision fix at seed 17 reached update 8. Both fresh-process retries completed all ten updates in 64.6 and 67.9 seconds respectively. Both use their originally registered data, seed and method. No site or score was dropped. [Attempt ledger](fits.json)
- Independent CPU geometry remeasurement on the first-ranked site in each domain checked both methods at seed 7 with native and normalized supplied cameras. All eight readouts agreed within **0.000065 mm** with identical support counts. The check reconstructed the normalized supplied clouds in NumPy and used a separate nearest-neighbor implementation. It shared the registered Open3D rigid ICP procedure. [Cloud cross-check and tolerances](cloud_crosscheck.json)

The following commands replay the published statistics using Python 3.11 or later.

```sh
python -B -S scripts/check_tco_precision_fresh_sources.py
python -B -S scripts/report_tco_precision_fresh_sites.py check
python -B -S scripts/check_tco_precision_fresh_sites.py --crosscheck results/tco_precision_fresh_sites_v1/cloud_crosscheck.json
```
