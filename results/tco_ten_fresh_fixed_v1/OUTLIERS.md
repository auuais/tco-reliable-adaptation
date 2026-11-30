# Fresh ten-update surface outliers

Three sites crossed the +5% supplied-camera allowance in the observed matched seeds. The relative change is the ratio of arm medians within each site. The grounds for the primary result remain the [signed scores and full cohort coverage](fresh_verdict.md).

| Site | Matched seeds | Supplied accuracy, Full → Packed | Supplied completeness, Full → Packed | Native accuracy / completeness change |
|---|---:|---:|---:|---:|
| ARKitScenes 382321 | 3/3 | 1.75 → 1.94 mm (+10.72%) | 1.72 → 1.84 mm (+7.22%) | +9.50% / +8.79% |
| Hypersim ai_010_003 | 3/3 | 123.89 → 131.71 mm (+6.31%) | 89.44 → 95.69 mm (+6.99%) | +6.45% / +6.94% |
| Hypersim ai_011_007 | 2/3 | 7.96 → 8.55 mm (+7.48%) | 6.68 → 6.90 mm (+3.37%) | +1.87% / +0.18% |

ARKitScenes 382319 accounts for most of the apparent equal-site improvement in that dataset. Its supplied errors were 8.52 → 3.65 mm and 7.05 → 2.79 mm. Its native changes were −0.74% and +3.54%. Leaving that site out changes the five-site supplied averages to +0.93% accuracy and +0.38% completeness on the observed pairs. [Paired estimates](fresh_verdict.json)

## Controlled readout checks

The same supplied poses, intrinsics, depth support and reference points were used for every cell. The shared-multiplier columns compare both saved depths under a single final multiplier. The own-multiplier column shows the registered endpoints. The choice of blocks was exploratory and followed the frozen outlier rule after scoring. These checks leave the deployed candidate and the verdict based on the registered scores. [Selection rule](../../docs/TCO_TEN_OUTLIER_RULES.md) · [Full seed and frame ledger](outlier_diagnostics.json)

| Selected seed and metric | Own final multipliers | Shared Full10 multiplier | Shared PackedStorage10 multiplier |
|---|---:|---:|---:|
| ARKitScenes 382321, seed 7, accuracy | 1.819 → 2.206 mm | 1.819 → 2.676 mm | 2.225 → 2.206 mm |
| ARKitScenes 382321, seed 7, completeness | 1.838 → 2.431 mm | 1.838 → 2.056 mm | 1.996 → 2.431 mm |
| Hypersim ai_011_007, seed 777, accuracy | 7.874 → 8.712 mm | 7.874 → 8.723 mm | 7.850 → 8.712 mm |
| Hypersim ai_010_003, seed 7, completeness | 78.91 → 89.62 mm | 78.91 → 86.69 mm | 81.51 → 89.62 mm |

**ARKitScenes 382321.** The site-level increases are 0.19 mm for accuracy and 0.12 mm for completeness. All three seeds have positive supplied changes in both metrics. In seed 7 the accuracy gap nearly disappears with the packed multiplier, while the Full10 multiplier widens it. The completeness gap persists under both common multipliers, at about 0.22 mm and 0.44 mm. The packed final multiplier was 0.3294 versus Full10’s 0.3420, and the median packed raw depth was 1.9–2.2% larger in each of five equally supported views. The observed accuracy is sensitive to the readout multiplier. The saved depth also contributes to the completeness difference.

**Hypersim ai_011_007.** The missing seed 7 ordinary surface leaves two matched seeds. Supplied accuracy rose +4.39% in seed 77 and +10.64% in seed 777. The latter gap remains around 0.85 mm at both common multipliers of 3.3851 and 3.3792. Its median packed/full raw depth ratio across the five views ranged from 0.9993 to 1.0038. Native accuracy rises 0.03 mm on that seed. The larger difference with supplied cameras persists when the final multiplier is held fixed. The separate native readout changes both geometry and projection scale, so these endpoints do not isolate its camera contribution.

**Hypersim ai_010_003.** The site-level changes were +7.82 mm accuracy and +6.25 mm completeness. Supplied completeness rose +13.57%, +3.17% and +8.58% in seeds 7, 77 and 777. In seed 7, the gap remains +7.78 mm and +8.11 mm at the common Full10 and packed multipliers, respectively. The ratio of packed to Full10 raw depth was 1.005–1.012 at the median across the five views, with 127,549–146,717 valid reference pixels per view. Native completeness also rose 10.53 mm in that seed. The saved depth difference persists after controlling the final multiplier. The shared depth-scale change moves both errors but cannot account for the measured gap.

All six ordinary endpoint controls reproduced both directed errors within 0.00005 mm, inside the 0.02 mm tolerance. The interventions act on already adapted depth. The upstream numerical mechanism remains unresolved in all three fresh blocks. [Original and crossed scores, scale spread and matched support](outlier_diagnostics.json)

## Missing ordinary reconstructions

All five missing Full10 jobs ended at the bounded occupied deadline after 575.75–576.42 seconds. Logs printed four to seven update lines and contained backward-engine stack samples. The logs had no explicit CUDA out-of-memory marker. The evidence locates where the host was waiting during those partial runs. The time spent in individual GPU operations, allocator effects during each stall, and missing surface errors remain unknown. [Terminal and timing records](sealed_model_predictions.json) · [Hardware trace summaries](outlier_diagnostics.json)
