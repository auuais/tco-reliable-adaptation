# Five-view TCO efficiency and accuracy verdict

The narrower cache reduced peak live GPU allocation by **21.8%** and finished **1.37× faster** than ordinary ten-update TCO across Office and Courtyard. Office exceeded both reconstruction-error margins, which stopped the hybrid before fresh evaluation. Three-run fusion increased mean accuracy error and closed at development. The offline teacher pilot reached a local runtime limit before training. [Stress replay](a_hybrid_selection_stress.md) · [Fusion replay](b_development_summary.md) · [Teacher audit](a_distillation_teacher_audit.json)

## Ten updates per method

Accuracy is mean predicted-to-reference surface distance. Completeness is mean reference-to-predicted distance. Both are measured against the reference surface after alignment. Relative changes below use the mean of within-scene ratios, with the median of three matched seeds per scene and arm. Negative error changes are improvements.

| Narrow versus ordinary TCO 10 | Accuracy error change | Completeness error change | Scene speedup | Peak live saving |
| --- | ---: | ---: | ---: | ---: |
| Three development rooms | −1.03% | −1.59% | 2.39× | 21.77% |
| Office and Courtyard | +11.01% | +9.74% | 1.37× | 21.80% |

Development error upper 95% bounds were **+4.74%** and **+8.09%**, above the fresh evaluation limits of +1% and +3%. On Office, the errors increased by 6.081 mm and 6.814 mm, or 21.63% and 19.91%. On Courtyard, they changed by +6.073 mm and −5.979 mm, or +0.39% and −0.43%. The Office result missed both margins across all three seeds. Six separately launched stress rescoring checks agreed within 1.2 × 10⁻¹² mm. [Development results](a_hybrid_selection_development.md) · [Stress results](a_hybrid_selection_stress.md) · [Independent rescores](a_stress_hybrid_rescore_coverage.json)

Against Cache10, Narrow had nearly the same stress runtime, used 2.39% more peak live memory, and changed accuracy and completeness error by −3.45% and +0.65%. Its engineering check reproduced all 737 comparisons in the cached and uncached runs. The wider first-update refresh attained a 2.17× development speedup versus Full10, with 1.03% peak live savings. Under the registered ranking, only Narrow entered the stress cohort. [Hybrid selection](a_hybrid_stress_entry.json) · [Narrow engineering](a_narrow_engineering.json)

### Other controls

| Narrow on identical development windows | Accuracy error change | Completeness error change |
| --- | ---: | ---: |
| Archived image-only VGGT | −6.94% | −12.24% |
| Frozen VGGT depth placed in the supplied camera rig | −13.36% | −3.96% |
| Archived standard TCO 5 | −6.07% | −6.99% |
| Archived standard TCO 6 | −3.32% | −3.92% |
| Archived standard TCO 40 | −3.50% | −5.16% |

These are descriptive comparisons of saved geometry on three development windows. The registered same-stack equal-time comparison required a qualifying nominee. The current Full40 rerun delivered six of nine endpoints, leaving the across-room Full40 comparison and the 4× speed and 23.6% memory targets unresolved. All 36 registered ten-update core cases, nine Narrow development cases and 18 stress cases delivered scored predictions. [Comparator evidence](a_comparator_summary.json) · [Development coverage](a_development_summary.md)

## Forty-update fusion

CPU fusion took the median of aligned, reprojected log depth across three saved TCO runs. It increased accuracy error by **2.55%** and reduced completeness error by **0.58%** versus the mean of the three ordinary Full40 runs. Against the mean of the matched reprojected runs, both errors increased, by **2.22%** and **1.30%**. Fire was the sole scene with lower accuracy error versus ordinary Full40. All 24 registered accuracy evaluations and four independent rescores completed. The failed development gate closed the branch before late-trajectory averaging or an ordinary 120-update comparison. [Native and reprojection controls](b_development_summary.md)

## Offline teacher pilot and held-out decision

All six preregistered ARKitScenes Training visits reached their 1,200-second watchdog on both the first attempt and the unchanged retry. The local queue finished with **0/6 usable teacher predictions** after about four hours. Neither offline arm ran. The operational result applies to the registered 40-update worker and 8.75 GiB cap on this RTX 3080. The pilot provides no estimate of the accuracy effect of training a suffix initialization. [Locked public visits](arkit_teacher_intake.json) · [All attempt outcomes](a_distillation_teacher_audit.json) · [Branch closure](a_distillation_local_inconclusive.json)

Neither direction earned fresh evaluation on ARKitScenes Validation or Hypersim. The strongest result is the reproducible local speed and memory reduction, together with the measured sensitivity of geometry to the room. The registered results provide no basis for a rental test. RunPod spend was **$0**. The saved inputs, predictions, scores and failure receipts were checked across two local volumes. [Selection lock](nominees.json) · [Final archive](archive_final.json)
