# Five-view pilot on Courtyard and Office

## Updated three-seed comparison with packing alone

All 15 paired runs are now available for the two optimized methods. Both packed the frozen projections, trained the same 384 adapter tensors for ten updates, used the same five views and produced supplied-camera reconstructions. Adding source-view depth activation storage reduced measured peak live GPU memory on **15 of 15 pairs**, by another **608 MiB** on the three 7-Scenes inputs and **542 MiB** on the two ETH3D inputs. The equal-room mean peak reduction was **8.64%**. All 30 runs finished without an allocator retry.

| Development group | Accuracy error change | Completeness error change | Scene time change | Peak live memory change |
|---|---:|---:|---:|---:|
| Three 7-Scenes rooms | −1.83% | −1.50% | −7.84% | −8.86% |
| Two ETH3D scenes | +2.20% | −0.36% | −7.75% | −8.31% |
| All five, equal room weight | **−0.22%** | **−1.05%** | **−7.81%** | **−8.64%** |

The one-sided 95% upper error changes across the five exposed rooms were +3.50% for accuracy and +3.72% for completeness. Individual dataset bounds were wider. The additional storage optimization recorded a shorter scene time in every pair; the two methods ran in different sessions and only the storage arm required a quiet-CPU receipt at every launch. This table measures the incremental change over weight packing alone. Ordinary ten-step TCO and the fresh-site confirmation have their own comparisons. [Room medians, paired resource deltas and independently replayed bounds](incremental_three_seed.json)

Timing from the beginning of checkpoint loading through the CPU point-cloud output also favored the combined method by **10.32%** on average. Peak memory reserved by the CUDA allocator fell **3.82%**. The latter includes cached unused blocks, which explains why it can differ from the reduction in live tensors. Container startup and reference scoring are outside the cold timer. [Matched warm and cold timings, live and reserved memory](../cold_resources_incremental.json)

## Original two-room pilot

Packing the frozen transformer projections and keeping one source view’s depth-head activations cleared the registered pilot. With ten optimizer updates in both arms, the combination lowered the equal-room mean accuracy-error ratio by 5.27% and the completeness-error ratio by 7.08% relative to ordinary TCO10 with the same supplied-camera readout. It saved 22.02% of peak allocated GPU memory. These measurements cover two exposed rooms and one seed. The next registered screen adds Fire, Chess and Electro.

| Room and method | Accuracy error (mm) | Completeness error (mm) | Scene time (s) | Peak allocated (MiB) | Allocator retries |
|---|---:|---:|---:|---:|---:|
| Courtyard, ordinary TCO10 | 408.79 | 339.86 | 30.98 | 7,681.41 | 0 |
| Courtyard, source storage | 523.63 | 453.02 | 25.81 | 7,138.93 | 0 |
| Courtyard, packing plus source storage | 375.33 | 286.73 | 21.62 | 5,986.09 | 0 |
| Office, ordinary TCO10 | 22.14 | 24.63 | 188.09 | 8,009.66 | 2 |
| Office, source storage | 24.78 | 25.42 | 27.39 | 7,402.11 | 0 |
| Office, packing plus source storage | 21.62 | 24.99 | 23.30 | 6,249.26 | 0 |

Both geometry errors are distances to or from the registered ground-truth surface. Lower is better. Each comparison pairs the same five input images, seed 17, all 384 trainable LoRA tensors and ten completed Adam updates. All forty observed depth-gradient supports matched their renderer source exactly. Each of the four candidate runs finished without an allocator retry. Rerunning the surface scorer in a separate CPU process reproduced all four cases to within $1.44\times10^{-11}$ mm.

**What the combined intervention bought.** Compared with packed projections alone, source storage reduced the full-model peak by another 542.47 MiB on Courtyard and 607.55 MiB on Office. The retry-free times were 21.62 s versus 21.73 s on Courtyard and 23.30 s versus 23.92 s on Office. The incremental evidence favors the storage benefit. Against ordinary TCO10 on Courtyard, the combined method ran 1.43× faster. The ordinary Office run encountered two allocation retries, so its elapsed-time ratio of 8.07× also reflects memory pressure.

**Why only the combined arm advances.** Plain source storage saved 7.32% of the whole-model peak on average, but increased both supplied-camera errors, by 20.00% and 18.26%. Relative to ordinary native-camera outputs, its four per-room changes were within ±1.34%. Camera choice changes how a depth prediction places points into the common scene. The pilot cannot assign the difference to a particular numerical operation. Native-batch replay qualified the local signed gradients, and the end-to-end test measured the full adaptation trajectory and geometry readout. The two results address different questions.

The advances and closures follow the original gate using equally weighted room error ratios. The two additional registered seeds would measure repeatability on the same five rooms. Independent generalization requires the separately sealed ARKitScenes and Hypersim cohorts. RunPod spending was $0. [Signed pilot decision](pilot_decision.json) · [Per-case resources and source masks](pilot_resource_receipts.json) · [Release-time score rows](https://github.com/auuais/tco-reliable-adaptation/blob/02fe3bd/results/tco_frontier_v1/depth_storage/gpu_rows.json) · [Gradient qualification](qualification.md)

## Five-room extension at the first seed

| Room | Accuracy error change | Completeness error change | Peak saved | Compound time | Ordinary/compound speed |
|---|---:|---:|---:|---:|---:|
| Chess | +2.45% | +8.30% | 1,760 MiB | 23.45 s | 5.81× |
| Courtyard | −8.19% | −15.63% | 1,695 MiB | 21.62 s | 1.43× |
| Electro | +13.83% | +9.00% | 1,695 MiB | 20.59 s | 1.37× |
| Fire | +2.31% | +2.40% | 1,760 MiB | 22.35 s | 1.47× |
| Office | −2.35% | +1.47% | 1,760 MiB | 23.30 s | 8.07× |

The compound’s mean error changes across five rooms were **+1.61% for accuracy and +1.11% for completeness**, and its mean peak reduction was **22.02%**. Three rooms passed both error limits individually. Chess missed on completeness, and Electro missed on both. All fifty source forecasts in the compounded runs matched the gradient support, across both image sizes. Relative to ordinary native TCO, the compound with supplied cameras lowered the five-room errors by 13.14% and 19.31% at this seed. Relative to packed projections alone with the same supplied readout, it changed errors by +1.67% and −0.15%.

Both methods had zero allocator retries on Courtyard and Electro. Each of the other ordinary controls experienced allocation pressure. The ordinary Chess control also timed out once before its successful retry; the times in the table compare successful scene measurements. Each combined run had zero retries. The next registered step evaluates seeds 117 and 1017 on the same five inputs using the existing ordinary and packed controls. [Signed five-room decision](extension_decision.json) · [Extension resource receipts](extension_resource_receipts.json) · [Release-time score rows](https://github.com/auuais/tco-reliable-adaptation/blob/6e01ddf/results/tco_frontier_v1/depth_storage/gpu_rows.json)

At this first seed, the one-sided 95% bootstrap upper error changes across rooms were +7.00% and +7.21%. Both exceed the final 5% noninferiority margins. The same bootstrap gave an upper peak-memory change of −21.98%. This developmental result supports replication, with uncertainty still material for surface quality.
