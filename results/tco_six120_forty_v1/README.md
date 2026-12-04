# PackedStorage40 on a 10 GB RTX 3080

PackedStorage40 produced a scored five-view reconstruction on the first attempt for **120 of 120 windows**. Standard TCO40 delivered **51 of 120** on its first attempt. Both methods eventually delivered on the same pass for **99 windows**. On those 99, PackedStorage40 reduced warm reconstruction time by **14.47%** and peak allocated GPU memory by **21.28%**. Supplied-camera accuracy error increased **0.91%** and completeness error increased **1.05%**. RunPod cost was **$0**. [Full results and intervals](completion_only/public/report.md)

## What changed at forty updates

PackedStorage40 uses the PackedStorage10 implementation of frozen BF16 projection storage, direct parameter restoration, and source-view storage in the depth head. The same 384 FP32 LoRA tensors receive **40 consecutive Adam updates**. Standard TCO40 uses native storage and backward execution. Both arms use the same checkpoint, learning rate of 0.0003, five ordered images, cameras, seed, and final readout. On the first live KITTI pair, the first ten view permutations matched the archived ten-step runs, and both forty-step arms used identical view permutations through update 40. PackedStorage40 recorded all 40 depth-backward steps. [Worker](../../scripts/tco_frontier_40step_worker.py) · [Translation check](translation_check.json) · [Protocol](public/registration.json)

## Results by dataset

Each change is the paired geometric mean relative to standard TCO40. Lower is better in every column. Both geometry errors are distances to measured ground truth using supplied cameras. Accuracy measures distance from the reconstruction to the reference, and completeness reverses the direction. The overall row weights each dataset equally and accounts for shared physical sites in TUM RGB-D.

| Dataset | Matched / attempted | Accuracy error | Completeness error | Warm time | Peak allocated memory |
|---|---:|---:|---:|---:|---:|
| KITTI | 20 / 20 | −2.56% | −0.10% | −8.28% | −17.66% |
| Argoverse 2 | 20 / 20 | −0.47% | −1.11% | −7.72% | −21.98% |
| SUN3D | 20 / 20 | +3.21% | +2.44% | −10.19% | −21.98% |
| ARKitScenes | 5 / 20 | +4.01% | +4.57% | −34.96% | −21.98% |
| SceneNN | 14 / 20 | +0.43% | +0.95% | −12.90% | −21.98% |
| TUM RGB-D | 20 / 20 | +0.98% | −0.37% | −9.09% | −21.98% |
| **Equal-dataset estimate** | **99 / 120** | **+0.91%** | **+1.05%** | **−14.47%** | **−21.28%** |

The one-sided 95% upper bounds on the matched overall error increases were **2.78%** for accuracy and **3.09%** for completeness. Native-camera evaluation gave increases of **0.86%** and **0.84%**. Both supplied-camera errors stayed within 5% on **75 of the 99 individual windows**. The dataset-specific upper bounds exceeded 5% on SUN3D and ARKitScenes. KITTI and Argoverse 2 scores apply to the available LiDAR returns. [Comparison figure](public/paired_quality_resources.png) · [Per-window selections and receipts](completion_only/public/attempts_and_selection.json)

An independent calculation reproduced the two headline error changes from all 198 selected model results. A second CPU scorer also reproduced both reconstruction errors for both methods and both camera settings on one recovered ARKitScenes pair and one recovered SceneNN pair. The largest difference across those 16 measurements was below 0.000001 mm. [Supplemental audit](completion_only/public/independent_recovered_pairs_audit.json)

## What the timeouts tell us

Each attempt ran in a fresh process with an 8.75 GiB allocator cap and a 210-second occupied-time limit, including 30 seconds for teardown. The registered paired retry brought coverage from 51 to 92 windows. A separate completion-only pass added seven. Native TCO40 timed out on every attempt for 15 ARKitScenes and six SceneNN windows, so their relative geometry remains unknown. PackedStorage40 completed all **217 of its 217 launches**, including repeats. [First pass and registered retry](public/report.md) · [Completion-only sensitivity](completion_only/public/report.md)

Desktop headroom varied. After idle graphics apps closed between pairs, all 20 Argoverse 2 windows that had timed out under native TCO40 completed on the retry. Available memory and the order in which the two methods ran both changed across passes. On the four datasets with complete matched coverage, the equal-dataset estimates were **8.83% less warm time**, **20.92% less peak memory**, **0.27% higher accuracy error**, and **0.21% higher completeness error**. This descriptive check uses all 80 windows from those datasets. It gives a speed estimate independent of the five matched ARKitScenes windows. [Independent audit](public/independent_final_audit.json) · [Auditable dataset results](completion_only/public/summary.json)
