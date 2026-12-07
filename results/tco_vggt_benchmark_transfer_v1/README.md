# Does TCO's improvement over VGGT transfer?

We reproduced the official sparse 7-Scenes improvement to within **4.17 percentage points for accuracy and 4.56 for completeness** using VGGT's direct point head. On six additional datasets, standard TCO40 reduced the two errors by **12.03% and 18.25%** across the available matched windows. The paper's four-dataset averages were **49.44% and 51.73%**, a gap of **37.41 and 33.48 percentage points**. This is evidence that the size of the improvement depends on the evaluation setting. The original 7-Scenes measurements support a substantial benefit.

This comparison measures how much **standard TCO** reduces mean reconstruction accuracy error (prediction to reference) and completeness error (reference to prediction) relative to the same VGGT checkpoint using RGB alone. TCO receives camera pose and intrinsics priors. All scores use measured reference geometry. For each dataset, the percentage reduction is `100 × (1 − mean TCO error / mean frozen VGGT error)`. A positive percentage is an improvement.

![Dataset-level reductions in accuracy and completeness errors](transfer.png)

## Published benchmarks and official 7-Scenes replay

| Dataset | Accuracy error reduction | Completeness error reduction |
|---|---:|---:|
| ETH3D, Table 1 | 59.29% | 61.97% |
| DTU, Table 2 | 27.06% | 31.49% |
| 7-Scenes, Table 3 | 56.52% | 54.39% |
| NRGBD, Table 4 | 54.90% | 59.09% |
| **Equal-dataset average, calculated from Tables 1–4** | **49.44%** | **51.73%** |
| Official 7-Scenes, our TCO40 vs frozen point head | 52.35% | 49.83% |
| Official 7-Scenes, our TCO40 vs frozen depth and predicted cameras | 53.02% | 44.45% |

The paper follows the four point-map benchmarks of π³ and specifies its keyframe strides. Its released recipes use 40 updates on ETH3D, 7-Scenes and NRGBD, and 50 on DTU. The four-dataset average above gives each published percentage equal weight. It is our summary of the paper's rounded table entries. [Published tables and experimental setup](https://arxiv.org/html/2604.03878v1#S4.SS1) · [Transcribed values and analysis definitions](published.json)

Our replay covers all 18 official recordings in seven rooms. Sixteen recordings have five frames and the two Stairs recordings have three. Frozen inference ran on the RTX 3080 and used the checkpoint and ordered RGB packets of the archived A40 TCO40 runs. Both point clouds were evaluated against the same reference with the authors' evaluator. TCO improved both errors on 16 of 18 recordings against each frozen readout. The direct-head gaps from Table 3 were 4.17 and 4.56 percentage points. Resampling the seven rooms gives wide 95% intervals of 21.17–68.30% and 17.26–70.25% for the two reductions. [Matched results, intervals and provenance](../tco_official_7scenes_a40_v1/frozen_vggt/summary.json)

VGGT's direct point head predicts a 3D coordinate at each pixel. Its second readout uses the predicted depth and camera parameters to produce the point cloud. Both are image-only. The upstream evaluation script contains a commented image-only call requesting `world_points`. The paper's tables do not identify the exact readout used to generate their VGGT rows. Reporting both exposes sensitivity to that choice. [Released evaluation code](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/evaluation/mv_recon/eval_vggt.py#L100)

## Six additional datasets

We ran frozen VGGT on the RTX 3080 for all 120 registered five-view windows and scored both image-only readouts. We matched them to existing standard TCO runs using the ordered images, decoded packet and reference hashes, and valid reference points. TCO10 scored on all 120. TCO40 supplied matched scores on 99. The other 21 TCO40 runs timed out. In each dataset, we average windows within recordings, recordings within physical sites, and then sites. This accounts for repeated physical sites in TUM RGB-D. The main TCO40 comparison contains 82 physical sites. This follow-up used **$0 of RunPod compute**. [Frozen scores and input receipts](../tco_six120_forty_v1/frozen_native/rows.json) · [TCO40 selection](../tco_six120_forty_v1/completion_only/public/attempts_and_selection.json)

| Dataset | TCO40 matched | Accuracy reduction vs point head | Completeness reduction vs point head | Accuracy reduction vs frozen depth | Completeness reduction vs frozen depth |
|---|---:|---:|---:|---:|---:|
| Argoverse 2 | 20/20 | 1.22% | 7.27% | 1.62% | 0.26% |
| ARKitScenes | 5/20 | −0.21% | 3.62% | −6.95% | −15.98% |
| KITTI | 20/20 | 14.62% | −3.25% | 13.17% | −7.65% |
| SceneNN | 14/20 | 21.75% | 33.59% | 26.12% | 23.75% |
| SUN3D | 20/20 | 24.09% | 34.47% | 26.93% | 25.16% |
| TUM RGB-D | 20/20 | 10.72% | 33.82% | 19.17% | 30.05% |
| **TCO40, equal-dataset average** | **99/120** | **12.03%** | **18.25%** | **13.34%** | **9.27%** |
| TCO40, four fully scored datasets | 80/80 | 12.66% | 18.08% | 15.22% | 11.96% |
| TCO10, all six datasets | 120/120 | 8.19% | 17.19% | 10.33% | 9.33% |

Against the direct point head, TCO40 reduced both errors on **63 of 99** individual windows. Resampling physical sites within each of the six datasets gives descriptive 95% intervals of **3.79–19.48%** for the average accuracy reduction and **8.37–26.50%** for completeness. These intervals condition on the scored windows and the six chosen datasets. Driving scores measure the surface at observed LiDAR returns. [Per-window results, four aggregation rules and intervals](extended_direct.json) · [Frozen depth comparison](extended_depth.json)

### Could the timeouts close the gap?

The frozen baseline is known for all 120 windows. Assigning exactly zero error to every missing TCO40 result gives a mathematical upper bound on the possible full-roster gain while retaining the 99 observed results. Even in that extreme case, the six-dataset average could reach at most **27.60% accuracy and 33.87% completeness** against the point head. Both are more than five percentage points below the published four-dataset averages. The corresponding bounds against frozen depth are **29.69% and 28.19%**.

### What the comparison supports

The authors' large official 7-Scenes benefit is reproducible. Their benchmark mix gives a much larger average gain than our extended mix under the tested recipe. A claim of selective reporting would require independent evidence about how the authors chose or excluded results. The paper explicitly describes following an earlier benchmark. Other differences include the indoor and driving scene mix, sparse LiDAR support, the scoring implementations and dataset-specific adaptation settings. The official 7-Scenes recipe uses a learning rate of 0.001. The extension used a fixed rate of 0.0003 across datasets. A controlled study that crosses both rates on the same recordings would help separate recipe sensitivity from dataset sensitivity.

### Replaying the aggregate

The CPU analysis joins the published TCO ledgers to the frozen score receipts. Run these commands from the repository root to reproduce both summaries and the figure.

```text
python scripts/report_tco_six120_frozen_native.py --readout direct --output results/tco_vggt_benchmark_transfer_v1/extended_direct.json
python scripts/report_tco_six120_frozen_native.py --readout native --output results/tco_vggt_benchmark_transfer_v1/extended_depth.json
python scripts/plot_tco_vggt_benchmark_transfer.py
```
