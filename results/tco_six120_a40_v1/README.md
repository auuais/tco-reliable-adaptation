# SIX120 A40 comparison

The study used a single NVIDIA A40, six datasets, and 120 registered five-view windows. Standard TCO and PackedStorage used the same LoRA scope, update counts, camera priors, learning rates, and seed 7. Frozen VGGT used the RGB images and emitted both point maps from one forward pass.

## Direct VGGT baseline

Accuracy and completeness appear in that order. Positive gains mean lower error. Positive packed error changes mean higher error. The quality verdict requires both one-sided 95% upper bounds at or below 5%. Time and memory values average the paired geometric savings across datasets.

| Updates | Learning rate | Standard gain % | Packed gain % | Packed error change % | 95% upper bounds % | Both ≤5% | Warm / occupied / allocated saved % |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| 10 | 0.0003 | +7.87 / +16.94 | +7.80 / +17.61 | +0.11 / -0.84 | +1.40 / +0.70 | Yes | 21.63 / 10.60 / 46.20 |
| 10 | 0.001 | +10.17 / +16.75 | +7.53 / +12.74 | +3.18 / +4.73 | +8.52 / +9.44 | No | 21.28 / 10.61 / 46.20 |
| 40 | 0.0003 | +11.10 / +16.68 | +10.66 / +19.67 | +0.42 / -2.77 | +2.22 / +1.40 | Yes | 8.22 / 5.77 / 46.20 |
| 40 | 0.001 | +3.86 / +2.06 | +1.96 / +9.35 | +3.21 / -2.10 | +10.63 / +7.89 | No | 8.43 / 6.16 / 46.20 |

Each comparison uses 120 matched windows.

At learning rate 0.0003, both errors stayed within the +5% limits on **106/120** windows at 10 updates and **95/120** windows at 40 updates.

![Accuracy, completeness, warm time and memory in the SIX120 A40 comparison](benchmark.png)

## Frozen predicted-camera depth sensitivity

Accuracy and completeness gains in the same four configurations are shown below.

- At 0.0003 for 10 updates, standard gained **+9.98 / +9.06%** and packed gained **+9.90 / +9.82%**.
- At 0.001 for 10 updates, standard gained **+11.93 / +8.97%** and packed gained **+9.50 / +4.72%**.
- At 0.0003 for 40 updates, standard gained **+13.02 / +9.04%** and packed gained **+12.57 / +12.19%**.
- At 0.001 for 40 updates, standard gained **+5.74 / -6.61%** and packed gained **+4.14 / +1.25%**.

## Standard TCO40 at learning rate 0.001

Against TCO40 at 0.0003, accuracy and completeness errors changed by **+7.53 / +15.52%**. Both improved on **52/120** matched windows and both worsened on **52/120**. Against TCO10 at 0.001, the corresponding changes were **+6.65 / +13.44%** with both improving on **50/120**.

| Endpoint | Largest dataset increase vs 0.0003 | Worst relative window change | Largest window contribution to macro change |
| --- | --- | --- | --- |
| Accuracy | Argoverse 2 +26.79% | `av2__0bae3b5e_417d_3b03_abaa_806b433233b8` +224.73% | `tum_rgbd__freiburg3_teddy__w03` +2.17 pp |
| Completeness | Argoverse 2 +95.53% | `av2__02678d04_cc9f_3148_9f95_1ba66347dff9` +435.46% | `av2__02678d04_cc9f_3148_9f95_1ba66347dff9` +8.57 pp |

Leaving out Argoverse 2 as a sensitivity check changed the high-versus-low-rate results to +3.68% accuracy error and -0.49% completeness error.

The [rate audit](high_rate_tco40_audit.json) includes every matched window, both frozen comparisons, and leave-one-dataset-out sensitivity.

## Coverage and verification

Primary coverage was **1,080/1,080** scores, with 1,080 scored on first attempts. Diagnostic coverage was **60/60** scores. The independent CPU replay verified every released score. The six-window pilot qualified both raster shapes and remains in the registered primary roster.

The LoRA initialization and view-order audit recorded 0 windows with mismatches.

The six pilot repeats at learning rate 0.001 varied despite matching seeds, initial adapters, and view orders. For TCO10, mean accuracy and completeness errors changed by **+19.54 / +23.87%** relative to the first fits on those six windows.

Windows were weighted within recordings, recordings within physical sites, and datasets equally. Confidence bounds used 10,000 paired site bootstrap draws. Driving scores use measured LiDAR support.

[Full scoring report](scoring_report.md) · [Rental receipt](rental.json) · [Per-window evidence and receipts](evidence.json.gz) · [Registered plan](../../docs/TCO_SIX120_A40_PLAN.md)

```sh
python scripts/audit_tco_six120_a40.py --rebuild regenerated_primary_summary.json
```
