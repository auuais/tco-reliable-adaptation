# Fixed-image camera prior perturbations

All 24 registered window-condition pairs and all four clean repeats completed and scored. Each condition used the same four exposed 7-Scenes windows, five identical 224×294 images per window, the same clean reference mask, and model seed 7. The rotation perturbation changed each view about its own camera center with one registered direction realization per window. The focal perturbation changed both supplied focal lengths and preserved the principal point. The 224×294 raster is an off-protocol stress test.

Each percentage pair reports the mean per-window relative change in accuracy error and completeness error, in that order. Positive values indicate larger error. The first three numerical columns compare against archived clean-training TCO40 with clean supplied-camera projection. The fourth compares the noisy-trained, noisy-projected geometry with frozen depth projected using the same noisy cameras.

| Perturbation | Noisy training, clean projection | Clean training, noisy projection | Noisy training and projection | Both vs frozen with noisy cameras | Harm >5% vs frozen |
|---|---:|---:|---:|---:|---:|
| Focal ×1.03 | +4.47% / +6.50% | -1.85% / -0.99% | +2.34% / +5.11% | -20.41% / -9.21% | 0/4 |
| Focal ÷1.03 | +2.27% / -3.73% | +3.41% / +1.57% | +5.23% / -2.48% | -21.92% / -20.18% | 0/4 |
| Focal ×1.10 | +7.37% / +14.14% | -1.42% / -2.35% | +2.59% / +9.76% | -18.50% / -2.79% | 1/4 |
| Focal ÷1.10 | +1.21% / -5.58% | +15.53% / +6.88% | +12.88% / +1.32% | -22.54% / -20.76% | 0/4 |
| Rotation 1° | +3.28% / +6.33% | +4.59% / +0.13% | +7.11% / +5.89% | -20.70% / -10.79% | 0/4 |
| Rotation 2° | -1.40% / +0.72% | +13.21% / +2.87% | +12.79% / +5.30% | -20.95% / -13.54% | 0/4 |

Replacing only the adapted output's focal lengths preserved native poses and the native principal point. The first numerical column below applies noisy focal priors during training and clean focal lengths at readout. The second keeps clean training and uses noisy focal lengths only at readout. The third changes both and compares against the clean supplied-focal arm. The last comparison uses frozen depth read out with the same noisy supplied camera.

| Focal perturbation | Training only | Readout only | Training and readout | Both vs frozen with noisy cameras | Harm >5% vs frozen |
|---|---:|---:|---:|---:|---:|
| Focal ×1.03 | +2.04% / +2.79% | -1.86% / -1.15% | -0.23% / +1.38% | -17.89% / -11.14% | 1/4 |
| Focal ÷1.03 | -3.28% / -9.32% | +2.92% / +1.49% | -0.39% / -7.63% | -21.88% / -23.30% | 0/4 |
| Focal ×1.10 | +6.22% / +9.63% | -2.63% / -2.20% | -1.56% / +6.30% | -17.05% / -4.61% | 1/4 |
| Focal ÷1.10 | -4.99% / -12.50% | +12.67% / +5.89% | +4.95% / -6.44% | -22.90% / -25.21% | 0/4 |

The pre-adaptation rule selected adaptation on all 24 corrupted inputs, including the harmful windows. The rule skipped zero inputs in this stress panel.

Four contemporary zero-noise repeats on the same GPU and model seed changed the supplied-focal errors by 3.64% and 7.01% in mean absolute terms, with per-window maxima of 8.51% and 10.54%. The corresponding supplied-camera values were 4.30% and 5.59%, with maxima of 6.98% and 6.81%. Several smaller adaptation contrasts are comparable to that execution spread. The projection-only cells reuse exactly the same sealed depth and pose predictions, isolating the supplied camera replacement.

All windows and conditions are in [the paired results](summary.json). The independently scored [projection controls](projection_summary.json) and [same-seed clean repeats](clean_repeat_summary.json) retain their complete denominators.
