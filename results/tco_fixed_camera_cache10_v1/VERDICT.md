# Fixed-camera TCO verdict

Neither ten-update method qualified for fresh evaluation. **Fixed10 reduced peak live GPU memory by 43%, but its mean accuracy and completeness errors rose by 60.83% and 25.99% on the three development windows compared with ordinary Full10.** Cache10 with a supplied-camera readout came closer and missed the 1% development accuracy margin by 0.12 percentage points. Both cached methods also missed the Office accuracy margin when Full10 read out with the same supplied cameras. The 1% accuracy and 3% completeness limits remained in force. [Full GPU comparison](gpu_analysis.md)

## Supplied cameras at readout

The CPU replay covered 384 of 387 registered slots and 354 distinct predictions across 15 windows. Three historical Full40 slots already had timeout receipts. The 18 independent replays passed. The original Office effect reproduced for the narrower cached hybrid. Across the historical transfer cohorts, ordinary Full10 also benefited from the shared calibration. With both methods using the supplied rig, Cache10 increased ground-truth accuracy/completeness error by **5.28%/3.70%** on 7-Scenes transfer and **32.31%/34.06%** on ETH3D. One of eight ETH3D windows improved on both errors. [Archive comparison](archive_analysis.md) · [Office reproduction](archive_office_bridge.json)

## Cameras fixed during adaptation

All 60 timed model runs and four mechanism runs finished on the RTX 3080. The 22 independent CPU rescoring checks passed. Office and Courtyard are the two stress windows. Subject to the same supplied rig, Fixed10 improved both errors on Courtyard and raised Office accuracy error on all three seeds. The table gives median errors across those seeds.

| Office | Accuracy error, mm | Completeness error, mm |
| --- | ---: | ---: |
| Full10 with predicted cameras | 28.390 | 33.718 |
| Full10 with supplied cameras | 24.353 | 27.404 |
| Cache10 with supplied cameras at readout | 26.321 | 27.081 |
| Fixed10 with supplied cameras during adaptation and readout | 26.720 | 25.939 |

Holding the initial scale identical for both cached depths still left Fixed10 with higher mean development accuracy and completeness errors by **59.05%** and **32.76%** versus Cache10. Fixing the learnable scalar at zero improved both errors on the Office and Chess first seeds. Restoring the auxiliary camera losses then improved Chess accuracy error and increased Office accuracy error. Those two seeds identify scene-dependent effects. [Mechanism results](gpu_analysis.json)

| Ten-update path | Median of 15 scene times, s | Range, s | Peak live memory range, MiB |
| --- | ---: | ---: | ---: |
| Full10 native | 29.43 | 24.72–921.87 | 7,681–8,010 |
| Cache10 supplied at readout | 18.99 | 17.93–19.73 | 5,866–6,119 |
| Fixed10 supplied throughout | 18.86 | 16.31–19.44 | 4,309–4,563 |

Scene timing starts with the loaded CPU checkpoint and includes placement, all updates and the required output. Two Full10 cases took 662 and 922 seconds on this machine, with allocator retries. On Courtyard, where all Full10 trials finished without allocation retries, the paired Fixed10 speedups ranged from **1.38× to 1.55×**. Fixed10's median time was close to Cache10's, and its peak live allocation was about a quarter lower. [Per-run scores and timings](gpu_rows.json)

Two repeats of the uncached implementation with the real renderer differed by 4.91% in their second-update LoRA gradients. Under the same recorded renderer derivatives, the uncached and both cached implementations matched exactly in both updates and in final point maps. The timed runs used real render gradients. [Initial real runs](gpu_qualification_real_initial.json) · [Shared-gradient replay](gpu_qualification.json)

All compute ran locally. RunPod spend was **USD 0**. No recipe was promoted to ARKitScenes Validation.
