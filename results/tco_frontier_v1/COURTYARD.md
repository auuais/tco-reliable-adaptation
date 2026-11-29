# Courtyard under five-view, ten-update adaptation

Courtyard exceeded the 5% accuracy allowance against frozen VGGT. Across three runs, the median predicted-to-reference surface distance rose from 340.77 to 375.33 mm (+10.14%). The reverse distance fell from 302.13 to 286.73 mm (−5.09%). All three runs used the same five images. The published five-room summary includes Courtyard. [Five-room scores](compound_vs_frozen.json)

## What the replay isolated

Each supplied camera casts its depth rays from its own position. The model converts its depths to metric units using the median of ten ratios, each comparing the known and predicted distance between two cameras. Holding final depths, camera calibration and scoring support fixed, restoring the initial multiplier reduced both Courtyard errors in all three runs. The median errors became 340.70 and 250.35 mm. The same change worsened the two errors on Electro and Office. [All-room scale replay](courtyard_scale.json)

The individual baselines explain the movement in that multiplier. The predicted distance between frames 0 and 5 grew 31–38% from the frozen prediction across three optimized runs. The distance between frames 5 and 20 shrank 57–63%. The resulting median multiplier fell 10.5–17.6%. Different changes in predicted camera spacing distort the relation between ray depths and the fixed camera positions. A single rescaling of the assembled point cloud cannot generally undo a depth change around five different camera centres. These measurements identify an output mechanism. The particular training update responsible remains unresolved. [Three-seed pose trace](courtyard_baselines.json)

A follow-up used the input images to choose the scale. On each of the three optimized Courtyard runs, the final scale gave fewer local brightness-order mismatches when projecting patches from one camera to another, even though the starting scale gave lower errors against the reference surface. Across all five development rooms this selector kept the final scale for every one of the 27 available standard and optimized outputs. [Image-based scale experiment](photometric_scale/README.md)

## Equal-update standard TCO on the same frames

Standard TCO also expanded the predicted distance from frame 0 to 5 and contracted the one from 5 to 20 in all three seeds. Its depth multiplier fell 23.1%, 21.9% and 24.0%. Both methods used the same five input images, public camera information, ten updates and supplied-camera output. The table uses each method's final scale. Each number is a distance to the ground-truth surface, in millimetres. Smaller is better.

| Seed | Standard TCO accuracy | Optimized accuracy | Standard TCO completeness | Optimized completeness |
|---:|---:|---:|---:|---:|
| 17 | 408.79 | 375.33 | 339.86 | 286.73 |
| 117 | 409.44 | 348.73 | 350.16 | 270.33 |
| 1017 | 460.35 | 414.06 | 383.06 | 333.53 |
| **Median** | **409.44** | **375.33** | **350.16** | **286.73** |

The optimized method improved both errors in all three runs under either scale policy. With the final scale, median accuracy error fell **8.33%** and completeness error fell **18.11%**. Restoring the starting scale also helped standard TCO. With that policy applied to both methods, median accuracy went from **348.96 to 340.70 mm (−2.37%)** and completeness from **277.93 to 250.35 mm (−9.92%)**. Comparing optimized starting scale against standard final scale combines both changes and gives reductions of 16.79% and 28.50%. These results cover a single development scene. [Both matched scale policies and all six runs](scale_choice/courtyard_standard_surfaces.json) · [Ordinary pose trace](courtyard_baseline_controls_all.json)

The median final-scale scene time was **30.98 seconds for standard TCO and 21.62 seconds for the optimized method (1.43× speedup)**. The corresponding starting-scale estimates were 30.94 and 21.60 seconds. Peak live allocation on the registered final-scale path fell from 7,681.41 to 5,986.09 MiB (−22.07%). All six jobs used the local RTX 3080 and logged zero allocator retries. [Matched timings, memory and measurement boundaries](scale_choice/courtyard_standard_timing.json)

Reproduce the paired report with `python -B scripts/report_tco_frontier_courtyard_head_to_head.py timing` and then `python -B scripts/report_tco_frontier_courtyard_head_to_head.py surfaces`. Run `python -B scripts/audit_tco_frontier_courtyard_baselines.py --all-controls` in a checkout with the archived predictions for the camera-distance trace. It checks the sealed prediction files and independently reproduces every logged initial and final multiplier to an absolute tolerance of 0.0001.
