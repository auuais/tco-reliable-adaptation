# Courtyard under five-view, ten-update adaptation

Courtyard exceeded the 5% accuracy allowance against frozen VGGT. Across three runs, the median predicted-to-reference surface distance rose from 340.77 to 375.33 mm (+10.14%). The reverse distance fell from 302.13 to 286.73 mm (−5.09%). All three runs used the same five images. The published five-room summary includes Courtyard. [Five-room scores](compound_vs_frozen.json)

## What the replay isolated

Each supplied camera casts its depth rays from its own position. The model converts its depths to metric units using the median of ten ratios, each comparing the known and predicted distance between two cameras. Holding final depths, camera calibration and scoring support fixed, restoring the initial multiplier reduced both Courtyard errors in all three runs. The median errors became 340.70 and 250.35 mm. The same change worsened the two errors on Electro and Office. [All-room scale replay](courtyard_scale.json)

The individual baselines explain the movement in that multiplier. The predicted distance between frames 0 and 5 grew 31–38% from the frozen prediction across three optimized runs. The distance between frames 5 and 20 shrank 57–63%. The resulting median multiplier fell 10.5–17.6%. Different changes in predicted camera spacing distort the relation between ray depths and the fixed camera positions. A single rescaling of the assembled point cloud cannot generally undo a depth change around five different camera centres. These measurements identify an output mechanism. The particular training update responsible remains unresolved. [Three-seed pose trace](courtyard_baselines.json)

## Equal-update standard TCO on the same frames

Standard TCO also expanded the predicted distance from frame 0 to 5 and contracted the one from 5 to 20 in both available seeds. Its depth multiplier fell 23.1% and 21.9%. The table uses the supplied-camera output from both methods. Each number is a distance to the ground-truth surface, in millimetres. Smaller is better.

| Seed | Standard TCO accuracy | Optimized accuracy | Standard TCO completeness | Optimized completeness |
|---:|---:|---:|---:|---:|
| 17 | 408.79 | 375.33 | 339.86 | 286.73 |
| 117 | 409.44 | 348.73 | 350.16 | 270.33 |

Both available pairs favor the optimized method. These are interim observations from one development scene. They cannot establish performance on a new room. Seed 1017 for the optimized model measured 414.06 and 333.53 mm; its standard control was pending when this note was written. [Ordinary pose trace](courtyard_baseline_controls.json) · [Ordinary surface rows](stage1_gpu/gpu_rows.json) · [Optimized surface rows](depth_storage/gpu_rows.json)

Reproduce the camera-distance trace with `python -B scripts/audit_tco_frontier_courtyard_baselines.py` in a checkout with the archived predictions. The script checks the sealed prediction files and independently reproduces every logged initial and final multiplier to an absolute tolerance of 0.0001. It uses saved poses and the input camera packet and requires no new model run.
