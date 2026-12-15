# Held-out RGB agreement on frozen depth

This CPU-only exploratory diagnostic uses the 12 sites escalated by the cross-view depth gate. It tests whether a local axial-depth correction chosen using one target image improves the frozen RGB warp in a second target image. The score uses the archived RGB packets, frozen depths, supplied intrinsics and poses, and the original median camera-baseline scale calibration. The study’s existing decision labels identify the 12 sites. Adaptation outcomes were opened after the RGB score file was written and hashed.

At each source view, sample a stride-8 grid of textured 5×5 RGB patches whose frozen depths vary by at most 10%. Project each patch at its frozen depth and at log-depth offsets of ±0.05. Require all three warps to stay in bounds, reject likely baseline self-occlusions using a projected source-depth buffer, and require at least a quarter pixel of displacement between the two perturbations. Use the most separated pair of targets with at least 50 jointly supported patches and target separation of at least half the rig diameter. Patch cost is the mean clipped absolute residual after per-channel centering and normalization. Choose the sign independently per patch in each direction and score it against the opposite target’s frozen cost. The site score averages the two directions, with equal weight per supported source view. Positive values indicate a reduction in held-out cost.

All sites had support, with 2–5 source views and 264–5,842 joint patches per site. Three sites had a positive score, including one of nine Hypersim sites and two of three ARKitScenes sites. The median score was −0.1262. Pair-level median displacement ranged from 0.28 to 44.11 pixels for the full two-sided depth step.

| Group | Sites | Spearman with accuracy gain | Spearman with completeness gain | Sites improving both |
| --- | ---: | ---: | ---: | ---: |
| All triggered sites | 12 | −0.322 | −0.413 | 4 |
| Hypersim | 9 | −0.200 | −0.200 | 3 |
| ARKitScenes | 3 | −0.500 | −0.500 | 1 |

Gain is the paired percentage reduction in benchmark error from `FrozenSupplied` to `TCO40SuppliedFocal`. One of three positive-RGB sites and three of nine other sites improved both metrics. The pooled leave-one-site-out correlations ranged from −0.491 to −0.118 for accuracy and −0.564 to −0.236 for completeness. Removing `hypersim__ai_024_002__cam_00` changed both Hypersim correlations to +0.143. The pooled correlations with frozen errors were +0.406 and +0.531 for accuracy and completeness. Within Hypersim they were +0.667 and +0.483. Within ARKitScenes they were −1.000 and −0.500, based on three sites.

This test found selective corroboration of frozen depth error and no positive rank relationship with 40-update benefit in the triggered cohort. The fixed depth step can move patches many pixels and skip a nearby photometric optimum. Supplied camera error, global scale error, visibility error, view-dependent appearance, and repeated texture can affect the score. The two target images share a source and camera rig, and patches within a site are spatially dependent. With the cohort restricted to triggered sites, the test cannot estimate the gate’s discrimination over all sites.

From the repository root, use fresh output filenames for replay.

```powershell
python scripts/probe_tco_frozen_rgb_holdout.py sealed_rgb_replay.json
python scripts/report_tco_frozen_rgb_holdout.py sealed_rgb_replay.json outcomes_replay.json
```

The CPU replay reproduced `sealed_rgb.json` byte for byte with SHA-256 `282b3d98eafc43bbda68c59ac66b9720fe55a45776b41d443ea2a88fa38088ba`. A synthetic translated planar RGB scene gave held-out scores of +0.692, −0.683, and +0.671 for input log-depth offsets of −0.05, 0, and +0.05 respectively. The synthetic scene was checked after sealing the archival results and used no outcome labels.
