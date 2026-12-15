# First-update pose gradients from live camera-head encodings

This post-registration replay used the sealed first-update camera-head encodings from the four seed-7 fit sites on the local RTX 3080 with PyTorch 2.7.1+cu128. At each site the saved BF16 encodings matched exactly across both origins and both arms. The stock and combined replays matched the captured candidate and target matrices and both recorded pose losses exactly in all 16 fits. Stock kept the target and rotation matrix product in BF16 under autocast. The combined arm recentered in FP64 and decoded and evaluated the pose loss in FP32. [Replay evidence](live_pose_gradient.json) · [Replay script](../../scripts/audit_tco_coordinate_live_pose.py)

## Effect of moving the world origin

The stock sensitivity to the +1 m per axis shift came from the translation term. Signs refer to the 35 pose-encoding components per site. The ten FoV components had zero gradients. The gradient columns compare the two stock origins using the gradient of the weighted pose objective, angle plus twice normalized L1 translation.

| Fit site | Stock target drift (mm) | Stock weighted loss, original → shifted | Signed cosine | Relative L2 change | Sign flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hypersim `ai_024_002` | 379.575 | 0.181028 → 0.285153 | 0.6061 | 0.8837 | 5 |
| Hypersim `ai_044_004` | 117.869 | 0.087547 → 0.099941 | 0.1711 | 1.2325 | 19 |
| ARKitScenes `434650` | 8.837 | 0.640181 → 0.640873 | 0.7910 | 0.6625 | 4 |
| ARKitScenes `434659` | 6.584 | 0.190042 → 0.176188 | 0.6310 | 0.8609 | 10 |

Both FP32-only and combined produced identical gradient vectors across the two origins at every site. FP32-only retained up to 0.00443 mm of target drift and 2.13 × 10⁻⁶ of weighted loss drift. Combined kept both targets and losses identical. The FP64 reference also returned identical gradients across origins, with at most 7.33 × 10⁻¹² mm of target drift. [Per-site results](live_pose_gradient.json)

## Agreement with the FP64 replay

Stock weighted-gradient signed cosines ranged from 0.2132 to 0.9999 at the original origin and from 0.3739 to 0.7910 after the shift. Stock disagreed with the FP64 signs on 42 of 140 components originally and 38 of 140 after the shift. Combined reached a minimum cosine of 0.99897, a maximum relative L2 error of 0.04552, and zero sign flips at both origins. [Per-site results](live_pose_gradient.json)

Stock clamped 10 of 20 views per origin and the FP64 reference clamped five. Both FP32-only and combined clamped four. At `ai_044_004`, combined activated one view clamped in FP64. The rotation-only gradient there had cosine 0.90573 and relative L2 error 0.46517. Combined translation-only relative L2 errors ranged from 0.00102 to 0.00152 across the four sites. The FP32 decoder receives the already-rounded BF16 head values and sends its gradient back through the BF16 cast. The reference promotes those same stored values to FP64, so the comparison measures the pose branch and its encoding boundary, including residual FP32 arithmetic errors. [Per-site results](live_pose_gradient.json)
