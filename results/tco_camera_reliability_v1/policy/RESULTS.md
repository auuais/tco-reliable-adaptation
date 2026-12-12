# Held-out camera reliability policy

The fixed rule selected TCO40 on all three ARKitScenes visits and skipped all three Hypersim groups. Mean accuracy and completeness errors were **24.069 / 16.686 mm** for the policy and **22.464 / 14.602 mm** for always adapting with supplied focal lengths. The policy reduced >5% harm relative to FrozenSupplied from two sites to zero. Both error aggregations favor always adapting across this cohort, so the rule missed the registered mean-error and stretch criteria.

Each group contributed one sealed five-image window at 392×518. Each comparison uses seed 7 and identical clean reference support within the site. The rule adapts when mean first-view-relative rotation disagreement is at least 1° or mean absolute log focal disagreement is at least log(1.10). It averages the focal feature across both axes and all five views. Decisions use only frozen predictions and supplied camera metadata.

Each error pair is accuracy / completeness in millimeters. Frozen supplied uses supplied poses and intrinsics. TCO focal retains the adapted native poses and principal point and replaces both focal lengths.

| Sealed window | Decision | Mean rotation | Mean absolute log focal | Frozen supplied | Always TCO focal | Policy |
|---|---|---:|---:|---:|---:|---:|
| arkit__426147__42898570 | Adapt | 0.984° | 0.5612 | 12.847 / 7.681 | 3.489 / 3.116 | 3.489 / 3.116 |
| arkit__426152__42898538 | Adapt | 0.561° | 0.4699 | 29.496 / 9.881 | 3.364 / 3.381 | 3.364 / 3.381 |
| arkit__426161__42898519 | Adapt | 1.013° | 0.4771 | 2.208 / 1.608 | 1.429 / 1.479 | 1.429 / 1.479 |
| hypersim__ai_021_001__cam_00 | Skip | 0.156° | 0.0254 | 38.376 / 27.069 | 42.692 / 30.986 | 38.376 / 27.069 |
| hypersim__ai_022_001__cam_00 | Skip | 0.095° | 0.0328 | 80.173 / 51.832 | 62.873 / 33.985 | 80.173 / 51.832 |
| hypersim__ai_023_005__cam_00 | Skip | 0.097° | 0.0102 | 17.581 / 13.237 | 20.937 / 14.667 | 17.581 / 13.237 |

Against always TCO focal, the mean paired per-site error changes were +0.23% / +5.02%. The changes in raw six-site mean errors were +7.14% / +14.27%. Positive changes indicate larger errors. Skipping ai_022_001 accounts for the largest degradation relative to always adapting.

### Native-camera controls

| Readout | Mean error, mm | Mean paired change vs frozen native | Change in raw means vs frozen native |
|---|---:|---:|---:|
| Frozen native | 29.146 / 21.201 | Reference | Reference |
| TCO40 native | 22.391 / 14.515 | -14.87% / +1.09% | -23.18% / -31.54% |
| TCO40 supplied focal | 22.464 / 14.602 | -14.71% / +1.19% | -22.92% / -31.13% |
| Policy | 24.069 / 16.686 | -16.24% / +1.93% | -17.42% / -21.30% |

Against frozen native, adapted completeness improves in the raw mean and worsens in the mean of per-site ratios. ARKit 426152 has a small frozen-native completeness denominator and accounts for much of the difference. The frozen native and frozen supplied arms differ in both poses and intrinsics, so that comparison combines both changes.

ARKitScenes uses publisher wide-camera intrinsics and trajectory with a half-pixel affine from 192×256 to 392×518. Hypersim uses publisher ray and projection matrices to produce rectified pinhole cameras before the 392×518 readout. The ai_021_001 rectifier uses zoom 1.06152 to keep sampled corners in the source image. The reported disagreement refers to the resulting model packets. [Source camera conventions](source_camera_conventions.json)

### Post-checkpoint time and memory

The composed estimate averages 217.457 s for always TCO focal and 139.701 s for the registered policy using the frozen native stage. The shared-model-only screening sensitivity averages 139.694 s and retains the independent frozen pass. The frozen supplied-camera stage composition averages 3.410 s.

The separately observed means are 3.324 s for the frozen shared model stage, 0.013 s for its native readout including point-map transfer, 217.440 s for the TCO shared model stage, 0.455 ms for the CPU decision, and 17.72 ms for CPU focal reprojection from already exported arrays. The composed paths exclude checkpoint deserialization, startup, serialization, and inter-process handoff. The CPU focal and decision components exclude device-to-host staging of their camera and depth inputs. The reported latency estimates combine these separately measured stages. [Timing definitions](timing_and_aggregation_supplement.json)

| Measured arm or sequential proxy | Max allocated, MiB | Max reserved, MiB |
|---|---:|---:|
| Frozen native | 6666.2 | 6912.0 |
| Frozen supplied | 6666.2 | 6912.0 |
| TCO native, proxy for the CPU focal arm | 8009.7 | 8956.0 |
| Policy, sequential max proxy | 8009.7 | 8956.0 |

The first ARKit 426147 TCO attempt reached the 1500 s cap after logging loss step 39. Its admitted retry completed all 40 updates in 184.281 s of occupied time under the registered 2700 s limit. All six pairs used the local RTX 3080. Device-wide memory snapshots are descriptive. [Original attempt receipt](local_anchor_execution.json), [device snapshots](local_gpu_observations.json)

The [paired results and execution ledger](summary.json) include exact source groups, raw site scores, both error aggregations, timing components and receipt hashes.
