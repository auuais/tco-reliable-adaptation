# Does the TCO10 camera-precision fix improve reconstruction against independent laser scans?

**The fix reduced accuracy error by 1.11% and increased completeness error by 2.93% on 12 fresh real sites.** It missed the preregistered target of at least 5% lower accuracy error. The site-level uncertainty also exceeded the allowed 5% completeness increase. Stock TCO10 remains the better-supported default for this supplied-camera setting. [Preregistration](../../docs/TCO_PRECISION_INDEPENDENT_SCANS.md) · [Paired scores](paired_scores.csv)

## The primary comparison

Both methods fitted the same five RGB images and supplied camera priors, starting from identical LoRA weights and using identical sampled views at each seed. For evaluation, both adapted depth maps were placed on the same supplied poses and intrinsics, using the same frozen VGGT camera scale. Each depth map was divided by its median positive depth ratio to frozen VGGT before unprojection. This removes a global depth-scale change from the comparison without using the laser measurements. The intervention constructs relative camera targets in FP64 and evaluates the predicted pose and its loss in FP32. Both arms took ten optimizer steps. [Precision implementation](../../scripts/tco_coordinate_pose.py) · [GPU runner](../../scripts/run_tco_precision_independent_scans.py) · [CPU evaluator](../../scripts/score_tco_precision_fresh_sites.py)

| Error against the stationary Faro surface | Frozen VGGT | Stock TCO10 | Precision fix | Fix vs. stock | Two-sided 95% interval | One-sided 95% upper bound |
|---|---:|---:|---:|---:|---:|---:|
| Accuracy, prediction to scan | 12.083 mm | 9.748 mm | 9.640 mm | **−1.11%** | −5.43% to +3.40% | +2.55% |
| Completeness, scan to prediction | 10.471 mm | 9.036 mm | 9.301 mm | **+2.93%** | −0.90% to +6.91% | +6.17% |

Each error is a directed mean nearest-neighbor distance after similarity alignment and rigid point-to-point ICP. Millimeter values are geometric means. Percentages average the three paired log ratios within each site and weight the 12 sites equally. A negative change means lower error. The site-level intervals use 11 degrees of freedom. Relative to frozen VGGT on this same supplied-camera readout, stock TCO10 lowered accuracy and completeness error by **19.32% and 13.71%**. The precision fix lowered them by **20.22% and 11.18%**. Both TCO variants improved on frozen VGGT. [Numerical results](geometry_summary.json)

## What varied across sites

Accuracy error fell at **5 of 12** sites and completeness error fell at **3 of 12**. Both fell at two sites. Averaged across the three seeds, site `467306` improved by **13.53% in accuracy and 10.61% in completeness**. Site `466849` worsened by **11.98% and 13.97%**. Dropping the most favorable site, `467306`, changed the pooled result to **+0.10% accuracy error and +4.26% completeness error**. All sites remain in the main result. [Per-site and per-seed values](paired_scores.csv)

Across 36 site–seed pairs, accuracy improved in 18 and completeness improved in 12. Accuracy error increased by more than 5% in six pairs and completeness error increased by more than 5% in ten. The largest single-seed regression was at `469021`, seed 42, with **+17.76% accuracy error and +36.91% completeness error**. Across every single-site omission, the pooled accuracy change ranged from −2.23% to +0.10%, and the completeness change ranged from +1.98% to +4.26%. [Influence and sensitivity calculations](geometry_summary.json)

We independently repeated seed 7 for both arms at every site. Substituting the original or the repeat for each arm gives 16,777,216 possible three-seed pooled comparisons. Their accuracy effects ranged from **−2.01% to −0.43%** and their completeness effects from **+1.78% to +3.72%**. The sign of each pooled change held across those observed executions. Variation across sites was large enough for both 95% intervals to include zero. Neither the registered practical improvement nor the separate directional confidence test passed. [Repeat bounds and the choices that attain each bound](geometry_summary.json)

| Camera and scale treatment using the same fitted predictions | Accuracy change vs. stock | Completeness change vs. stock |
|---|---:|---:|
| Supplied cameras, shared frozen scale and normalized depth, primary | −1.11% | +2.93% |
| Model-estimated cameras, native output | +0.14% | +3.34% |
| Supplied cameras, shared frozen scale only | −1.07% | +2.83% |
| Supplied cameras, each model's own scale | −2.80% | +3.58% |

![Effects by site and seed with pooled uncertainty and observed repeat ranges](paired_geometry.png)

## Does the reference sensor explain the earlier accuracy gain?

The earlier six real sites showed **−7.85% accuracy error and +1.90% completeness error** with supplied cameras and phone LiDAR. To investigate the difference, we rescored the same 72 new fitted predictions against the Faro scanner and the phone LiDAR. The sparse comparison uses the exact same 2,529,659 model-pixel locations for both sensors. Each alignment is fitted again when the reference or support changes. All 12 sites and all three seeds contribute to each row. [Earlier cohort](../tco_precision_fresh_sites_v1/README.md) · [Sensor comparison](geometry_qa/bridge_comparison.json)

| Reference for the same supplied-camera predictions | Supported pixels across all sites | Accuracy change vs. stock | Completeness change vs. stock |
|---|---:|---:|---:|
| Dense Faro surface, primary | 10,400,963 | −1.11% | +2.93% |
| Faro surface at shared sparse pixels | 2,529,659 | −0.91% | +2.38% |
| Phone LiDAR at the same sparse pixels | 2,529,659 | −0.24% | +2.89% |

Holding the pixels and predictions fixed, switching from Faro to phone LiDAR shifted the accuracy effect by **+0.67 percentage points** and the completeness effect by **+0.51 points**. Returning to the earlier sensor therefore yielded an even smaller accuracy gain on the new sites. The earlier six sites and the current 12 are distinct cohorts. These measurements support a site-sensitive effect and leave the cause of the between-cohort difference open. [Common-support source checks](geometry_qa/bridge_source_check.json) · [Repeated numerical scoring](geometry_qa/bridge_numerical_check.json)

## What the laser measurements establish

We selected one five-view window per previously unused physical group in ARKitScenes Validation. Apple supplies high-resolution depth rendered from independently acquired stationary Faro Focus S70 laser scans. The publisher registers those scans to the mobile images and uses phone-depth agreement to filter high-resolution frames. The test measures the portions of the laser surface visible in these five images after geometric alignment. Absolute metric scale, whole-room coverage and independently measured camera poses are outside this measurement. [Publisher asset definitions](https://github.com/apple-aiml-research/ARKitScenes/blob/474aaa83d7b1c9080619d8485de2d7c885c01fc5/raw/README.md) · [Dataset paper, sections 3.2 and 4.2](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/66f041e16a60928b05a7e228a89c3799-Paper-round1.pdf)

The plan went public before recruitment, then the site and frame identities before opening the laser surfaces, then the input and reference hashes before inference. The selected groups have disjoint publisher visit and laser-scan identifiers. A separate implementation checked all 60 camera transforms, sampled pixels and world coordinates. Of 96 directed comparisons between adjacent views, 90 had comparable points. The median of their median absolute depth residuals was **1.81 mm**. An independent clean preparation reproduced all **216** required local file hashes. The models received only the RGB images and camera priors. [Preregistered protocol](../../docs/TCO_PRECISION_INDEPENDENT_SCANS.md) · [Locked sites](../../manifests/tco_precision_independent_scans_v1_sites.json) · [Reference geometry checks](geometry_qa/native_summary.json) · [Clean rebuild](packet_rebuild_replay.json)

## Execution and numerical replay

The local 10 GiB RTX 3080 completed **108 runs** across seeds 7, 17 and 42. These comprised 72 primary fits, 12 frozen controls and 24 repeats. Eighteen primary fits and four repeats reached the initial 210-second limit. All 22 completed in the first local retry tier. Every one of the 108 runs yielded all four camera/scale readouts. Maximum admitted reserved GPU memory was 8,936 MiB under the 8,960 MiB allocator cap. RunPod spend for this study was **$0**. [Fit, retry and score evidence](fits.json)

A second implementation remeasured the first-ranked site's stock and fixed predictions at seed 7 using NumPy and Open3D. All four native and supplied-camera results matched. The largest difference across both error measures was **0.00000148 mm** or less. The common-support sensor scores have a separate numerical replay. [Independent point-cloud check](cloud_crosscheck.json) · [Sensor replay](geometry_qa/bridge_numerical_check.json)

The first sensor-comparison record hashed the Windows working file, which had a different line ending from its Git copy. We corrected the worker to record its source hash inside the container and repeated all **144** arm–sensor evaluations on CPU using the saved predictions. The support matched exactly and every endpoint changed by less than **0.000000000006 mm**. [Source fingerprints and site-by-site replay differences](geometry_qa/bridge_provenance_redo.json)

The commands below verify the released analysis using only Python 3.11+ and the Git checkout. The first recalculates both errors' percentage changes, uncertainty, repeat bounds and the on-array verification receipt. The second checks the paired sensor comparison against the same fit hashes.

```text
python -B -S scripts/report_tco_precision_independent_scans.py check --crosscheck results/tco_precision_independent_scans_v1/cloud_crosscheck.json
python -B -S scripts/check_tco_independent_scan_bridge.py check
```

To regenerate model inputs and laser references from the public locked frames, run `py -3.13 scripts/prepare_tco_precision_independent_scans.py prepare` on the study's Windows host. The optional `--prep` argument sets a separate download directory. The clean reconstruction receipt records the exact NumPy, SciPy and Pillow versions used. The local model runner uses the pinned Docker image, upstream TCO checkout and VGGT checkpoint. Its published launch command is `py -3.13 scripts/run_tco_precision_independent_scans.py run --launch-commit 232d21c1fa9e2080ad8c38efcc2bd175087707e1` with the default private data paths. [Environment and model pins](../../manifests/tco_precision_independent_scans_v1.json) · [Preparation code](../../scripts/prepare_tco_precision_independent_scans.py)
