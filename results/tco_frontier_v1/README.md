# Five-view TCO on the 10 GiB RTX 3080

The primary question is whether ten updates can produce a usable reconstruction faster and with lower peak GPU memory while keeping average accuracy and completeness errors within 5% each of standard ten-update TCO. The errors are measured against a reference surface in millimetres. Each physical visit or scene contributes equally. Fresh-room inference and the timing boundaries are specified in the [confirmation policy](../../manifests/tco_frontier_confirmation_policy_v1.json) and [research plan](../../docs/TCO_FRONTIER_GOAL.md).

## What has been measured

| Exposed room, seed 17, supplied cameras at output | Accuracy error (mm) | Completeness error (mm) | Time (s) | Peak live GPU (MiB) | Allocator retries |
|---|---:|---:|---:|---:|---:|
| 7-Scenes Office, standard TCO 10 | 22.14 | 24.63 | 188.09 | 8,010 | 2 |
| Office, Cache10 | 24.70 | 25.41 | 19.33 | 6,119 | 0 |
| Office, Narrow | 25.86 | 25.77 | 24.39 | 6,266 | 0 |
| Office, packed projections and direct parameter restore | 22.55 | 26.36 | 23.92 | 6,857 | 0 |
| ETH3D Courtyard, standard TCO 10 | 408.80 | 339.86 | 30.98 | 7,681 | 0 |
| Courtyard, Cache10 | 324.50 | 290.46 | 23.54 | 5,866 | 0 |
| Courtyard, Narrow | 350.67 | 311.02 | 23.02 | 6,005 | 0 |
| Courtyard, packed projections and direct parameter restore | 363.94 | 292.64 | 21.73 | 6,529 | 0 |
| ETH3D Electro, standard TCO 10 | 86.91 | 73.27 | 28.11 | 7,681 | 0 |
| Electro, Cache10 | 220.47 | 183.69 | 19.96 | 5,866 | 0 |
| Electro, Narrow | 221.55 | 185.45 | 20.74 | 6,005 | 0 |

Each row above is one exposed seed. All three candidates improved both surface errors, time and memory on Courtyard. All three exceeded at least one error limit on Office. On Electro, Cache10 saved 23.6% peak memory and ran 1.41 times faster, but both surface errors were approximately 2.5 times the ordinary values. The two allocator retries on Office make that Full10 scene time unsuitable for a typical-speed headline. The complete five-room, three-seed analyses and results on independently selected visits determine eligibility. [First-pass scores](stage1_gpu/first_pass/) · [Packed projection results](projection/)

## Where the gains and errors may come from

- Storing 192 frozen decoder projections in the BF16 precision already used by their matrix multiplications preserves all 384 FP32 LoRA factors and their full adaptation scope. Both registered implementations matched two controlled full-backbone updates, including 1,152 signed-gradient and final-factor arrays. Real ten-update execution reduced Office's peak by 1,153 MiB. Separate trials compare packing and the faster parameter-restore loop. [Signed checks and production resources](projection/README.md)
- In a separate replay of the earlier three-seed Office output, substituting the supplied camera centres alone changed Narrow's accuracy gap versus equally treated Full10 from +21.63% to +6.03%. Using supplied rotations alone gave +23.52%, intrinsics alone +14.62%, and the complete supplied rig −8.25%. These contrasts use exactly the same depths. The three components interact, and the independent new Office seed above did not repeat the old full-rig advantage. [Office camera-component replay](camera_components/7scenes__office__seq-02.json)
- Actual ordinary TCO renderer gradients on two Office updates reached only one of five views at the depth/confidence output each time. All views still contributed camera information. Recomputing one image during backward changed some full-resolution gradients by up to 6.14%, exceeding the 2% numerical limit. Keeping the native five-view kernel shape and retaining saved activations only for the active view reduced isolated head peak by 607.55 MiB on both calls. The largest relative signed gradient difference was 0.03961%. Incorrect forecasts and multi-view supervision exercised the dense fallback. Whole-model ten-update tests measure whether this saves live memory at the overall peak. [Singleton replay](depth_vjp/native_gpu_support.json) · [Native-batch measurements](depth_storage/qualification.md)
- Electro's geometry depended strongly on how depths were placed in the known camera rig. Holding the readout's scale fixed at its common starting value brought the single-seed accuracy errors to 164.30 mm for Cache10 and 153.35 mm for Full10. Both gave approximately 113.5 mm completeness. Ordinary TCO benefited markedly from its final learned gauge. An exposed replay tests whether tracking image corners between known camera positions can estimate the metric scale for both methods at low cost. [Signed input and surface scores](stage1_gpu/gpu_rows.json) · [Registered parallax experiment](../../manifests/tco_frontier_parallax_gauge_v1.json)
- Comparing ordinary TCO across two earlier worker releases with the same room, seed, source order and camera priors gives context for single-seed differences. With supplied-camera output, 4/15 matched pairs differed by more than 5% in accuracy and 7/15 in completeness. The chronological, equal-room average change was +0.27% and +3.31%. The fresh analysis uses separate rooms and paired uncertainty. [Ordinary TCO repeats](ordinary_cross_worker_repeat.json)

## Full-model depth memory and calibration controls

Across the first four whole-model storage trials, all 40 renderer updates selected the forecast source. With all 384 LoRA tensors active, the compound of packed weights, direct parameter restore and compressed depth activations used **5,986 MiB on Courtyard and 6,249 MiB on Office**, 22.1% and 22.0% below the respective standard ten-update runs. The Courtyard deployment took 21.62 s versus 30.98 s from a CPU-resident checkpoint through the final cloud. Including checkpoint loading, those times were 42.99 s and 58.99 s. The separate surface analysis determines whether those resource improvements preserve both reconstruction errors. [Whole-model timings, peaks and allocator receipts](depth_storage/pilot_resource_receipts.json)

Directly triangulating tracked image corners took a median 0.51 s per window with optical flow and 0.74 s with SIFT matching. With frames spaced 200 positions apart in 7-Scenes and five positions apart in ETH3D, neither proposal method provided enough supported camera pairs in both the fitting and validation groups. Both fell back to the ordinary geometry on all 30 predictions. A separate input-only test chose full adaptation for five of 15 historical rooms based on inconsistency in the frozen camera baseline lengths. Reusing those full results narrowed the remaining average errors to +9.30% and +8.70%, above both limits. Its risk rank was 241 of 490 assignments with identical per-dataset counts. These branches stopped at the exposed screen. [Optical-flow feasibility](parallax/feasibility.json) · [Descriptor feasibility](descriptor/feasibility.json) · [Routing choices and equal-count control](rig_routing/archive_decision.json)

## Confirmation data

Six ARKitScenes Validation visits and six Hypersim test environments have separate model and reference packets. Each ARKit visit has a distinct publisher site-group identifier. The publisher does not identify the buildings. Reference surfaces use synchronized mobile LiDAR on ARKitScenes and rendered geometry on Hypersim. Raw reference geometry is excluded from model containers. The confirmation workflow seals all fresh predictions before scoring. [Cohort provenance, coverage and geometry checks](FRESH_COHORTS.md)

All experiments recorded above used local compute. RunPod spend is USD 0.
