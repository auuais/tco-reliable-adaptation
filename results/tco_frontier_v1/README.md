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

Each row above is one exposed seed. On Courtyard the cached methods improved both surface errors, time and memory. On Office all three candidates exceeded at least one error limit. The two allocator retries on Office make that Full10 scene time unsuitable for a typical-speed headline. The complete five-room, three-seed analyses and results on independently selected visits determine eligibility. [First-pass scores](stage1_gpu/first_pass/) · [Packed projection results](projection/)

## Where the gains and errors may come from

- Storing 192 frozen decoder projections in the BF16 precision already used by their matrix multiplications preserves all 384 FP32 LoRA factors and their full adaptation scope. Both registered implementations matched two controlled full-backbone updates, including 1,152 signed-gradient and final-factor arrays. Real ten-update execution reduced Office's peak by 1,153 MiB. Separate trials compare packing and the faster parameter-restore loop. [Signed checks and production resources](projection/README.md)
- In a separate replay of the earlier three-seed Office output, substituting the supplied camera centres alone changed Narrow's accuracy gap versus equally treated Full10 from +21.63% to +6.03%. Using supplied rotations alone gave +23.52%, intrinsics alone +14.62%, and the complete supplied rig −8.25%. These contrasts use exactly the same depths. The three components interact, and the independent new Office seed above did not repeat the old full-rig advantage. [Office camera-component replay](camera_components/7scenes__office__seq-02.json)
- Actual ordinary TCO renderer gradients on two Office updates reached only one of five views at the depth/confidence output each time. All views still contributed camera information. Keeping the native depth forward and recomputing one active image for its backward matched the small CPU fixture but changed some full-resolution GPU gradients by up to 6.14%. That missed the registered 2% numerical check. A follow-up retains native batch shapes and compresses saved activations. [GPU evidence](depth_vjp/native_gpu_support.json) · [Follow-up design](../../manifests/tco_frontier_depth_native_storage_v1.json)
- Comparing ordinary TCO across two earlier worker releases with the same room, seed, source order and camera priors gives context for single-seed differences. With supplied-camera output, 4/15 matched pairs differed by more than 5% in accuracy and 7/15 in completeness. The chronological, equal-room average change was +0.27% and +3.31%. The fresh analysis uses separate rooms and paired uncertainty. [Ordinary TCO repeats](ordinary_cross_worker_repeat.json)

## Confirmation data

Six ARKitScenes Validation visits and six Hypersim test environments have separate model and reference packets. Each ARKit visit has a distinct publisher site-group identifier. The publisher does not identify the buildings. Reference surfaces use synchronized mobile LiDAR on ARKitScenes and rendered geometry on Hypersim. Raw reference geometry is excluded from model containers. The confirmation workflow seals all fresh predictions before scoring. [Cohort provenance, coverage and geometry checks](FRESH_COHORTS.md)

All experiments recorded above used local compute. RunPod spend is USD 0.
