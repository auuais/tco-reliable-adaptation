# Does precision in the camera loss improve TCO reconstruction?

Prospective local experiment, 16 December 2026. The [earlier arithmetic audit](../results/research_audit_2026_12_16/README.md) found coordinate-dependent translation targets on one RTX 3080. The earlier four losses and wins inform site selection here. This is a mechanism study on exposed sites. The [registration](../manifests/tco_coordinate_invariance_v1.json) fixes the inputs and endpoints before any new scientific execution. Publish this plan first.

## Questions

1. On the historical PyTorch stack, does changing only the world coordinate frame change the signed gradients of the pose constraint? Does computing relative targets before entering mixed precision improve agreement with an FP64 reference?
2. Do those changes reach the trainable LoRA gradients in a real ten-update fit? Does stabilizing the pose branch lower accuracy and completeness errors on the original camera frame? Is the final surface less sensitive to the arbitrary choice of origin?

## Coordinate change and interventions

Use world-to-camera extrinsics. Translating the coordinate origin by vector a changes t to t + R a. The images, relative physical poses, intrinsics and reference geometry stay in their original physical relationship. For a rotation use a common orthogonal world-basis change with its inverse on the right of every camera transform. Verify both conventions against FP64. Preserve the same unshifted cameras and reference for evaluation.

Stock uses the historical Full10 worker's camera loss, including its autocast and conversion of targets to the predicted pose dtype. Stable starts from the original camera packet, computes relative targets in FP64, and evaluates the pose loss and predicted-pose decoding in FP32 outside autocast. Preserve the upstream geodesic angle, clamp, normalized translation L1 and relative weighting. Limit recomputed camera arithmetic to the pose-loss branch. Check the actual dtypes at the loss and retain original model packet digests.

## Isolated camera gradient experiment

Use all 16 registered five-view rigs. Evaluate identity, shifts of 1 and 10 m on every axis, and a common 90-degree rotation. Compare stock, FP32-only, early recentering only, and the combined implementation with an FP64 reference at the same perturbed physical camera prediction. Use a fixed transported prediction with nonzero residuals to exercise the rotation and translation derivatives. Log perturbations, dtypes and clamp/zero behavior. Record maximum target drift in mm, loss terms, signed cosine and relative L2 distance to FP64 for rotation and translation gradients in a common tangent parametrization. Report zero norms and nonfinite values explicitly. The nominal target for maximum 1 m origin drift is 0.1 mm. Assess gradient improvement by lower relative L2 error and higher cosine, with per-site counts and distributions.

## End-to-end experiment

Run standard five-view TCO for ten Adam updates at 392 × 518 using camera priors, learning rate 0.0003, rank 4, alpha 16, the original RGB rendering loss and the same four retained transformer outputs as the local Full10 path. Four registered sites include a previously helpful and harmful case from each of Hypersim and ARKitScenes. Cross stock/stable arithmetic, original/translated (+1 m each axis) and seeds 7, 17, 42. This gives 48 primary fits. Repeat the seed-7 original-frame fit in **both** arms on each site in fresh executions. These eight repeats estimate same-condition variation. A missing first attempt stays in the coverage ledger. Only identical-condition retries may supply missing outputs.

Verify the same model, initialization and sampled view orders in matched arms, ten actual updates, no reference depth in model input and the pinned evaluator. Save the full signed first-update LoRA gradient or a lossless representation, its parameter order, norm and hash. Compare stock and stable frame-to-frame gradients by signed cosine and relative L2 on the concatenated vector. Exact repeats estimate renderer and optimizer variation. The local pose tangent gradient has an FP64 oracle. The full combined model gradient has repeat and invariance controls. Do not interpret full-gradient agreement as accuracy against an unmeasured FP64 network gradient.

## Evaluation and decision

- **Primary geometry.** Native final reconstruction at the **original camera origin**. Score registered mean prediction-to-reference distance (accuracy) and reference-to-prediction distance (completeness) separately using the pinned similarity alignment, rigid ICP and nearest-neighbour evaluator. Keep the original mask fixed across arms.
- **Secondary geometry.** Repeat the comparison at the shifted origin. Replay both depth fields using the original full supplied cameras, frozen scale and the same label-free global depth normalization as the preceding fixed-rig replay. Verify the archived frozen baseline against its published score. Report per-site frozen comparisons as context.
- **Pairing.** For each site, average the three matched log ratios of stable/stock, then average the four sites equally and exponentiate. Negative percentage error changes are improvements. Publish every site and seed, original/shifted sensitivity, both-win counts, the worst regression, and the frequency either endpoint exceeds +5%. Report absolute origin-induced variation within each arm and same-seed repeat variation. The four selected sites do not warrant a population claim.
- **Decision.** State separately whether target drift passed the 0.1 mm test, whether signed pose gradients approached FP64, whether full update gradients became more invariant, and whether mean surface accuracy fell at the original origin. Progress toward the publication target requires at least 5% lower accuracy error, completeness error no more than 5% higher, and improvements that survive repeat and per-site inspection. A large benefit under an artificial shift alone supports origin robustness. Agreement at the nominal origin answers the reconstruction question.
- **Resources.** Use only the local RTX 3080 with the 8.75 GiB allocator cap for full fits. Start with a 210 s model limit. Allow an explicitly logged longer local retry on failure or observed stalls. Apply the same retry options to both arms. Log completed updates, GPU peak, elapsed time and attempts. CPU scoring can run independently. RunPod budget is $0. Private predictions and gradient arrays stay in local scratch. Publish portable numerical evidence, source hashes, failures and analysis.

An independent CPU replay will validate the published aggregation. Any change to an inference or measurement rule after execution starts must be dated and described beside the original rule.
