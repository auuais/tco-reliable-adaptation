# Can frozen cameras identify where the TCO10 precision fix helps?

## Question and evidence

Use CPU replay of saved five-view runs. Compare the combined camera arithmetic fix with stock TCO10 at identical update counts. Both use the same supplied cameras in the primary reconstruction readout. The question for a deployment rule is which arithmetic to use before adapting. The question for the mechanism analysis is what changed during adaptation. RunPod budget is $0.

The development cohort is the six real ARKitScenes sites in `tco_precision_fresh_sites_v1`, scored against device depth. The assessment cohort is the twelve distinct real ARKitScenes sites in `tco_precision_independent_scans_v1` with independent Faro reference scans. Verify disjoint physical IDs. Earlier work has already published the endpoint labels in both cohorts. This is a retrospective transfer check. A prospective claim requires new sites.

## Fixed predictor

1. Use model inputs, supplied camera parameters and the frozen VGGT archive for each site. Keep adapted predictions, optimizer traces, ground-truth depths and scans out of feature extraction.
2. Form the stock and corrected rotation-loss gradients on decoded frozen cameras using their recorded arithmetic boundaries, including the FP32 trace reduction. Project both onto the same three physical rotation-tangent directions for each of the four non-anchor cameras. Flatten the twelve coordinates. The score is `||g_stock - g_fix||₂ / max(||g_fix||₂, 1e-12)`. Record validity and gradient norms. Archived cameras omit the original pose-head encoding. This score estimates the discrepancy at the rotation output. Record the CPU dtype conventions and sanity checks.
3. Fix the proposed direction before matching features to assessment outcomes. A higher score predicts the fix will help. Fit a single threshold on the six development sites. Predict the fix if the score is above the chosen threshold, otherwise use stock. Allow all-stock and all-fix policies. Select maximum balanced accuracy for the joint label defined below. Resolve ties by selecting fewer fixes, then the higher threshold. Unavailable features fall back to stock. Freeze development-derived decisions for the twelve sites before running the assessment comparison. Additional frozen camera descriptors are descriptive controls.
4. The joint label is lower accuracy error and at most 5% higher completeness error. Also report accuracy-only wins, improvements on both errors and meaningful wins (at least 5% less accuracy error with the same completeness limit). Form each site's effect by averaging the three matched-seed log error ratios. Pool sites equally and transform back to percent. Lower is better. Compare the gate with always-stock, always-fix and a clearly labeled retrospective oracle. Report false alarms, misses, ties, site-level one-sided exact rank test, leave-site-out sensitivity and seed-repeat sensitivity where available. Treat each physical site as one observation.

## Mechanism and interpretation

Trace matched initializations, camera representation boundaries, actual signed LoRA gradients, changes over the optimizer trajectory, and same-arm repeat variation. Compare changes in spatial depth residuals against the projected Faro scan with changes in the two official aligned, directed surface errors. Check whether the strongest site drives a pooled result. Endpoint and training-time diagnostics can explain a finished run, but they are unavailable to the pre-adaptation rule.

As a secondary check, inspect whether cross-view agreement under identical supplied cameras even prefers the better reconstructed endpoint on archived matched fits. Report view coverage, missing or tied scores and within-site aggregation. An endpoint check with access to updated depths is exploratory and does not validate a frozen-input decision.

Report numerical mechanisms, geometric observations and uncertainty separately. Select the next RTX 3080 experiment after this replay. No training or GPU runs are part of this analysis.
