# Conditional lower-resolution frame-spacing comparison

This prespecified sensitivity panel addresses hardware censoring in the [primary 392 × 518 comparison](TCO_MATCHED_SPACING.md). At registration, the first full-resolution Office frozen job had finished and Office short TCO10 had timed out. The primary GPU run was still underway. No new reconstruction scores had been opened.

## Trigger and interpretation

Finish all primary attempts. If any of the four rooms lacks a completed TCO40 run at short or long spacing, run **all four original arms on all twelve windows at 224 × 294** on the same RTX 3080. Use terminal model receipts for this decision. Include rooms where primary TCO40 succeeded and record the number of complete primary pairs. If all four pairs are complete, leave this panel unrun. Re-run frozen VGGT at the new resolution so every adaptation comparison has its own matched baseline.

The primary results always retain the full-resolution outcomes and their denominators. Analyze each resolution separately. A complete smaller-raster estimate measures what happens at that raster. It cannot fill a missing full-resolution score or establish that its direction would be the same at full resolution.

## Implementation and endpoints

Use the registered recording IDs, original source-frame hashes, intrinsics convention, preprocessing rules, seed, learning rate, 210-second occupied limit, 8.75 GiB allocation cap and ordinary 0/10/40-update definitions. Generate new packets directly from the original RGB, depth and cameras at the smaller raster. Check the central source image, original pose and reference identity across strides. The image grid contains 336 transformer patches per view, compared with 1,036 in the primary experiment. Source images and ground-truth geometry remain separated at the model/evaluator interface.

Use the same upstream scorer, masks defined on the new raster, the two directed geometry errors and the fixed-center depth-shape diagnostic. Compute the same long-minus-short gain against FrozenSupplied per room for TCO40 and report the other comparisons. Show every arm status, including further timeouts. Both panels use local hardware only and have a zero rental budget.
