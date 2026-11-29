# Outlier research handoff — design only

**Deferred by user (30 November 2026): all forty-step testing and the forty-step follow-up design below are abandoned for the active work. Preserve these historical reports. Prioritize ten updates and the winning method under [the current ten-step handoff](TCO_TEN_STEP_SOL_HANDOFF.md). This document authorizes no run.**

The lead plans, monitors the quota/reserve and interprets evidence. GPT-6.1 SOL executes the frozen implementation and publishes verified results. The run steward owns completion and publication of the existing serial controller. No new rental is authorized. This note documents a follow-up design; it does not approve a run or alter any signed protocol. Preserve the existing 1% weekly quota guard.

Current evidence is one Courtyard scene at two seeds. Both methods improve the same retained three-frame target with changed context, but PackedStorage40 misses the 5% same-window error criterion against Full40 at seed 17. See [achieved context results](../results/tco_frontier_v1/connected_context/RESULTS.md), [registration and existing commands](TCO_COURTYARD_CONTEXT.md), [frozen-depth correction](../results/tco_frontier_v1/forty_step/frozen_depth_anchor/RESULTS.md) and [centered-SIFT correction](../results/tco_frontier_v1/forty_step/sift_view_scale/SURFACE_RESULTS.md). These findings establish neither connectivity alone nor method generalization.

## Fresh-window context design

Only after the original 15 room/seed pairs finish and the reserve permits, screen at least three previously unused ETH3D rooms/windows using images and calibrated geometry alone. Before reading scores, freeze the eligible roster, exclusions, deterministic view-selection rules and picks. Apply identical rules to Full40 and PackedStorage40.

Retain three target photographs and their exact reference masks in both conditions. Compare the old context with two alternate bridge photographs. Fit alignment and score using the same retained three-frame support in both conditions; report full-five distances separately because their targets differ. Keep frozen VGGT and aligned ground-truth baselines. Report accuracy and completeness separately, all terminal attempts and missing outcomes, and efficiency including candidate-image matching latency and peak memory. Selection/matching overhead belongs in the measured pipeline.

## Separate fixed-five track

Restrict this track to RGB-only conditional relative-scale correction on the unchanged five photographs. Predefine the support threshold and abstention rule before scoring, preserve abstentions and negative cases, and validate on fresh windows before any method claim. Keep frozen VGGT, ordinary Full40, uncorrected PackedStorage40 and aligned ground-truth controls. Do not substitute the changed-context result for evidence about this fixed-five method.

## Existing seed 1017 publication ownership

The run steward retains the already authorized serial controller and quiet CPU release schedule; this handoff starts no work. When existing seed 1017 receipts appear, publish their achieved results with matched frozen/ordinary/optimized controls, both ground-truth errors, source/hash and arithmetic checks, missing/negative outcomes and measured resources. Extend the readable correction tables only for actually generated receipts. Keep the current two-seed context result distinct unless an additional context experiment was independently registered and authorized. Existing report generators are [depth-anchor](../scripts/report_tco_depth_anchor.py), [context](../scripts/report_tco_connected_context.py) and [SIFT surface](../scripts/report_tco_sift_surface.py); their current releases are pinned, so a later milestone requires explicit source updates rather than silently reusing old labels.
