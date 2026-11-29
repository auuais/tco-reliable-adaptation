# Ten-step SOL handoff — archived evidence first

The user has abandoned forty-step testing. Do not launch or extend it. The lead plans/monitors/interprets; GPT-6.1 SOL executes and publishes within the elapsed/weekly reserve guard. No new rental. First reuse saved ten-update predictions and existing CPU evidence; this note does not launch a GPU job.

**Development winner: PackedStorage10**, the only tested method meeting both +5% mean error point limits, 1.25× speed and 20% live-memory targets on the same 12 delivered Full10 pairs. It combines frozen-projection BF16 packing, direct parameter restore and source-view depth activation storage, training all 384 LoRA tensors across 24 paired stages for ten Adam updates. It is not Cache10's frozen-prefix/suffix adaptation. Full10 already reuses input patch embeddings and four head inputs; distinguish this common reuse from Cache10. [Definitions](../results/tco_frontier_v1/README.md) · [Four matched methods, revision 22973a3](../results/tco_frontier_v1/four_arm_pareto/README.md)

| Method vs Full10, identical delivered pairs | Accuracy change | Completeness change | Speedup | Live peak saved |
| --- | ---: | ---: | ---: | ---: |
| Cache10 | +35.75% | +35.97% | 2.810× | 23.62% |
| Narrow | +30.27% | +29.52% | 2.796× | 21.79% |
| PackedDirect10 | −0.27% | −0.84% | 2.445× | 14.64% |
| PackedStorage10 | −0.36% | −0.63% | 2.659× | 22.02% |

All use supplied camera poses/intrinsics and each method's own **final** depth multiplier. The old approximately fourfold Cache10 headline used Full40 as denominator and is not a ten-versus-ten result. PackedStorage10's one-sided quality upper bounds are +4.08% accuracy and +5.05% completeness: a point winner, not a supported fresh-data/noninferiority win. All 15 packed cases finished first attempt; Full10 delivered 12/15. Missing Full10: Fire seed117, Office seeds117/1017. These five rooms are exposed development data. [Raw matched rows and hashes](../results/tco_frontier_v1/four_arm_pareto/comparison.json)

| Room | Matched seeds | Full10 → Packed accuracy mm | Completeness mm | Scene seconds |
| --- | ---: | ---: | ---: | ---: |
| Chess | 3/3 | 16.68 → 17.09 | 20.15 → 21.82 | 249.33 → 22.71 |
| Fire | 2/3 | 15.73 → 15.70 | 16.69 → 16.81 | 98.32 → 22.55 |
| Office | 1/3 | 22.14 → 21.62 | 24.63 → 24.99 | 188.09 → 23.30 |
| Courtyard | 3/3 | 409.44 → 375.33 | 350.16 → 286.73 | 30.98 → 21.62 |
| Electro | 3/3 | 86.91 → 92.71 | 73.27 → 76.55 | 28.36 → 20.92 |

This is **not 5/5 room-wise**: Chess completeness +8.30%, Electro accuracy +6.68%. Medians use available matched seeds, then equal room weighting. Six Full10 outputs had allocator retries; on the six retry-free ETH3D pairs speedup is 1.39×, live peak saving 22.07%, cold elapsed saving 24.13%. Across all 12, reserved peak fell 16.39%. Scene time starts with CPU-loaded model and ends with CPU cloud; cold time includes checkpoint loading. [Coverage, timing and uncertainty](../results/tco_frontier_v1/ORIGINAL_DEVELOPMENT.md)

## Reuse saved ten-step evidence before new training

The archive already contains Full10 (12 complete), PackedStorage10 (15), PackedDirect10 (15), Cache10 and Narrow exposed outputs. Use released identities and private saved predictions/readouts; verify hashes and masks before any CPU rescore. [Input inventory](../results/tco_fixed_camera_cache10_v1/archive_inventory.json) · [Full10 rows](../results/tco_frontier_v1/stage1_gpu/gpu_rows.json) · [Packed rows](../results/tco_frontier_v1/depth_storage/gpu_rows.json)

Existing CPU candidates/controls are native versus supplied cameras, final versus shared starting scale, supplied camera component substitutions, and fixed RGB-only scale/readout rules. Existing entry points include `audit_tco_frontier_readout_scale.py`, `report_tco_frontier_courtyard_scale.py`, `study_tco_photometric_scale.py`, `audit_tco_frontier_scale_choice.py` and `audit_tco_frontier_held_view_scale.py` under `scripts/`. Inspect their pins and CLI before reuse; do not run any GPU launcher. Keep identical readout access for Full10 and PackedStorage10 and keep frozen VGGT/aligned ground-truth controls. A starting-scale oracle choice is not a deployable winner: Courtyard median improves to 340.70/250.35 mm but the same switch harms Electro. Camera-spacing and photometric selectors chose final scale everywhere, giving no geometry gain. [Scale results](../results/tco_frontier_v1/scale_choice/README.md) · [RGB selector](../results/tco_frontier_v1/photometric_scale/README.md)

Prepared fresh inputs are six ARKitScenes Validation visits (381879,381888,381893,382319,382320,382321) and six Hypersim test scenes (ai_003_007,ai_005_001,ai_008_005,ai_010_003,ai_011_007,ai_013_010), five frames each. Data preparation/geometry audits are complete; no fresh model success is established. ARKit visits have distinct published site groups, not verified building identities. Hypersim uses distinct scene-prefix groups. Re-audit exposure before any fresh nomination. [Preparation, counts, paths and existing commands](../results/tco_frontier_v1/FRESH_COHORTS.md)

Before later authorized fresh execution, freeze the ten-step candidate/readout, Full10 same-readout and native controls, seed/roster and all score/resource boundaries. The existing confirmation workflow is `lock_tco_frontier_confirmation.py` → `run_tco_frontier_confirmation.py` → `report_tco_frontier_confirmation.py`; its old eligibility rules and optional Full40 controls must be reconciled with the user's ten-step-only instruction before use. Do not run an old roster unchanged or relabel an exposed room as fresh.
