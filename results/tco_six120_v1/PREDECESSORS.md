# Experiments leading to the six-dataset benchmark

These experiments motivated the methods in the larger benchmark and used separate, smaller cohorts. Their directed distances, runtime and peak allocation are interpreted within each registered comparison.

| Experiment | Finding | Evidence |
|---|---|---|
| PackedStorage10 dense depth consensus and leave-one-camera-out scale | Neither intervention met the frozen threshold on 7-Scenes and ETH3D. Portability estimates on ARKitScenes and Hypersim were mixed. | [Ten-site tests](../tco_packed_depth_consensus_v1/README.md) · [External test](../tco_packed_loo_external_seed7_v1/README.md) |
| Effective LoRA averaging | The four-site pilot met its geometry and delivery gate on 32/32 scored attempts. The independent site count was four. | [Pilot results](../tco_five_view_avg_lora_v1/README.md) · [Shared-trajectory diagnostic](../tco_five_view_avg_lora_shared_trajectory_v1/report.md) |
| Fixed step-eight holdout | The study compared a shared trajectory’s update-eight and update-ten readouts and measured the separately deployed worker’s resource use. | [Holdout report](../tco_step8_holdout_v1/report.md) |
| Adaptive step-eight holdout | The prospective four-site panel met its geometry criterion. The live policy missed the registered useful-win rule. | [Adaptive report](../tco_step8_adaptive_v1/report.md) · [Independent audit](../tco_step8_adaptive_v1/independent_audit.md) |

The public registration extracts include the job schedules, runtime settings, code pins and SHA-256 digests for the original registrations and private input inventories. [Registration extracts](public/predecessor_registrations.json)
