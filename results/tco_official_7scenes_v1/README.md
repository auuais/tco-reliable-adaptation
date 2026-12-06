# PackedStorage on the official 7-Scenes benchmark

PackedStorage finished all 18 official sparse recordings on the RTX 3080 at both ten and forty updates. Standard TCO finished 11 and two recordings on the first pass. Repeating both methods in reversed order on each timeout-affected recording raised matched coverage to 12 and four. The 210-second limit includes deployment and teardown. RunPod spend was $0. [All measurements, per-recording errors and timeouts](benchmark.md)

| Updates | Matched recordings | Paired warm speedup | Peak allocated saving | Accuracy error change | Completeness error change | Pairs meeting both +5% limits |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 12/18 | 2.02× | 21.23% | +6.25% | +4.25% | 8/12 |
| 40 | 4/18 | 1.10× | 19.78% | −14.40% | −7.56% | 4/4 |

The tables use the earliest complete pair from the same pass for each recording. Positive error changes mean larger ground-truth distances. Error changes compare the arithmetic means required by the benchmark. Resource ratios are geometric means of within-recording ratios. Every matched pair used less peak memory and took less warm time with PackedStorage. The 40-update comparison covers Heads 01, Office 02 and both Stairs recordings.

![Accuracy and completeness error differences for all 18 recordings, with missing pairs marked](quality_pairs.png)

**The same Stairs recording has the largest influence on accuracy at both horizons.** At ten updates, Stairs 01 accuracy error rose from 52.16 to 71.56 mm. At forty it fell from 56.27 to 39.58 mm. As a sensitivity check, removing this recording changes the matched accuracy differences to −0.24% at ten updates and +1.23% at forty. The headline estimates include it. Both horizons use one optimizer seed. [Independent calculation and per-recording contributions](independent_audit.json)

**PackedStorage across all 18 official recordings.** Going from ten to forty updates reduced mean accuracy error from 40.07 to 25.06 mm and completeness error from 54.05 to 31.41 mm. Mean warm time rose from 22.15 to 70.75 seconds, with practically unchanged mean peak allocation of 6,191 MiB. The paper reports approximately 20 mm and 26 mm for TCO-VGGT on the full split. Those published means provide an external reference. The local TCO40 runs supply four directly matched comparisons. [Paper, Table 3](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_Learning_3D_Reconstruction_with_Priors_in_Test_Time_CVPR_2026_paper.pdf#page=6)

**Execution and scoring.** Both strict deployments ran out of memory during the first update on the two pilot Chess recordings. Both benchmark arms therefore used the same local memory management, releasing the frozen patch embedder after use and retaining only the four intermediate outputs consumed by the heads. All 24 transformer stages ran at each update. The authors’ frame order, camera priors, reconstructed point-map output and scoring code were preserved. A CPU check on a small transformer using the native attention code matched the retained outputs and signed gradients. An independent replay on a real prediction reproduced the upstream distance scores within 7 × 10⁻¹⁴ m. [Protocol](protocol.md) · [Strict pilot](strict_native_capacity.json) · [Input audit](input_audit.json) · [Tap and gradient checks](cpu_tap_parity.json) · [Evaluator](evaluator.md) · [Scoring parity](evaluator_parity.json)

The published ledger contains 72 primary and 46 paired-retry deployments. All 75 completed predictions were scored. Running `python scripts/report_tco_official_7scenes.py` verifies the released scores and recalculates the summary. [Measurements](measurements.json) · [Summary](summary.json) · [Execution settings](gpu_control.json)
