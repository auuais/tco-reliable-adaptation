# Testing the longer completion allowance on the RTX 3080

Fire seed 117 exhausted two 1,200-second ordinary TCO attempts. Its surface error is unknown under the original procedure. The supplemental study asks whether the same ten-update geometry can be delivered with a longer opportunity on this card, and how much occupied time that costs. A 3,600-second success leaves the original failure in the fixed-deadline table. [Original contingency](../manifests/tco_frontier_completion_sensitivity_v1.json) · [Independent fresh protocol](../manifests/tco_frontier_completion_fresh_policy_v1.json)

## Original cohort and triplet selection

The three methods are ordinary `Full10`, projection packing `PackedDirect10`, and projection packing with source-depth storage `PackedStorage10`. Five rooms and three seeds provide 45 original model slots. The trigger reads model terminal receipts and deadlines. No reference scores enter the trigger. A block qualifies only when at least one arm has two original timeout receipts and no completed attempt. Failed, unmeasurable, or still-running jobs each retain their actual state. Every original arm must reach its registered terminal disposition before the supplemental roster can be frozen.

```powershell
python -B scripts/test_tco_frontier_completion.py
python -B scripts/tco_frontier_completion.py status
python -B scripts/tco_frontier_completion.py lock
```

The final command writes `manifests/tco_frontier_completion_triggered_v1.json`. Commit that file before execution. Sorted triggered blocks receive all three methods in cyclically rotated order. Each runs in a new process with one common 3,600-second allowance, 8.75 GiB cap, original model worker, original source schedule and identical input packet. The GPU launcher mounts the input packet without a reference-depth mount. Only the CPU scorer receives reference data. Use the local 3080 in an agreed quiet interval. `--limit 1` runs the next eligible arm and returns. Rerunning the command continues at the first unattempted job. An empty roster consumes no GPU time. The parent project controls the order of local experiments.

```powershell
python -B scripts/tco_frontier_completion.py verify
python -B -u scripts/tco_frontier_completion.py run --limit 1
python -B -u scripts/tco_frontier_completion.py run
python -B -u scripts/tco_frontier_completion.py score
```

An ambiguous or infrastructure failure remains a recorded attempt. Investigate it before continuing. No method receives a second supplemental attempt. The host lock prevents simultaneous timings, the per-case quiet receipt records paused CPU containers, and the `PAUSE` file in `reports/tco_frontier_v1/completion_sensitivity` yields between cases. Inspect an interrupted unsealed attempt before resuming. After all triplets reach a terminal disposition, commit the compact released `results/tco_frontier_v1/completion_sensitivity/gpu_rows.json` and all three sources' original score snapshots.

```powershell
python -B scripts/report_tco_frontier_completion.py
python -B scripts/report_tco_frontier_completion.py --verify
```

The report shows the fixed cutoff, original completed-block sensitivity, triggered longer triplets, the conditional composite and omission of all triggered blocks. Each cell names its source, workers, terminal results and attempt wall times. In the composite all three reruns replace their corresponding original block together. All other blocks retain their original observations. Any missing composite error precludes full-coverage qualification. The Markdown summarizes supplied-camera comparisons. JSON includes native, supplied and supplied-versus-native outcomes, the matched renderer order, mm errors, peak allocation and timing. Occupied total time charges both the original attempts and the supplemental reruns; successful scene timers and occupied process time are distinct measures.

## Separate fresh confirmation

If no fixed-cutoff candidate can qualify because an ordinary Full10 surface is missing, the separate protocol can use a fully observed conditional study to select a candidate. The two original 5% limits, full optimizer scope and both resource gains apply. The reserved six ARKitScenes visits and six Hypersim scene groups must still be scientifically untouched. One method may use those cohorts once. The new registry, outputs, case folders and verdict are isolated from the original fresh path. After the registered exposed comparisons finish, the lead records the eligibility decision, commits the nominee and roster, and launches the authorized local confirmation.

```powershell
python -B scripts/tco_frontier_completion_fresh.py preview
python -B scripts/tco_frontier_completion_fresh.py nominate
```

Commit the issued nominee and fresh job registry. Each fresh role receives one 3,600-second opportunity. The complete model prediction manifest across both cohorts must be committed before any scoring. Independent geometry verification uses a second neighbor-query implementation at the same registered alignment.

```powershell
python -B scripts/tco_frontier_completion_fresh.py verify
python -B -u scripts/tco_frontier_completion_fresh.py run
python -B scripts/tco_frontier_completion_fresh.py seal
```

Commit `results/tco_frontier_v1/completion_fresh/sealed_model_predictions.json`, then run the CPU scoring. Commit fresh score rows before releasing the verdict.

```powershell
python -B -u scripts/tco_frontier_completion_fresh.py score
python -B scripts/tco_frontier_completion_fresh.py report
python -B scripts/report_tco_frontier_attempt_cost.py fresh-completion
```

Dataset-specific confirmation requires upper 95% bounds within both error margins and upper time and live-memory ratios below one. Describe any positive result using the actual device, paired cohorts and longer deadline. RunPod spending for this protocol is $0.
