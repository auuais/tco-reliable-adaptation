# Does more GPU headroom make PackedStorage10 faster?

**A40 experiment registration · December 9, 2026 · Prepared for later execution**

The RTX 3080 study found a 31% resident latency advantage for PackedStorage10 over TCO10 on KITTI. Native resident TCO10 failed to fit on Office and Courtyard. The smaller, narrowly implemented cache saved only 0.22% median time on KITTI, and CPU prefetch missed its target. An A40 lets us recover the missing native controls and ask whether the projection cache pays for itself when memory pressure is low. [3080 results](../results/tco_robot_latency_v1/README.md)

## Hypotheses and controls

1. **Residency.** Compare fresh and persistent service for both methods on the A40. A fresh request starts in a separate process, loads and places the checkpoint, then runs one window. Record initialization and service separately. A resident request reuses only frozen weights. Every request must start with the same adapter digest, empty Adam moments, reset RNG and scene caches, and the expected source-view order. Save the digests and sequences and compare them across paired runs.
2. **Memory for latency.** Compare ordinary resident PackedStorage10 with caches capped at 256 and 512 MiB of selected projection outputs. Run both the original broad interception and the narrower interception used in the final KITTI test. Hold the 25/50 projection identities fixed to the 3080 ranking. An A40-only trace characterizes replay costs without changing those lists. An extra narrow Courtyard condition extends the 3080 pilot to a scene where only the broad policy received a clean local comparison. [Locked projection lists](../results/tco_robot_latency_v1/stage2/projection_plans.json)
3. **Streaming.** Test the actual ten-update resident worker with serial packet preparation versus a one-packet CPU lookahead. Use the same queue, order, CPU-readable map definition and reset logic in both arms. Source packets are already available at block start. Interpretation concerns queued map delivery from prepared data; raw camera capture, a real robot control loop and simultaneous GPU reconstruction would require different tests.

Use one NVIDIA A40, SM 8.6, BF16, five views, seed 7, LR 0.0003, ten Adam updates, the full set of 384 FP32 LoRA factors, a GPU-resident patch embedder, supplied camera priors for adaptation and the **predicted-camera** point cloud for evaluation. TCO10 here is the same registered local full-decoder implementation used on the 3080. The earlier six-dataset A40 benchmark used different placement and timing boundaries; its timings serve only as a cost estimate. [Hardware history](../results/tco_six120_a40_v1/README.md)

| Five-view input | Frames | Network raster, H × W |
| --- | --- | --- |
| KITTI drive 0061, image 02 | 524, 525, 526, 527, 528 | 154 × 518 |
| 7-Scenes Office, seq-02 | 0, 200, 400, 600, 800 | 392 × 518 |
| ETH3D Courtyard | 0, 5, 10, 15, 20 | 350 × 518 |

Reuse the exact archived input arrays, camera priors, masks, and reference geometry. Only RGB and camera priors enter the GPU workers. All full-resolution reference files stay with the local CPU evaluator. [Input fingerprints](../results/tco_robot_latency_v1/stage1/inputs.json)

## Registered run order

The **primary A40 profile** sets the PyTorch allocator fraction to 1.0. Record device-visible memory, free bytes, PyTorch allocation/reservation peaks and allocator retries before calling a run pressure-free. A nominal 48 GB card need not expose 48 GiB. The **optional A40 profile** uses a fresh process with an enforced 8,960 MiB allocator budget. Comparing these two on the same card isolates one aspect of allocator capacity. The cap cannot recreate Windows display-driver paging or the 3080's compute and bandwidth.

| Phase | Full-memory A40 schedule | Ten-update requests |
| --- | --- | ---: |
| Fresh and resident controls | Each method, each scene, two fresh and two resident measurements; four additional resident warm-ups. Reverse method order in round two. Revisit KITTI after the other scenes in each resident process. | 28 |
| Replay trace | One isolated zero-cache trace per scene. Capture replay-only projections, sizes and costs. | 3 |
| Correctness | Two scopes × three scenes. Within each session run zero, 256, 512, zero. Compare signed LoRA gradients at updates 1 and 10 to the duplicate-zero variability. Require actual replay hits and elementwise equality against a native recomputation at the identical state for every cached site at all ten updates. | 24 |
| Clean cache timing | One session per scope and scene. Exclude a zero-cache warm-up. Time 0/256/512 then 512/256/0, plus an uninstrumented anchor to measure hook overhead. Exact replay checks and profiling are off during these measurements. | 48 |
| Queued map delivery | One excluded warm-up plus four blocks, serial / lookahead / lookahead / serial, each with KITTI, Office, Courtyard in that order. | 13 |
| **Primary total** | **32 sessions**, including all warm-ups, traces, proofs and controls | **116** |

The **optional, separately reported 8.75 GiB sensitivity** adds 21 requests in eight sessions. For each scene and method, run one warm-up and one resident measurement (12 requests). On Office, run the narrow +256 MiB proof with matching zero controls (3), then a warmed, mirrored zero/+256 clean pairing and uninstrumented anchor (6). This targets the Office failure on the 3080. The primary report remains interpretable if only full-memory sessions are ever authorized. The small optional arm supplies a sensitivity check, not a second full benchmark.

Full and capped clean timing sessions require successful matching proof receipts. A failed proof closes that scene/scope session conservatively. Preserve which dose actually failed and which dose was consequently unmeasured. Run one GPU worker at a time. Keep other GPU and CPU scoring jobs off the benchmark host while timing. Log GPU model, driver, CUDA, torch, allocator configuration, clocks/power/temperature or periodic device telemetry, free VRAM and host CPU/disk configuration. Unchanged allocation retries, OOMs and watchdog exits belong in the denominator.

## Endpoints and decision

- **One map.** Report synchronized seconds from a decoded packet to a CPU-readable native point cloud. Separate input preparation, model initialization, service, post-map audit/reset and disk export. Compare fresh and resident service under identical boundaries. Report startup amortization explicitly.
- **Successive maps.** Compare time to first map, time to last CPU-readable map (makespan), full drain, and inter-map intervals. Report serial block 0 against lookahead block 1, and serial block 3 against lookahead block 2. Show the serial preparation fraction that could theoretically be hidden. Two paired blocks cannot establish a deployment p95.
- **Memory.** Report peak allocated and reserved GiB separately, plus actual projection bytes retained and hits per update. Cache ceilings apply to the retained outputs. Temporary workspaces and fragmentation may produce a larger change in process peaks.
- **Geometry.** Score native accuracy and completeness errors against the same ground truth and masks, with Umeyama alignment, rigid ICP and the original nearest-neighbor evaluator. Independently recompute both and require agreement within 0.000001 mm. Compare per-scene median errors to **same-A40, same-profile resident TCO10**; fresh methods use fresh TCO10. Also show each candidate versus its same-session zero-cache PackedStorage10 control. Missing native comparators stay missing.
- **Promotion.** For each fixed scope and dose compute 1 − candidate time / paired zero time for each mirrored repeat, take the median within scene, then the equal-weight mean across the three scenes. Require at least 5% lower service time and a positive gain in both repeats on at least two scenes. For streaming require at least 5% lower paired median makespan and improvement in both pairs. In either case both equal-scene mean error ratios must be ≤1.05 against matched native controls; publish all per-scene exceptions. Require complete primary pairs, successful numerical checks and no recurring pressure failures for a cross-scene recommendation. Incomplete cells can support a scene-specific finding. The three previously studied scenes measure transfer across hardware; they are not independent held-out evidence.

## Preparation and later execution

The [registration](../manifests/tco_robot_latency_a40_v1.json) and [offline plan builder](../scripts/plan_tco_robot_a40.py) regenerate ordered inputs, worker plans, comparison dependencies and expected window IDs from Git. Running the builder only hashes files and writes JSON. Example on the workstation, using a new output directory:

```powershell
python -B scripts/plan_tco_robot_a40.py --verify-local-inputs --write .build/tco-robot-a40-v1/plans
```

For a later authorized session:

1. Confirm a current all-in price, budget, and wall-clock stop time. Stage this Git revision and the matching upstream TCO revision `65387333877723cf99086f7f29089379dd50c59a` with the recorded export patch. Reuse the previously pinned PyTorch 2.7.1+cu128, renderer build, upstream file checks and allocator settings. Record the exact Git SHA and runtime before measurement. The six120 cloud queue is a different experiment. Its environment and checksum files are reusable. [Pinned environment and asset setup](../configs/tco_six120_a40/bootstrap.sh)
2. Use `/workspace/tco-robot-a40-v1` for the study, or regenerate the plans with the chosen absolute Linux `--remote-root`. Copy the generated JSON under `plans/`, the three model-side NPZ files under `assets/model/<slug>.npz`, and `config.json` and `model.safetensors` under `assets/checkpoints/VGGT-1B/`. From the checkout run `python -B scripts/plan_tco_robot_a40.py --verify-staged-assets /workspace/tco-robot-a40-v1`. Set `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.75,expandable_segments:True` before Python starts. Verify the exact gsplat binary, including its bound extension path. [Historical asset pins](../results/tco_six120_a40_v1/registration.json)
3. Use a provider-side stop or independent watchdog in addition to the session supervisor. Set the worker cutoff early enough to retrieve and hash artifacts and stop the billed pod. The [single-session supervisor](../scripts/run_tco_robot_a40_session.py) accepts a run root, one ID from the generated schedule, an explicit `--execute` and `--cutoff-utc`. It never starts or stops a provider pod. The first two session IDs are `full-fresh-drive0061-TCO10-1` and `full-fresh-drive0061-PackedStorage10-1`. Use them as the pilot, verify receipts and observed billed pace, then continue the ordered primary sessions if affordable. Each request has an external 210 s watchdog; initialization/export have separate phase deadlines. Keep failed sessions and their partial receipts. Distinguish a budget cutoff, scientific timeout, admission decision, actual allocator OOM and unstarted request.
4. Retrieve and verify the plans, session ledgers, logs, native predictions, proof gradients, per-block streaming maps and runtime metadata. Stop the pod and confirm stopped status and any storage charges. Score on the workstation with `python -B scripts/score_tco_robot_a40.py --root <downloaded-study-root> --out <new-report.json>`. Store the cost receipt, matched denominators, timing pairs, quality deltas and failure table with the eventual report. The local scoring command uses the pinned CPU container and local model/reference locations in the input registry.

## Cost envelope

The last measured rental was **$0.590/hour for the A40 plus $0.007/hour for 50 GB temporary storage**. Those historical rates yield $0.60 for one hour, $0.90 for 90 minutes, and $1.19 for two hours. The previous isolated ten-update tasks averaged roughly 30 s occupied for packed and 34 s for native. The new schedule shares initialization between some requests and adds expensive proofs and possible timeouts. **Allow roughly one to two hours for the primary pilot series**, including staging and export; use the first two sessions to revise the estimate. An optional extra 30 minutes would add about $0.30 at that rate. These are planning estimates; setup delays, current quotes and billable transfer or persistent storage affect the total. The earlier A40 budget applied to its own study. This registration makes no rental or spending commitment. [Recorded rental receipt](../results/tco_six120_a40_v1/rental.json)
