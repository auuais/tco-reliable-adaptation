# Trading memory for map latency on the RTX 3080

Registered December 8, 2026, before the first new GPU result. This is a local engineering pilot for five-view reconstruction using recorded inputs. A sensor or a robot control loop is outside the measurement.

## Question and reference conditions

Can extra working memory reduce either the wait for the current map or the interval between successive maps, while preserving the ten-update reconstruction? The primary comparison is against unchanged **resident PackedStorage10**. Standard **resident TCO10** is the reference for reconstruction accuracy and completeness. A fresh-process control explains how much of an apparent speedup comes from loading, configuring and placing a model.

Use one 10 GiB RTX 3080, one active GPU experiment, an 8.75 GiB PyTorch allocator budget, a 210-second watchdog per window, and no rental resources. Record effective GPU capacity, current free memory, background utilization, allocation retries and OOMs. Record watchdog phase; an infrastructure failure is not a reconstruction timeout. Keep timed-out cases in the denominator.

Use the same packed weights, five views and raster, camera priors, ten sequential Adam updates, all 384 full-decoder LoRA tensors, LR 0.0003, seed 7 and the existing evaluator. Reference depths and geometry are available only to the offline evaluator. Register packet identifiers, paths or digests, frame order, prediction hashes and arm order before comparing scores. The development set is KITTI drive 0061 plus Office and Courtyard. These scenes were previously studied. Keep the other two established KITTI profile drives for timing confirmation if a candidate advances. Record any missing inputs or run substitutions.

## 1. Resident model and control

Measure current fresh executions separately from steady service. Keep the frozen base resident for one arm at a time. Clear prior-scene state, restore or reinitialize every adapter, optimizer, cache and RNG state, and record checks. Revisit a first input after a different one. Compare its initialization, view order and final reconstruction with fresh executions and normal duplicate variability. If native TCO10 cannot fit on a larger scene, report the missing local quality control separately. Archived matching native results can contextualize the local result; cross-device timing cannot replace local timing.

Time from input availability through a synchronized CPU-readable map. Report model placement and warm-up separately. Where packets are already decoded before entering the timer, label this interval **model service time**. Measure one-time startup, fresh service, resident service and first vs later requests separately. A reused checkpoint or Python process alone does not establish GPU residency.

## 2. Retain expensive projections within each update

Run an isolated replay trace first. Identify the repeated linear projections in transformer backward, their shapes and actual replay costs. Compare unchanged checkpointing with two policies allowed to retain up to 256 and 512 MiB of projection outputs across live checkpoints. Allocate the budget by replay time saved per retained MiB. Use the same retained policy across scenes or disclose raster-specific selection. Avoid retaining values across an optimizer update. Record observed retained bytes, hits, avoided replays, added peak allocated/reserved GiB, and fallback paths. A budget is a ceiling on the new storage and does not by itself predict the allocator peak.

Compare signed gradients or optimizer deltas from a matched state against repeat controls, then compare the two final geometric errors against ground truth. Time the clean implementation with tracing disabled, in counterbalanced order across repeats. If there is a correctness or resource failure, keep the failed record, diagnose it, and run a safe correction with a new identifier. A policy that the checkpoint implementation never calls cannot count as an experiment on caching.

## 3. Pipeline preparation of independent windows

Use the same persistent model for serial and pipelined execution. Test a single lookahead request, a bounded input buffer and the same stream of recorded packets. Process the same number of windows in the same order; scope preprocessing, model-state reset, CPU-to-GPU transfer, reconstruction and CPU-visible export consistently. Keep mutable adapter/optimizer state private to each request. Input preparation can overlap adaptation. Only claim GPU transfer overlap when the implementation uses pinned buffers, nonblocking transfers, explicit CUDA stream dependencies and measured overlap. Keep one reconstruction on the GPU at a time in this first experiment.

Run both policies on the same source-ready replay timeline, with at least one warm-up excluded and startup/drain reported. Log readiness, enqueue, service start and completion. Derive paired per-window latency, time including the queue, first map latency, consecutive completion intervals and total makespan. Label a backpressured replay explicitly. Never present service time for a growing queue as sensor latency. Estimate an upper bound from measured preparation time before doing a larger streaming run.

## How decisions will be made

For the smoke tests, repeat matched inputs at least twice wherever the hardware permits. Alternate arm order and distinguish fresh-process repeats from same-process repeats. Report paired raw seconds, differences, peak allocated and reserved memory, and valid pair counts. Use median and range for a small pilot. A tail percentile from a handful of requests cannot establish deployment jitter.

Promote a candidate to a larger, local validation only if the pilot shows a repeatable benefit on its intended metric, no correctness defect, no systematic allocator retries or timeouts, and no material geometry regression. Use **5% lower paired median service time** for caching or **5% lower paired makespan / interval** for pipelining as an engineering threshold for follow-up. These cutoffs are decisions for this pilot. Report smaller gains and costs too. Both mean accuracy-error and completeness-error ratios must be at most 1.05 relative to matched TCO10 for a quality claim. Report camera/input conditions, each component, scene-level exceptions and missing comparators. A small development pilot supplies preliminary ratios, not benchmark-level noninferiority.

For confirmation, freeze the winning policy first, then use additional driving and larger-raster windows, counterbalanced order and at least three repeated paired blocks. A publishable p95 claim requires a longer replay with many independent requests and uncertainty estimates grouped by scene or sequence. A future deployment test should collect actual camera timestamps and measure map age. This protocol establishes the software and memory trade on a desktop GPU.

## Existing evidence

- [KITTI update timing](../results/tco_kitti_update_profile_v1/README.md) and [repeated operator profile](../results/tco_kitti_update_operators_v1/README.md).
- [Previous whole-block retention](../results/tco_five_view_replay_cache_v1/README.md).
- [120-window A40 quality and resource reference](../results/tco_six120_a40_v1/README.md).
