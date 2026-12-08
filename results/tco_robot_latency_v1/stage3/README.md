# Stage 3 packet replay

The producer verifies and decodes sealed RGB and camera-prior NPZs while the same resident `PackedStorage10` worker reconstructs the preceding window. The consumer and CUDA calls stay on the main thread. The producer can own one future packet while the current consumer owns another. The consumer releases its input after the worker returns from synchronized CPU export and per-window reset. Both policies use the existing worker’s blocking pageable transfers and the native predicted-camera point map.

## CPU feasibility

| Packet | Raster | Median prep | Observed range |
| --- | ---: | ---: | ---: |
| KITTI drive 0061 | 154 × 518 | 29.84 ms | 27.75–47.57 ms |
| Office seq-02 | 392 × 518 | 64.12 ms | 57.72–81.03 ms |
| Courtyard | 350 × 518 | 66.02 ms | 53.99–81.43 ms |

Ten Windows reads per packet include file SHA-256, NPZ read and decompression, five-view layout and finite-value checks, and decoded-array SHA-256. The file cache was uncontrolled. At a hypothetical 13.34 seconds of service for each window, the first prep remains exposed and perfect overlap of the other two median preps saves 130 ms, or **0.32%** of serial makespan. All three preps are 0.40% of that scenario. The 13.34-second reference is the fastest archived clean KITTI PackedStorage10 warm result, used here only as a sensitivity scenario. The larger rasters have their own service times. The 40 ms simulated consumer arms exercise scheduling and cannot estimate GPU speedup. [CPU receipts](cpu_feasibility.json), [KITTI timing](../../tco_kitti_update_profile_v1/README.md).

Substituting the first Stage 1 resident service medians of 10.14, 18.25 and 16.60 seconds gives **0.29%** ideal savings under the same perfect-overlap calculation. This estimate combines Windows prep with separately measured model service. The GPU replay measures both phases in the same container. [Resident baseline](../stage1/baseline.json).

## GPU comparison

The run uses an excluded KITTI warm-up followed by serial, lookahead, lookahead and serial blocks. The sealed order in each block is KITTI drive 0061, Office seq-02 and Courtyard. The default timeline makes every recorded packet source-ready at block start. Admission is backpressured by the one-slot lookahead. An optional fixed interval applies the same ordinal-relative arrival schedule to each block. Source-ready-to-map latency includes waiting behind earlier queued packets. A newly arriving physical frame would have its own acquisition time, camera decoding cost and time until the full five-view input is available. This study measured prebuilt packet replay, so its latency estimates apply to the specified queued load.

Reported wall spans include source notification to CPU-readable map, admission wait, prep, consumer start, synchronized H2D completion, inter-map intervals, first-map latency and the last block drain. The worker retains its normal reset and receipts between windows. The separate map-only hash and disk serialization run after the block. The offline evaluator alone reads reference geometry. The 5% promotion threshold applies to paired makespan or inter-map interval improvements, with resets, quality, and resource checks from the registered protocol. [Protocol](../../../docs/PACKEDSTORAGE_ROBOT_LATENCY.md).

| Block | Policy | First map | Next map gap | Last map gap | CPU-ready makespan | Through drain |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Serial | 10.143 s | 18.640 s | 16.780 s | 45.563 s | 46.312 s |
| 1 | Lookahead | 10.308 s | 18.769 s | 16.883 s | 45.960 s | 46.368 s |
| 2 | Lookahead | 9.752 s | 18.784 s | 17.473 s | 46.009 s | 46.417 s |
| 3 | Serial | 9.816 s | 18.606 s | 16.586 s | 45.008 s | 45.650 s |

Both lookahead blocks were slower than their matched serial blocks. CPU-ready makespan increased by **0.87% and 2.22%** (paired median 1.55%). Through drain, the increases were 0.12% and 1.68%. The median paired gap increased by 0.83% across the four inter-map intervals. Source-ready-to-map differences for the three packets were +0.165, +0.294 and +0.397 s in the first pair and −0.065, +0.114 and +1.001 s in the second pair. Startup took 24.265 s and the excluded warm-up was CPU-ready in 11.820 s.

In-container serial preparation used 0.51% of makespan in each block. The two later packets account for **0.410% and 0.415%** of serial makespan, an upper bound on what perfect prep overlap could save at those measured durations. The lookahead blocks overlapped 244 ms and 222 ms of CPU prep with the preceding window's service. This is host prep overlap. The consumer starts synchronous H2D after receiving the prepared packet. Consumer start through synchronized transfer completion was 14.3–18.7 ms, an upper bound that includes reset and setup. The instrumentation has no transfer-start timestamp.

All 12 timed windows completed, with a 7.24 GiB maximum allocated and 8.30 GiB maximum reserved in both policies. Office caused two allocator retries in every block, evenly split between the policies across the run. No window ran out of memory or timed out. Both policies used the same decoded arrays, view order, adapter initialization and fresh optimizer state. Output hashes varied within and between policies. The reported overlap was recomputed from the raw timestamps after detecting that the original diagnostic mixed clock origins. The input handoff and other timing values used the correct clocks. This run falls below the 5% promotion threshold. [Timing and reset receipts](timing.json).

## Offline geometry

The existing CPU-only evaluator scored all 12 timed maps. Each table cell averages two native map scores. Lower directed distances are better.

| Packet | Serial accuracy / completeness | Lookahead accuracy / completeness | Lookahead / serial | Lookahead / resident TCO10 |
| --- | ---: | ---: | ---: | ---: |
| KITTI drive 0061 | 146.35 / 155.06 mm | 147.71 / 156.61 mm | 1.009 / 1.010 | 1.067 / 1.058 |
| Office seq-02 | 24.60 / 30.97 mm | 24.36 / 31.05 mm | 0.991 / 1.003 | Unavailable |
| Courtyard | 1453.44 / 1266.31 mm | 1445.91 / 1295.38 mm | 0.995 / 1.023 | Unavailable |

The largest mean increase versus the serial PackedStorage10 control was 2.3% in Courtyard completeness error. KITTI was the only scene with a matched resident TCO10 control. Versus that native control, lookahead’s mean accuracy error was 6.7% higher and its mean completeness error was 5.8% higher. Both exceeded the 5% quality cutoff. [Per-map scores](scores.json), [Matched geometry reductions](geometry.json).

The reference scorer ran with one Docker CPU and one Torch, OpenMP, MKL and OpenBLAS thread. It started at 17:37:45.604 KST and ended at 17:43:48.024 KST. It overlapped the later projection broad KITTI and Courtyard recovery runs and part of the narrow KITTI exactness check. It was paused from 17:40:45.011 to 17:43:09.507 KST, covering the full narrow KITTI clean timing container. The score timing for one Office map includes that pause. Stage 3 inference had finished before this offline scoring started.
