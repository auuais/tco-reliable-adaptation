# Stage 1. RTX 3080 resident baselines

The pinned worker kept all frozen checkpoint parameters on the GPU between requests. It uses the registered local Full10 decoder path for TCO10 and adds the registered BF16 frozen projection packing, direct parameter flag restoration and source-only DPT backward storage for PackedStorage10. Both retain all 384 FP32 LoRA tensors through ten Adam updates at seed 7 and LR 0.0003. The original local fresh worker moves the frozen patch embedder to the host after token extraction. Its one fresh PackedStorage10 probe is a placement sensitivity and uses its existing scene stopwatch.

[Input and reference fingerprints](inputs.json) · [Window receipts, timers, and attempts](baseline.json) · [Registered backfill order](backfill_plan.json)

| Arm and mode | KITTI drive 0061 | Office | Courtyard |
|---|---:|---:|---:|
| PackedStorage10 fully resident | 10.224, 10.055 s | 18.102, 18.389 s | 16.122, 17.077 s |
| TCO10 fully resident | 14.955, 14.440 s | Allocator OOM | Allocator OOM |
| PackedStorage10 isolated fresh process | 12.412, 13.061 s | 20.048 s | 19.181 s |
| TCO10 isolated fresh process | 17.084, 15.519 s | | |

The first PackedStorage10 session times the synchronized CPU map and its audit together. Subsequent sessions record CPU-readable point, depth and pose output separately from audit and reset. Startup is excluded from this table. On isolated fresh KITTI, checkpoint loading, configuration and GPU placement took 23.94–24.22 s for PackedStorage10 and 22.81–23.47 s for TCO10. Model startup plus packet-to-map time was 36.68–37.05 s and 39.04–39.94 s, respectively. The first isolated containers occupied 48.47 s and 51.05 s including launch and shutdown. The second TCO10 cold map also served as a full warm-up for the immediately following timed resident map. Median KITTI service times were 10.14 s for resident PackedStorage10 and 14.70 s for resident TCO10, a 31.0% reduction with the timer difference above.

PackedStorage10's measured peak allocated / reserved GiB was 6.382 / 6.506–8.260 for resident KITTI, 7.237 / 8.279–8.299 for Office and 6.980 / 7.965–8.023 for Courtyard. The second KITTI request followed Office, and retained allocator reservations explain the higher reserved peak at the same allocated peak. The model discarded scene state, cleared RoPE and autocast caches, discarded every adapter without merging it into the frozen base, and verified the same initial adapter digest, zero initial Adam state and ten identical view permutations on both KITTI requests. Native output hashes varied across repeats, so the offline comparison measures both geometric errors.

The native Office request failed on a 496 MiB allocation with 8.40 GiB allocated at the failure site. An independent Courtyard request failed on a 444 MiB allocation with 8.20 GiB allocated. Both used the 8.75 GiB allocator cap. The archived Office and Courtyard comparators use the same five-view packets, checkpoint binding, adapter initialization, camera priors and native evaluator, with the patch embedder streamed to the host during adaptation. The archived Office errors were 28.39 mm accuracy and 33.72 mm completeness. The archived Courtyard errors were 1371.36 mm accuracy and 1272.69 mm completeness. These are placement sensitivities separate from the fully resident comparison.

## Native geometry

Both distance implementations used the same masked reference support, Umeyama similarity registration and 0.1 m rigid ICP. Their largest disagreement across 14 timed windows and one original fresh probe was under `3.4e-11 mm`. Backfill scoring used a GPU-disabled one-CPU container from 17:38 to 17:40 KST and overlapped Stage 2's recovered KITTI run. [Per-window scores](scores)

| Arm and mode | Packet | Accuracy error, mm | Completeness error, mm |
|---|---|---:|---:|
| PackedStorage10 resident | KITTI 0061 | 151.903, 147.482 | 159.103, 157.140 |
| TCO10 resident | KITTI 0061 | 134.810, 141.944 | 144.506, 151.617 |
| PackedStorage10 isolated fresh | KITTI 0061 | 141.661, 139.560 | 151.555, 149.331 |
| TCO10 isolated fresh | KITTI 0061 | 154.593, 152.797 | 162.448, 161.172 |
| PackedStorage10 resident | Office | 24.066, 24.060 | 30.814, 30.231 |
| PackedStorage10 resident | Courtyard | 1385.611, 1367.851 | 1234.412, 1238.934 |
| PackedStorage10 isolated fresh | Office | 28.627 | 33.098 |
| PackedStorage10 isolated fresh | Courtyard | 1561.317 | 1366.708 |

For KITTI, the packed-to-native mean ratios were 1.082 for accuracy error and 1.068 for completeness error in the resident observations, and 0.915 and 0.930 in the fresh observations. The resident sample exceeds the registered 1.05 threshold on both errors. The order reverses in the fresh sample.

Across the intervening Office window, the PackedStorage10 KITTI revisit shifted by 4.421 mm in accuracy and 1.963 mm in completeness. The independent cold PackedStorage10 repeats differed by 2.101 mm and 2.224 mm. The two resident PackedStorage10 means exceeded the cold means by 9.082 mm and 7.679 mm, respectively. The native resident means fell 15.318 mm and 13.748 mm below the cold means. These excursions exceed the variation of two same-seed cold repeats in most components despite identical verified initial factors and view order. They leave geometric equivalence unresolved and do not identify whether residence, warm-up or numerical sensitivity caused the differences. Office and Courtyard lack a fully resident native comparator.

## Reproduction

Run `python scripts/tco_robot_stage1.py` with the session name, arm, mode and ordered five-view packets in the sealed backfill plan. The first window is excluded as warm-up in resident sessions. The mixed fresh-then-resident session measures both the first cold map and the immediate resident map. Score with `python scripts/tco_robot_stage1_score.py` and join receipts with `python scripts/tco_robot_stage1_summary.py`.

The backfill worker's recorded SHA-256 is `36bad82862ac8b98326a4eda695701f64a74cf7d4f77df718061fc2e765d89cb`. The Git checkout's LF-normalized worker hash is `61c3c007ac5c5997c8e0b988574efc0cdfe88d0597f51c84e8c0a9505ee43c94`. Git normalized one CRLF line break.
