# Adapter memory during Office, seed 117

Both workers used the same five images and ten-update target on the local GeForce RTX 3080. During the two sampled windows, NVIDIA reported **1,036.5 MiB more free memory at the median** for PackedDirect10. The original Full10 exhausted both registered 1,200-second attempts. PackedDirect10 completed all ten updates in 25.13 seconds on the supplied-camera scene timer, with zero CUDA allocation retries. The timeout leaves the Full10 completion time and the corresponding speed ratio unknown.

| Whole-adapter observation | Original Full10, attempt 1 | PackedDirect10, attempt 1 |
|---|---:|---:|
| Observations / time between first and last starts | 7 / 24.02 s | 6 / 20.02 s |
| First and last update numbers already printed | 3 → 3 | 0 → 9 |
| NVIDIA free, median [min–max], MiB | 235 [207–235] | 1,271.5 [1,173–1,554] |
| NVIDIA GPU utilization, median [min–max] | 100% [100–100] | 85.5% [8–89] |
| Windows dedicated, median, MiB | 9,827.4 | 8,790.6 |
| Windows shared, median, MiB | 371.0 | 154.2 |
| Windows total committed, median, MiB | 12,344.4 | 11,102.2 |

The sampler privately matched the RTX 3080's DXGI adapter to its Windows GPU Adapter Memory counters and queried NVIDIA-SMI on the same model. The machine ran Windows build 19045 and NVIDIA driver 610.88. The interval was four seconds. Each sequential Windows/NVIDIA query pair spanned 62–140 ms. The sampler stopped when the packed worker sealed its output. Both public receipts include UTC windows, provenance and hashes of the private timestamped observations. [Full10 receipt](g_office__seq-02_117_Full10_20261129T1835410890000.json) · [PackedDirect10 receipt](replication_office__seq-02_117_PackedDirect10_20261129T1903140850000.json)

The windows cover different portions of asynchronous execution and include all users of the adapter. A printed update locates each reading only approximately. Peak tensor allocation, the time of peak pressure and CUDA retries require worker-side instrumentation. The Windows commitment and shared-memory readings measure different quantities from physical free memory. Establishing whether paging caused the stall would require time-aligned residency or transfer events. These observations concern one room and seed.
