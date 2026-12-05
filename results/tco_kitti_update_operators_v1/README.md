# KITTI backward operator drilldown

**First target — reduce transformer checkpoint re-execution, starting with repeated linear projections.** The primary light trace on KITTI window 1, update 3, puts checkpoint recomputation at **229.6 of 450.9 ms (50.9%)** for NativeTCO and **232.9 of 463.9 ms (50.2%)** for PackedStorage. Frame and global blocks each account for approximately half of that recomputation. Start by testing a selective checkpoint policy around the projections and measure its peak memory cost against the 8,960 MiB cap. The shared signal is stronger than the case for starting with the renderer or the packed depth head. [Primary traces](../tco_kitti_update_profile_v1/traces/)

The two supplemental jobs each ran ten real Adam updates on the local RTX 3080. Kineto captured only backward of update 3, including the forward operations replayed by checkpointing. The table sums CUDA activity durations by the CPU operation that launched them and the CUDA activity name. Each activity contributes once. The native and packed captures correlated all 10,971 and 10,697 recorded activities respectively, on one CUDA stream in each case. [NativeTCO evidence](NativeTCO.json) · [PackedStorage evidence](PackedStorage.json)

| Captured GPU activity | NativeTCO self ms | PackedStorage self ms |
| --- | ---: | ---: |
| Matmuls and linear projections | 116.8 (36.1%) | 114.0 (36.8%) |
| Copies | 42.3 (13.1%) | 34.9 (11.3%) |
| Scaled dot-product attention | 39.6 (12.3%) | 37.8 (12.2%) |
| Normalization | 26.2 (8.1%) | 24.0 (7.7%) |
| Convolutions | 6.0 | 7.1 |
| Rasterization | 4.4 | 4.3 |
| Initialization | 3.0 | 3.9 |
| Other | 84.9 (26.3%) | 83.8 (27.0%) |
| **Total** | **323.3** | **309.8** |

`aten::mm` and `aten::addmm` account for 112.8 and 110.4 ms in the native and packed captures. The largest named operators in the other category are elementwise multiplication and addition. The CUDA self-time breakdown spans the entire sampled backward, so the table does not assign the 116.8 or 114.0 ms exclusively to checkpoint recomputation.

The profiler increased the observed CUDA activity span to 1,507.7 and 707.7 ms. Gaps between correlated activities accounted for 1,184.4 and 397.9 ms, while the union of their CPU CUDA-launch API intervals was 254.9 and 109.8 ms. These results describe the profiled execution. The light trace establishes the production backward scale, and these runs do not establish that CPU launch gaps dominate production.

Both jobs completed with the registered update count and the clean-control source orders. PackedStorage recorded 10 compressed depth tapes. Loss trajectories and final-array hashes differed from the clean controls. The separate primary clean/light-trace comparison on this window also showed non-bitwise outputs. The unused attention/MLP fallback counters retained later-update calls, so the report excludes those counters and uses the primary light trace for update-3 checkpoint timing. [Receipt checks](rows.json)
