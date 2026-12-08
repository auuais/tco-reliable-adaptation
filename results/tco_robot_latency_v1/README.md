# Can PackedStorage10 trade memory for faster maps?

This study used one 10 GiB RTX 3080 and three recorded five-view inputs: KITTI drive 0061, 7-Scenes Office and ETH3D Courtyard. All timed maps used ten updates, seed 7, learning rate 0.0003, supplied camera priors during adaptation and the native predicted-camera point cloud for evaluation. The GPU allocator cap was 8.75 GiB. Every stage ran locally. [Registered design](../../docs/PACKEDSTORAGE_ROBOT_LATENCY.md)

## What each clock measures

- **Startup** includes loading, configuring and placing the model. A persistent service pays this once per worker.
- **Model service** begins with the decoded input available to the worker. The original packed-resident baseline included the synchronized map audit. The timing report identifies the worker revision and the exact service boundary for each comparison.
- **Replay latency** runs from a packet's registered ready time until its map is readable on the CPU. All three recorded packets were available at the start of each streaming block, so later requests include queueing.
- **Makespan** ends when the last map is readable on the CPU. Full drain includes cleanup. Geometry scoring and writing maps to disk occur outside streaming timing. These are desktop software measurements on recorded input; sensor capture, robot response, and a deployment p95 require separate measurements.

## What GPU residency bought

| Five-view input | Resident PackedStorage10, seconds | Resident TCO10, seconds | Packed peak allocated, GiB |
| --- | ---: | ---: | ---: |
| KITTI 0061 | 10.05–10.22 | 14.44–14.96 | 6.38 |
| Office | 18.10–18.39 | Allocation failed | 7.24 |
| Courtyard | 16.12–17.08 | Allocation failed | 6.98 |

PackedStorage10 finished both timed repeats on all three inputs. On KITTI its median service interval was about 31% shorter than fully resident TCO10. The initial packed stopwatch includes a small amount of additional audit work. The fully resident native path attempted another 496 MiB in Office and 444 MiB in Courtyard when the allocator was close to the cap. Fresh packed KITTI runs took 12.41 and 13.06 s of service, plus about 24 s each to initialize. Cross-window reuse preserves the base model; each request starts again with fresh adapters, zero optimizer moments and reset scene state. The experiment does not establish bitwise repeatability of the entire reconstruction. [Stage 1 controls and per-window geometry](stage1/README.md)

The numerical result depends on the operating condition. On the same KITTI input, the ratio of the two run medians for resident PackedStorage10 versus resident TCO10 gave **8.18% higher accuracy error and 6.79% higher completeness error**. The two isolated fresh runs per arm gave **8.51% lower accuracy error and 7.03% lower completeness error** for PackedStorage10. All four medians refer to geometry scored against ground truth. The resident comparison misses both 5% error limits on this case. The difference between these small samples cannot identify its cause. Neither Office nor Courtyard supplies a fully resident TCO10 quality comparator; archived streamed-embedder measurements are reported separately.

## Can caching make one map arrive sooner?

The replay trace identified 192 recurring frozen projection operations on each development input. We locked two policies that retained 25 and 50 outputs until the current backward pass. Their ceilings of 256 and 512 MiB apply to stored projections across the whole update. Actual occupancy depends on the raster. Separately from timing, all 250 and 500 comparisons on KITTI matched an actual recomputation on the same input element for element. Neither policy skipped an Adam update.

| Two KITTI timing repeats | 256 MiB policy, change in time | 512 MiB policy, change in time |
| --- | ---: | ---: |
| Cache intercepted operations throughout the selected blocks | +22.32%, +9.66% | +24.50%, +20.44% |
| Cache intercepted only the selected projection calls | −1.66%, +1.21% | +1.66%, +3.68% |

Narrowing the interception removed most of the overhead on this input. The smaller cache's median saving was 0.22%, below the 5% advancement threshold. KITTI retained 100.59 or 201.17 MiB of projections, but the corresponding measured **increases in peak allocated memory** were 100.59 and 806.52 MiB. A budget on cached tensors does not bound the overall increase in peak memory. In the original mixed-raster queue, Office at +256 MiB hit the 210 s watchdog after it logged losses for iterations 0 and 1. These messages precede backward; they establish that the first update completed. It is recorded as a timeout. Later measurements distinguish isolated runs, conservatively skipped trials, and actual hardware failures. [Cache timings, checks and resource outcomes](stage2/README.md)

Against the final two-repeat resident TCO10 median on KITTI, the narrow +256 MiB configuration changed median accuracy / completeness error by **+5.60% / +4.83%**. The +512 MiB changes were **+5.16% / +4.91%**. Both missed the accuracy cutoff in this small sample. One repeat per policy fell within both limits. The pooled comparison matters because independent ten-update trajectories varied even when the selected projection outputs themselves matched exactly. [KITTI score pairs against the final native control](stage2/narrow-clean-kitti_geometry_final.json)

On Courtyard the broad +256 MiB policy took 15.12% and 4.83% longer than its paired unchanged workers. The first pair reached 8,375 MiB peak allocated versus 7,147 MiB unchanged, while the cache itself retained 227 MiB. Both +512 MiB attempts failed with an actual out-of-memory error. On Office the isolated broad +512 MiB case was excluded by the prospective free-memory check before adaptation. The narrow +256 MiB Office correctness check also timed out at 210 s. It intentionally recomputed the retained operations for comparison, so its timeout cannot be interpreted as a clean narrow-policy runtime. The higher narrow dose and narrow clean Office timings were not run. [Courtyard attempts](stage2/resume-courtyard.json) · [Office controls and admission decision](stage2/resume-office.json) · [Office narrow verification](stage2/narrow-proof-office.json)

## Can packet preparation overlap the current map?

| Three-map block | Serial, seconds | One packet ahead, seconds | Change in time to the last map |
| --- | ---: | ---: | ---: |
| Serial then lookahead | 45.563 | 45.960 | +0.87% |
| Lookahead then serial | 45.008 | 46.009 | +2.22% |

Host prefetch successfully overlapped processing of the next packet with adaptation. Only 0.41–0.42% of serial makespan was available from hiding that preparation. Both arms peaked at 7.24 GiB allocated and 8.30 GiB reserved, and each block completed with two allocator retries and no OOM. CPU preprocessing already starts from prepared RGB and camera packets. Compressed camera video, a raw-image sensor pipeline and simultaneous GPU reconstructions represent different workloads. [Stage 3 clocks and geometry](stage3/README.md)

Across the two repeats per replay policy, lookahead changed mean accuracy / completeness error against the serial worker by +0.93% / +1.00% on KITTI, −0.94% / +0.27% on Office and −0.52% / +2.30% on Courtyard. Against the fully resident standard TCO10 KITTI comparator, lookahead had +6.74% / +5.78% error. The scheduling change thus supplied neither the intended timing benefit nor evidence for the registered quality target. [Per-scene comparisons](stage3/geometry.json)

## Decision and next experiment

Keep plain resident PackedStorage10 as the timing reference on the 3080. Neither new policy cleared the 5% speed criterion, so the protocol did not advance a winner to held-out drives. The three development inputs and two timing repeats per policy do not establish a population-level quality or jitter bound.

For a moving camera, the next concrete opportunity is overlapping **content** across windows. For instance, windows containing frames 1–5 and 2–6 share four images. First measure the cost of the independent frozen per-image encoder under a persistent worker; that cost sets the ceiling on frame-feature reuse. If it is material, compare a four-frame feature cache with recomputing all five images. Match image preprocessing, ordering and positional encoding, reuse only features proven independent of the other views and adapter state, and recompute all cross-view and adaptation-dependent values. Measure time and errors on the same causal sliding-window replay with matched, interleaved cold/resident controls. This would be a new experiment. The current tests used three prebuilt, independent packets.
