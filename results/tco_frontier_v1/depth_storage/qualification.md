# Keeping only the depth activations an update needs

TCO renders a training image from one source view in each update. In two recorded five-view Office updates, only that view received a nonzero gradient from the depth and confidence outputs. The camera head and the multi-view transformer still contributed gradients. We tested whether we could spend less memory on the depth head while preserving those updates.

For a frozen per-view depth head, write its five outputs as $y_v=h(x_v)$ and the upstream derivatives as $g_v=\partial L/\partial y_v$. The derivative reaching input view $v$ is $J_h(x_v)^Tg_v$. When $g_v=0$, the result is zero regardless of the activations the head computed for that view. Cross-view interactions upstream of the depth head still receive and propagate the derivative from the selected source.

The implementation keeps all five images in each native kernel. It saves the large intermediate values for the expected source and restores their original shape and strides during backward. It forecasts the source using a private copy of the random generator. It checks the actual depth and confidence gradients before using any compressed saves. A different source or multiple supported views triggers ordinary dense recomputation. Parameters, input tokens, image tensors and storage aliases stay on their ordinary paths.

## Replay on the RTX 3080

| Recorded case | Largest relative error across four signed tap gradients | End-of-forward memory saved | Isolated peak memory saved |
|---|---:|---:|---:|
| Office update 1, correct source | 0% | 860.34 MiB | 607.55 MiB |
| Office update 2, correct source | 0.03961% | 860.34 MiB | 607.55 MiB |
| Office update 1, wrong source | 0.08417% | 860.34 MiB | −7.75 MiB |
| Office update 1, two supported views | 0.07669% | 860.34 MiB | −7.75 MiB |

The five forward depth and confidence maps matched the captured original values bitwise in every case. The second actual update had a minimum tap-gradient cosine of 0.99999992. As an indication of ordinary GPU variation, running the unmodified head twice on that update gave a largest relative difference of 0.02885%. A zero-gradient control returned bitwise zero. All cases passed the previously registered 2% relative L2 and 0.999 cosine limits. The replay provided the source identity from the captured update. The live forecast must still prove itself in end-to-end deployment.

The head saved 49 tensors using 34 distinct packed layouts. The selected source slices occupied 216.05 MiB in each update, against 1,080.27 MiB of eligible full-view storage per update. These storage counters and the measured allocator peaks answer different questions. The end-to-end pilot measures the whole TCO process, because its largest allocation can occur outside the depth head. The replay timing includes startup and fixed execution order and cannot establish deployment speed.

The clean pilot runs all ten updates and all 384 adapter tensors on Office and Courtyard. It measures the source forecast against the renderer schedule, records compressed and fallback calls, and compares ground-truth surface errors and whole-model time and memory against ordinary TCO10. The second arm also packs frozen transformer projections. The study measures its incremental effect against the packed-projection-only baseline. It uses the local RTX 3080 with an 8.75 GiB process cap and zero rental spending.

[Preregistered protocol](../../../manifests/tco_frontier_depth_storage_v1.json) · [CPU qualification](cpu_qualification.json) · [Signed GPU replay](gpu_qualification.json)

## Where the research contribution could lie

Earlier work already compressed saved activations through mixed-precision quantization, pruned backward computation by selecting trainable sub-tensors, and discarded inputs that differentiation through frozen affine parameters did not require. Our test asks a narrower question about geometric adaptation. Can the support of the renderer's actual loss gradient identify exactly which views' intermediate depth values must survive, while preserving the five-view numerical behavior and the complete optimizer update? Existing tools also support selecting which operations to recompute. A dense depth-head checkpoint under the same budget would be an informative additional comparator if the measured whole-model savings survive the pilot. [ActNN, ICML 2021](https://proceedings.mlr.press/v139/chen21z.html) · [On-Device Training Under 256KB Memory, NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/90c56c77c6df45fc8e556a096b7a2b2e-Abstract-Conference.html) · [Selective differentiation, CVPR Workshops 2024](https://openaccess.thecvf.com/content/CVPR2024W/ELVM/papers/Bhatia_Lowering_PyTorchs_Memory_Consumption_for_Selective_Differentiation_CVPRW_2024_paper.pdf) · [PyTorch activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
