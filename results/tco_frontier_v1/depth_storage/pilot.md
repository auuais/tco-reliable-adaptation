# Five-view pilot on Courtyard and Office

Packing the frozen transformer projections and keeping one source view’s depth-head activations cleared the registered pilot. With ten optimizer updates in both arms, the combination lowered the equal-room mean accuracy-error ratio by 5.27% and the completeness-error ratio by 7.08% relative to ordinary TCO10 with the same supplied-camera readout. It saved 22.02% of peak allocated GPU memory. These measurements cover two exposed rooms and one seed. The next registered screen adds Fire, Chess and Electro.

| Room and method | Accuracy error (mm) | Completeness error (mm) | Scene time (s) | Peak allocated (MiB) | Allocator retries |
|---|---:|---:|---:|---:|---:|
| Courtyard, ordinary TCO10 | 408.79 | 339.86 | 30.98 | 7,681.41 | 0 |
| Courtyard, source storage | 523.63 | 453.02 | 25.81 | 7,138.93 | 0 |
| Courtyard, packing plus source storage | 375.33 | 286.73 | 21.62 | 5,986.09 | 0 |
| Office, ordinary TCO10 | 22.14 | 24.63 | 188.09 | 8,009.66 | 2 |
| Office, source storage | 24.78 | 25.42 | 27.39 | 7,402.11 | 0 |
| Office, packing plus source storage | 21.62 | 24.99 | 23.30 | 6,249.26 | 0 |

Both geometry errors are distances to or from the registered ground-truth surface. Lower is better. Each comparison pairs the same five input images, seed 17, all 384 trainable LoRA tensors and ten completed Adam updates. All forty observed depth-gradient supports matched their renderer source exactly. Each of the four candidate runs finished without an allocator retry. Rerunning the surface scorer in a separate CPU process reproduced all four cases to within $1.44\times10^{-11}$ mm.

**What the combined intervention bought.** Compared with packed projections alone, source storage reduced the full-model peak by another 542.47 MiB on Courtyard and 607.55 MiB on Office. The retry-free times were 21.62 s versus 21.73 s on Courtyard and 23.30 s versus 23.92 s on Office. The incremental evidence favors the storage benefit. Against ordinary TCO10 on Courtyard, the combined method ran 1.43× faster. The ordinary Office run encountered two allocation retries, so its elapsed-time ratio of 8.07× also reflects memory pressure.

**Why only the combined arm advances.** Plain source storage saved 7.32% of the whole-model peak on average, but increased both supplied-camera errors, by 20.00% and 18.26%. Relative to ordinary native-camera outputs, its four per-room changes were within ±1.34%. Camera choice changes how a depth prediction places points into the common scene. The pilot cannot assign the difference to a particular numerical operation. Native-batch replay qualified the local signed gradients, and the end-to-end test measured the full adaptation trajectory and geometry readout. The two results address different questions.

The advances and closures follow the original gate using equally weighted room error ratios. The two additional registered seeds would measure repeatability on the same five rooms. Independent generalization requires the separately sealed ARKitScenes and Hypersim cohorts. RunPod spending was $0. [Signed pilot decision](pilot_decision.json) · [Per-case resources and source masks](pilot_resource_receipts.json) · [Release-time score rows](https://github.com/auuais/tco-reliable-adaptation/blob/02fe3bd/results/tco_frontier_v1/depth_storage/gpu_rows.json) · [Gradient qualification](qualification.md)
