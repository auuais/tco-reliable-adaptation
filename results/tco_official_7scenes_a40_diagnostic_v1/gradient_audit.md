# Signed gradients and first Adam updates on A40

The four instrumented configurations share the same recording, checkpoint and view schedule within each scene. The audit compares signed B-factor derivatives before and after native clipping, and the first B-factor Adam updates. The sealed tensor order and the post-clip gradient fingerprints were checked against the saved arrays. Update numbers below start at 1.

| Recording | Contrast | Preclip relative L2 | Postclip relative L2 | Adam delta relative L2 | Opposite B gradient signs, preclip | Frozen heads match | First different depth / camera / intrinsics | First different gradient / Adam |
|---|---|---:|---:|---:|---:|:---:|---|---|
| office/seq-07 | Projection with native tape | 0.5157% | 0.5157% | 5.9229% | 1,674 | Yes | 2 / 2 / 3 | 1 / 1 |
| office/seq-07 | Projection with source tape | 0.5362% | 0.5362% | 6.0294% | 1,723 | Yes | 2 / 2 / 2 | 1 / 1 |
| office/seq-07 | Tape with FP32 projection | 0.5221% | 0.5221% | 5.8699% | 1,628 | Yes | 2 / 2 / 2 | 1 / 1 |
| office/seq-07 | Tape with BF16 projection | 0.5134% | 0.5134% | 5.9943% | 1,703 | Yes | 2 / 2 / 3 | 1 / 1 |
| office/seq-07 | Both interventions | 0.5123% | 0.5123% | 5.9532% | 1,675 | Yes | 2 / 2 / 3 | 1 / 1 |
| stairs/seq-01 | Projection with native tape | 0.5486% | 0.5486% | 6.3938% | 1,992 | Yes | 2 / 2 / 2 | 1 / 1 |
| stairs/seq-01 | Projection with source tape | 0.5555% | 0.5555% | 6.5478% | 2,078 | Yes | 2 / 2 / 3 | 1 / 1 |
| stairs/seq-01 | Tape with FP32 projection | 0.5443% | 0.5443% | 6.5111% | 2,046 | Yes | 2 / 2 / 3 | 1 / 1 |
| stairs/seq-01 | Tape with BF16 projection | 0.5518% | 0.5518% | 6.4104% | 2,008 | Yes | 2 / 2 / 2 | 1 / 1 |
| stairs/seq-01 | Both interventions | 0.5459% | 0.5459% | 6.4547% | 2,035 | Yes | 2 / 2 / 3 | 1 / 1 |
| office/seq-06 | Both interventions | 0.5747% | 0.5711% | 6.8609% | 2,165 | Yes | 2 / 2 / 2 | 1 / 1 |

## First-update arithmetic

Across 10 instrumented cases, the largest observed count of nonzero preclip A derivatives was 0. The largest count of updated A coordinates was 0. The largest absolute B-update residual against the bias-corrected first Adam formula was 2.82e-10. The JSON records opposite B gradients near Adam’s 10⁻⁸ epsilon.

Office seq-06 was selected after the primary ten-update results as a targeted follow-up to the largest observed increase. Its instrumented contrast compares the two endpoints of the factorial.

## Repeated backward passes on one fixed native graph

The office/seq-07 replay evaluated the same three VJPs per branch. The audit checks the replay’s signed-array fingerprints and reported summary statistics. The replay receipt contains fingerprints and differences for the three repetitions.

| Branch | Operand | Distinct gradients out of three | Largest relative L2 |
|---|---|---:|---:|
| render | depth | 3 | 3.67e-07% |
| render | camera_poses | 3 | 6.25e-05% |
| render | intrinsics | 1 | 0% |
| camera only | camera_poses | 1 | 0% |
| camera only | intrinsics | 1 | 0% |

The factorial contrasts compare independently executed model trajectories. The fixed-graph replay tests renderer-path variability at one state. A paired replay of an identical signed cotangent through the native and source tapes would isolate tape arithmetic separately. [Full signed-array summaries](gradient_audit.json)
