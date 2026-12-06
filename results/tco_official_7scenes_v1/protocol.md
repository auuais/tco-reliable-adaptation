# PackedStorage on the official sparse 7-Scenes benchmark

## Inputs and comparisons

Use all 18 sequences in the [authors’ fixed frame map](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/datasets/seq-id-maps/7scenes_mv-recon_seq-id-map-kf200.json) in release order. Sixteen sequences have five views and the two Stairs sequences have three. The study contains 86 distinct input frames from seven rooms. Run the 36 ten-update deployments first and the 36 forty-update deployments second on the local RTX 3080. Use standard TCO and the established PackedStorage implementation at each horizon. Replay the same seed (42), frames, camera priors, optimizer schedule, model checkpoint and rank-4 adapter scope within each pair. Check recorded update counts and random source-view choices. Use the same packed implementation at both horizons. Both arms have an 8,960 MiB allocator cap and a 210-second occupied-time limit per primary opportunity. RunPod spend is zero.

Retain the status of every primary opportunity. A timeout supplies evidence about delivery under the time limit. A geometry comparison requires both predictions to score. After both primary horizons, allow one reversed-order local retry of both methods on each timeout-affected recording and horizon, under the same limit. Report the first pass independently. For supplemental coverage select the earliest complete, scored, same-pass pair. Keep any infrastructure failures and their repairs identifiable.

## Evaluation

The primary endpoint is the point map returned by the authors’ TCO interface, scored with the authors’ released ground-truth mask, Umeyama alignment, Open3D point-to-point ICP at 0.1 metres, and directed nearest-neighbor errors. Use accuracy from prediction to reference and completeness from reference to prediction. Convert metres to millimetres once for presentation. Document the exact depth preprocessing, camera convention and any compatibility adaptations. Report normal consistency from the same evaluator when available.

Reproduce the benchmark aggregation by taking an arithmetic mean of sequence means, giving every recording equal weight. For each update budget, report standard TCO and PackedStorage in millimetres and the percentage change in those two averages. A descriptive pass allows up to 5% worsening per endpoint. Also report per-recording errors and how often both metrics stayed within this margin. The two Stairs recordings retain their original input counts and full sequence weight. When some pairs are missing, label the matched subset explicitly. Report complete-arm figures with their own denominator and avoid attributing differences in coverage to geometry.

## Efficiency

Compare warm reconstruction time on the same GPU, excluding offline evaluation, and use the same timing boundaries for both arms. Report peak allocated GPU memory in MiB, separately from peak reserved memory. Include completed and timed-out counts per method and horizon. Summarize paired speed as geometric mean of standard time divided by packed time, and memory saving as one minus geometric mean of packed peak divided by standard peak. Keep elapsed GPU occupancy for failed attempts separate from model runtime. The comparison to the published 40-step figures is descriptive given hardware, numerical execution, and seed variation.
