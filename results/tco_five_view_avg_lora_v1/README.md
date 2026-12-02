# Final-state LoRA averaging on four fresh sites

This pilot compares PackedStorage10 with the same worker configuration using the mean effective LoRA products from updates 6–10 for final readout. Both arms ran ten Adam updates at learning rate 0.0003 on the same five RGB views and camera priors. Reference geometry was scored after model escrow. Accuracy and completeness are directed surface distances, where lower is better.

**Pilot gate met.** 32/32 attempts scored on the local RTX 3080. The gate requires full delivery, at least 1% lower on each native endpoint, at most 1% higher on each supplied endpoint, and adherence to the registered limits.

| Endpoint | Sites | Packed mm | Average mm | Difference mm | Change % | One-sided 95% upper % | Favorable | Beyond ±5% (better/worse) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native accuracy_mm | 4 | 40.593 | 39.118 | -1.475 | -2.537 | 0.980 | 3 | 1/0 |
| native completeness_mm | 4 | 51.759 | 50.352 | -1.408 | -1.469 | 1.638 | 3 | 1/0 |
| supplied accuracy_mm | 4 | 41.185 | 40.095 | -1.090 | -1.663 | 1.198 | 2 | 0/0 |
| supplied completeness_mm | 4 | 51.285 | 50.257 | -1.029 | -1.210 | 1.307 | 3 | 0/0 |

The exploratory bounds use a Student-t approximation conditional on independent, approximately normal site effects. The four sites were identifier-selected. The two seeds and two repeats are averaged within each site and do not increase the site count.

## Site and dataset effects

| Site or dataset | Native accuracy % | Native completeness % | Supplied accuracy % | Supplied completeness % |
| --- | ---: | ---: | ---: | ---: |
| arkit/382851/41254432 | -5.783 | -5.303 | -4.842 | -4.151 |
| hypersim/ai_014_006/cam_00 | -0.047 | -0.156 | 0.072 | -1.196 |
| arkit/382854/41254400 | -4.369 | 0.604 | -2.278 | 0.885 |
| hypersim/ai_018_001/cam_00 | 0.052 | -1.023 | 0.397 | -0.379 |
| arkitscenes | -5.076 | -2.349 | -3.560 | -1.633 |
| hypersim | 0.002 | -0.589 | 0.234 | -0.788 |

## Repeat variability

Within-seed gaps compare the two fresh processes on the same input and seed. Between-seed gaps compare the two seed means. Percentage gaps divide the absolute gap by the pair mean.

| Endpoint | Packed within % | Average within % | Packed between seeds % | Average between seeds % |
| --- | ---: | ---: | ---: | ---: |
| native accuracy_mm | 3.419 | 3.200 | 1.654 | 1.868 |
| native completeness_mm | 3.956 | 2.953 | 1.108 | 1.694 |
| supplied accuracy_mm | 2.284 | 2.208 | 1.756 | 2.840 |
| supplied completeness_mm | 2.673 | 2.364 | 1.141 | 3.043 |

## Resources and delivery

| Metric | Packed median / max | Average median / max | Matched median difference | Matched median change % | Matched n |
| --- | ---: | ---: | ---: | ---: | ---: |
| Warm native (s) | 23.124 / 23.774 | 23.338 / 23.990 | 0.221 | 0.951 | 16 |
| Warm supplied (s) | 23.144 / 23.792 | 23.356 / 24.008 | 0.230 | 0.989 | 16 |
| Cold process (s) | 43.990 / 45.701 | 44.107 / 45.134 | 0.134 | 0.305 | 16 |
| Occupied (s) | 58.765 / 60.266 | 58.359 / 59.422 | -0.016 | -0.027 | 16 |
| Peak live native (MiB) | 6249.264 / 6249.264 | 6309.264 / 6309.264 | 60.000 | 0.960 | 16 |
| Peak live supplied (MiB) | 6249.264 / 6249.264 | 6309.264 / 6309.264 | 60.000 | 0.960 | 16 |
| Peak reserved native (MiB) | 7358.000 / 7418.000 | 7416.000 / 7476.000 | 58.000 | 0.788 | 16 |
| Peak reserved supplied (MiB) | 7358.000 / 7418.000 | 7416.000 / 7476.000 | 58.000 | 0.788 | 16 |
| Allocation retries | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 | — | 16 |
| CUDA OOM events | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 | — | 16 |

- Control attempts (16 scheduled) — completed 16.

- Average attempts (16 scheduled) — completed 16.

[Protocol](protocol.md) · [Fresh input receipt](fresh_packets.json) · [Per-case CSV](per_case.csv) · [Raw gaps and reduction](summary.json) · [Scored rows](rows.json) · [Prediction and terminal receipt hashes](model_predictions.json)
