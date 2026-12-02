# Step-8 readout holdout

30/30 quality heads scored from up to 10 shared optimizer trajectories. 30/30 standalone runs completed. Lower directed distances are better. The four fresh sites receive equal weight, and Office is reported separately.

The first standalone step-8 invocation under the original registration ended in a receipt-bookkeeping error after training. No scores were opened. The original receipt and registration were retained, and the full 40-run panel was registered again with the same inputs, seeds, order and limits before running the corrected worker. Counts below refer to that corrected registration.

- **step8/final10** changed native accuracy by +3.18% and completeness by +2.95%. It met both of the +5% ceilings.
- **effective_mean/final10** changed native accuracy by +3.85% and completeness by +3.81%. It met both of the +5% ceilings.
- **effective_mean/step8** changed native accuracy by +0.64% and completeness by +0.83%. It met both of the +5% ceilings.

The evaluator fits a per-readout Umeyama similarity transform on fixed masked correspondences, then applies point-to-point rigid ICP with a 0.1 m correspondence limit. The distances describe aligned surface geometry. Supplied cameras are a secondary diagnostic.

| Readout and endpoint | Site | Step 8 mm | Mean 6–10 mm | PackedStorage10 mm | Step 8 vs 10 % | Mean vs 10 % | Mean vs 8 % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native accuracy_mm | arkit__382857__41254246 | 23.612 | 24.010 | 22.569 | 4.61 | 6.37 | 1.68 |
| native accuracy_mm | arkit__382858__41254382 | 24.938 | 25.312 | 23.793 | 4.87 | 6.39 | 1.46 |
| native accuracy_mm | arkit__384651__41142278 | 5.867 | 5.871 | 5.786 | 1.41 | 1.47 | 0.06 |
| native accuracy_mm | arkit__421337__42444946 | 0.958 | 0.952 | 0.941 | 1.82 | 1.17 | -0.64 |
| native accuracy_mm | Fresh mean (4/4) | 13.844 | 14.036 | 13.272 | 3.18 | 3.85 | 0.64 |
| native accuracy_mm | Office (office__seq-02) | 28.388 | 27.848 | 26.352 | 7.58 | 5.60 | -1.83 |
| native completeness_mm | arkit__382857__41254246 | 48.672 | 49.379 | 45.260 | 7.52 | 9.07 | 1.44 |
| native completeness_mm | arkit__382858__41254382 | 39.478 | 39.995 | 38.005 | 3.90 | 5.23 | 1.29 |
| native completeness_mm | arkit__384651__41142278 | 8.456 | 8.443 | 8.437 | 0.23 | 0.08 | -0.15 |
| native completeness_mm | arkit__421337__42444946 | 5.367 | 5.406 | 5.359 | 0.14 | 0.87 | 0.74 |
| native completeness_mm | Fresh mean (4/4) | 25.493 | 25.806 | 24.265 | 2.95 | 3.81 | 0.83 |
| native completeness_mm | Office (office__seq-02) | 35.231 | 34.566 | 31.930 | 10.33 | 8.25 | -1.88 |
| supplied accuracy_mm | arkit__382857__41254246 | 23.946 | 24.646 | 24.047 | -0.38 | 2.50 | 2.90 |
| supplied accuracy_mm | arkit__382858__41254382 | 24.914 | 25.166 | 24.453 | 1.83 | 2.87 | 1.02 |
| supplied accuracy_mm | arkit__384651__41142278 | 5.979 | 5.950 | 5.810 | 2.91 | 2.42 | -0.47 |
| supplied accuracy_mm | arkit__421337__42444946 | 0.946 | 0.948 | 0.951 | -0.55 | -0.36 | 0.19 |
| supplied accuracy_mm | Fresh mean (4/4) | 13.946 | 14.178 | 13.815 | 0.95 | 1.86 | 0.91 |
| supplied accuracy_mm | Office (office__seq-02) | 27.816 | 26.986 | 24.198 | 15.00 | 11.73 | -2.86 |
| supplied completeness_mm | arkit__382857__41254246 | 46.151 | 47.968 | 43.718 | 5.56 | 9.69 | 3.92 |
| supplied completeness_mm | arkit__382858__41254382 | 37.161 | 37.422 | 37.111 | 0.10 | 0.80 | 0.70 |
| supplied completeness_mm | arkit__384651__41142278 | 8.400 | 8.345 | 8.310 | 1.12 | 0.44 | -0.66 |
| supplied completeness_mm | arkit__421337__42444946 | 5.111 | 5.095 | 5.084 | 0.53 | 0.23 | -0.30 |
| supplied completeness_mm | Fresh mean (4/4) | 24.206 | 24.707 | 23.556 | 1.83 | 2.79 | 0.91 |
| supplied completeness_mm | Office (office__seq-02) | 27.177 | 26.663 | 24.545 | 10.75 | 8.68 | -1.88 |

## Paired fresh-site effects

Deltas average seed-level pairs, then sites. The ceiling is evaluated separately for each endpoint. Positive deltas indicate worsening. Site counts describe heterogeneity within the panel.

| Endpoint | Contrast | Δ mm | Δ % | Favorable | Sites > +5% | Sites < −5% | Leave-one-site-out % | +5% ceiling |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| native accuracy_mm | step8/final10 | 0.572 | 3.18 | 0 | 0 | 0 | 2.61 to 3.77 | Pass |
| native accuracy_mm | effective_mean/final10 | 0.764 | 3.85 | 0 | 2 | 0 | 3.00 to 4.74 | Pass |
| native accuracy_mm | effective_mean/step8 | 0.193 | 0.64 | 1 | 0 | 0 | 0.29 to 1.07 | Pass |
| native completeness_mm | step8/final10 | 1.228 | 2.95 | 0 | 1 | 0 | 1.42 to 3.88 | Pass |
| native completeness_mm | effective_mean/final10 | 1.541 | 3.81 | 0 | 2 | 0 | 2.06 to 5.06 | Pass |
| native completeness_mm | effective_mean/step8 | 0.313 | 0.83 | 1 | 0 | 0 | 0.63 to 1.16 | Pass |
| supplied accuracy_mm | step8/final10 | 0.131 | 0.95 | 2 | 0 | 0 | 0.30 to 1.45 | Pass |
| supplied accuracy_mm | effective_mean/final10 | 0.362 | 1.86 | 1 | 0 | 0 | 1.52 to 2.60 | Pass |
| supplied accuracy_mm | effective_mean/step8 | 0.231 | 0.91 | 1 | 0 | 0 | 0.25 to 1.37 | Pass |
| supplied completeness_mm | step8/final10 | 0.650 | 1.83 | 0 | 1 | 0 | 0.58 to 2.40 | Pass |
| supplied completeness_mm | effective_mean/final10 | 1.152 | 2.79 | 0 | 1 | 0 | 0.49 to 3.64 | Pass |
| supplied completeness_mm | effective_mean/step8 | 0.502 | 0.91 | 2 | 0 | 0 | -0.09 to 1.44 | Pass |

## Seed sensitivity

Mean absolute seed-to-seed gap within a site, divided by the corresponding two-seed mean for the percentage. These runs do not estimate within-seed rerun variation.

| Endpoint | Cohort | Step 8 mm (%) | Mean 6–10 mm (%) | PackedStorage10 mm (%) |
| --- | --- | ---: | ---: | ---: |
| native accuracy_mm | Fresh | 0.737 (3.31%) | 0.928 (3.94%) | 0.819 (3.88%) |
| native accuracy_mm | Office | 7.296 (25.70%) | 6.870 (24.67%) | 6.178 (23.44%) |
| native completeness_mm | Fresh | 1.086 (3.15%) | 1.393 (3.33%) | 0.870 (2.43%) |
| native completeness_mm | Office | 6.752 (19.16%) | 6.590 (19.06%) | 6.074 (19.02%) |
| supplied accuracy_mm | Fresh | 0.986 (4.18%) | 1.084 (4.42%) | 1.003 (4.42%) |
| supplied accuracy_mm | Office | 7.089 (25.49%) | 6.326 (23.44%) | 6.339 (26.20%) |
| supplied completeness_mm | Fresh | 1.742 (4.44%) | 1.873 (4.42%) | 1.369 (3.91%) |
| supplied completeness_mm | Office | 4.025 (14.81%) | 3.831 (14.37%) | 3.824 (15.58%) |

## Standalone local RTX 3080 resources

Occupied wall time covers process setup, both readouts, output I/O and teardown. Native and supplied diagnostic timings and peaks are reported separately where captured. The 8.75 GiB limit uses peak live allocator bytes.

| Metric | Step 8 median / max (n) | Mean 6–10 median / max (n) | PackedStorage10 median / max (n) | Step 8 vs 10 median Δ (%) | Mean vs 10 median Δ (%) | Mean vs 8 median Δ (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Occupied seconds | 52.601 / 53.109 (10) | 55.079 / 56.766 (10) | 55.906 / 56.578 (10) | -3.305 (-5.87%; n=10) | -0.789 (-1.41%; n=10) | 2.719 (5.17%; n=10) |
| Cold process seconds | 38.600 / 39.371 (10) | 41.853 / 42.786 (10) | 41.578 / 42.103 (10) | -3.096 (-7.45%; n=10) | 0.025 (0.06%; n=10) | 3.091 (7.95%; n=10) |
| Warm native seconds | 18.520 / 19.011 (10) | 21.888 / 22.473 (10) | 21.436 / 22.069 (10) | -2.957 (-13.80%; n=10) | 0.266 (1.23%; n=10) | 3.152 (17.00%; n=10) |
| Peak live GiB | 6.103 / 6.103 (10) | 6.161 / 6.161 (10) | 6.103 / 6.103 (10) | -0.000 (-0.00%; n=10) | 0.059 (0.96%; n=10) | 0.059 (0.96%; n=10) |
| Peak reserved GiB | 7.146 / 7.225 (10) | 7.233 / 7.303 (10) | 7.176 / 7.244 (10) | 0.000 (0.00%; n=10) | 0.059 (0.81%; n=10) | 0.059 (0.82%; n=10) |
| Supplied diagnostic seconds | 18.537 / 19.029 (10) | 21.907 / 22.492 (10) | 21.454 / 22.087 (10) | -2.958 (-13.79%; n=10) | 0.266 (1.24%; n=10) | 3.153 (16.99%; n=10) |
| Supplied diagnostic live GiB | 6.103 / 6.103 (10) | 6.161 / 6.161 (10) | 6.103 / 6.103 (10) | -0.000 (-0.00%; n=10) | 0.059 (0.96%; n=10) | 0.059 (0.96%; n=10) |
| Supplied diagnostic reserved GiB | 7.146 / 7.225 (10) | 7.233 / 7.303 (10) | 7.176 / 7.244 (10) | 0.000 (0.00%; n=10) | 0.059 (0.81%; n=10) | 0.059 (0.82%; n=10) |
| Allocation retries | 0.000 / 0.000 (10) | 0.000 / 0.000 (10) | 0.000 / 0.000 (10) | 0.000 (—%; n=10) | 0.000 (—%; n=10) | 0.000 (—%; n=10) |
| CUDA OOM events | 0.000 / 0.000 (10) | 0.000 / 0.000 (10) | 0.000 / 0.000 (10) | 0.000 (—%; n=10) | 0.000 (—%; n=10) | 0.000 (—%; n=10) |

- step8 met both the 210 s and 8.75 GiB limits in 10/10 scheduled runs.
- effective_mean met both the 210 s and 8.75 GiB limits in 10/10 scheduled runs.
- final10 met both the 210 s and 8.75 GiB limits in 10/10 scheduled runs.

| Standalone method | First | Second | Third |
| --- | ---: | ---: | ---: |
| step8 | 4 | 3 | 3 |
| effective_mean | 3 | 3 | 4 |
| final10 | 3 | 4 | 3 |

The four fresh sites and two fixed seeds support a descriptive comparison. Office is a historical challenge case and contributes no weight to the fresh-site means. The CSVs include seed-level distances and all standalone terminal rows.
