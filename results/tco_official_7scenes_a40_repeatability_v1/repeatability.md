# Same-seed repeatability on three A40 recordings

This follow-up uses three selected recordings. Office seq-06 was selected after the full 10-update benchmark showed the largest absolute increases there. Each pair uses ten updates, seed 42 and the same input packet, adapter initialization and sampled views. Replication 0 is the original benchmark, replication 1 is the exact-arm diagnostic repeat, and replications 2–3 are the supplementary pairs. These small samples describe observed variability and do not estimate population uncertainty.

| Recording | Replication | TCO accuracy, mm | Packed accuracy, mm | Packed minus TCO | TCO completeness, mm | Packed completeness, mm | Packed minus TCO |
|---|---:|---:|---:|---:|---:|---:|---:|
| office/seq-07 | 0 | 21.31 | 48.26 | +26.96 | 27.41 | 41.37 | +13.97 |
| office/seq-07 | 1 | 167.43 | 183.67 | +16.24 | 201.25 | 205.76 | +4.52 |
| office/seq-07 | 2 | 183.67 | 81.37 | -102.30 | 211.82 | 106.52 | -105.30 |
| office/seq-07 | 3 | 27.03 | 179.82 | +152.79 | 28.70 | 208.34 | +179.64 |
| stairs/seq-01 | 0 | 45.10 | 99.78 | +54.68 | 72.03 | 136.02 | +63.99 |
| stairs/seq-01 | 1 | 105.04 | 75.05 | -29.99 | 110.26 | 87.07 | -23.19 |
| stairs/seq-01 | 2 | 106.19 | 57.29 | -48.90 | 99.86 | 80.65 | -19.21 |
| stairs/seq-01 | 3 | 68.05 | 63.55 | -4.49 | 73.30 | 80.41 | +7.11 |
| office/seq-06 | 0 | 108.63 | 175.34 | +66.71 | 138.24 | 340.11 | +201.87 |
| office/seq-06 | 1 | 67.06 | 55.16 | -11.90 | 73.61 | 72.62 | -0.99 |
| office/seq-06 | 2 | 131.50 | 72.26 | -59.24 | 216.17 | 103.50 | -112.67 |
| office/seq-06 | 3 | 155.82 | 195.62 | +39.80 | 220.26 | 919.61 | +699.35 |

## Observed ranges and directions

| Recording | Error | TCO range, mm | Packed range, mm | Paired delta range, mm | Packed higher / lower / tie | Scored pairs |
|---|---|---:|---:|---:|---:|---:|
| office/seq-07 | Accuracy | 21.31–183.67 | 48.26–183.67 | -102.30–152.79 | 3 / 1 / 0 | 4 |
| office/seq-07 | Completeness | 27.41–211.82 | 41.37–208.34 | -105.30–179.64 | 3 / 1 / 0 | 4 |
| stairs/seq-01 | Accuracy | 45.10–106.19 | 57.29–99.78 | -48.90–54.68 | 1 / 3 / 0 | 4 |
| stairs/seq-01 | Completeness | 72.03–110.26 | 80.41–136.02 | -23.19–63.99 | 2 / 2 / 0 | 4 |
| office/seq-06 | Accuracy | 67.06–155.82 | 55.16–195.62 | -59.24–66.71 | 2 / 2 / 0 | 4 |
| office/seq-06 | Completeness | 73.61–220.26 | 72.62–919.61 | -112.67–699.35 | 2 / 2 / 0 | 4 |

## Separate strict upstream TCO10 reference runs

| Recording | Status | Accuracy, mm | Completeness, mm |
|---|---|---:|---:|
| office/seq-07 | completed | 20.23 | 25.45 |
| stairs/seq-01 | completed | 57.31 | 83.82 |
| office/seq-06 | completed | 66.48 | 103.92 |
