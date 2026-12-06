# Secondary quality sensitivity

The headline means retain every scored matched recording. For each metric and horizon, the secondary calculation removes the single largest positive absolute error increase in millimetres and recalculates the percent difference between the remaining arithmetic means.

| Updates | Metric | All matched | Recording removed | Increase, mm | Secondary comparison |
|---:|---|---:|---|---:|---:|
| 10 | Accuracy | +26.52% (18) | office/seq-06 | +66.71 | +17.55% (17) |
| 10 | Completeness | +40.63% (18) | office/seq-06 | +201.87 | +12.80% (17) |
| 40 | Accuracy | +0.93% (18) | stairs/seq-01 | +8.80 | -1.45% (17) |
| 40 | Completeness | -9.13% (18) | stairs/seq-04 | +18.73 | -13.41% (17) |

## Strict upstream controls

An absolute change of at least 5 mm and at least 20% is flagged. Differences compare strict native TCO40 with its matched retained-taps TCO40 run.

| Recording | Metric | Retained taps, mm | Strict, mm | Difference | Flagged |
|---|---|---:|---:|---:|:---:|
| office/seq-07 | Accuracy | 17.94 | 18.73 | +0.79 mm (+4.40%) | No |
| office/seq-07 | Completeness | 23.71 | 23.75 | +0.05 mm (+0.20%) | No |
| stairs/seq-01 | Accuracy | 52.26 | 40.16 | -12.09 mm (-23.14%) | Yes |
| stairs/seq-01 | Completeness | 139.77 | 70.25 | -69.52 mm (-49.74%) | Yes |
