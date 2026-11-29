# Five-view local fixed-camera comparison

The exposed selection rule chose **None**. At least one completed output was recorded for 64/64 clean or mechanism jobs.

Ratios give equal weight to each room after pairing the seed medians. Lower errors are better. Parentheses give the one-sided 95% upper bound on the error change.

| Cohort | Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) |
| --- | --- | --- | ---: | ---: | ---: |
| development | Cache10/supplied | Full10/native | 3/3 | +1.12% (+4.55%) | -5.75% (-0.43%) |
| development | Cache10/supplied | Full10/supplied | 3/3 | -0.15% (+4.29%) | -3.00% (+4.96%) |
| development | Cache10/supplied | ZERO/supplied | 3/3 | -12.97% (+0.05%) | -10.14% (+3.40%) |
| development | Cache10/supplied | Full5/native | 3/3 | -4.80% (-0.54%) | -12.10% (-8.36%) |
| stress | Cache10/supplied | Full10/native | 2/2 | -42.71% (+4.63%) | -48.96% (-10.62%) |
| stress | Cache10/supplied | Full10/supplied | 2/2 | -5.34% (+20.62%) | -6.84% (+25.35%) |
| stress | Cache10/supplied | ZERO/supplied | 2/2 | -16.99% (+2.91%) | -10.97% (+3.99%) |
| stress | Cache10/supplied | Full5/native | 2/2 | -32.11% (+14.22%) | -41.36% (-2.34%) |
| office | Cache10/supplied | Full10/native | 1/1 | -7.29% (+14.22%) | -19.68% (-2.86%) |
| office | Cache10/supplied | Full10/supplied | 1/1 | +8.08% (+33.16%) | -1.18% (+25.35%) |
| development | Fixed10/supplied | Full10/native | 3/3 | +60.83% (+96.29%) | +25.99% (+42.03%) |
| development | Fixed10/supplied | Full10/supplied | 3/3 | +59.02% (+92.41%) | +29.83% (+51.90%) |
| development | Fixed10/supplied | ZERO/supplied | 3/3 | +41.43% (+87.54%) | +19.29% (+42.41%) |
| development | Fixed10/supplied | Full5/native | 3/3 | +48.93% (+84.99%) | +13.87% (+29.71%) |
| development | Fixed10/supplied | Cache10/supplied | 3/3 | +60.30% (+98.50%) | +35.28% (+59.81%) |
| stress | Fixed10/supplied | Full10/native | 2/2 | -42.34% (+0.86%) | -51.52% (-18.08%) |
| stress | Fixed10/supplied | Full10/supplied | 2/2 | -5.78% (+15.68%) | -12.41% (+5.36%) |
| stress | Fixed10/supplied | ZERO/supplied | 2/2 | -17.98% (-4.25%) | -16.58% (-9.09%) |
| stress | Fixed10/supplied | Full5/native | 2/2 | -39.89% (+0.92%) | -50.80% (-17.91%) |
| stress | Fixed10/supplied | Cache10/supplied | 2/2 | -0.79% (+3.79%) | -6.10% (-1.75%) |
| office | Fixed10/supplied | Full10/native | 1/1 | -5.88% (+0.93%) | -23.07% (-17.80%) |
| office | Fixed10/supplied | Full10/supplied | 1/1 | +9.72% (+17.66%) | -5.35% (+5.36%) |

| Candidate | Window | Candidate accuracy / completeness, mm | Ordinary native, mm | Ordinary supplied, mm | Candidate / ordinary native time, s | Candidate / ordinary native peak live, MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cache10/supplied | 7scenes/chess/seq-03 | 17.932 / 22.369 | 16.848 / 21.688 | 16.848 / 21.013 | 19.416 / 127.334 | 6119.350 / 8009.659 |
| Cache10/supplied | 7scenes/fire/seq-03 | 15.157 / 16.487 | 15.533 / 18.246 | 15.576 / 16.907 | 19.264 / 98.453 | 6119.350 / 8009.659 |
| Cache10/supplied | 7scenes/heads/seq-01 | 12.329 / 11.636 | 12.410 / 13.035 | 12.867 / 13.370 | 19.347 / 27.391 | 6119.350 / 8009.659 |
| Cache10/supplied | 7scenes/office/seq-02 | 26.321 / 27.081 | 28.390 / 33.718 | 24.353 / 27.404 | 18.955 / 64.901 | 6119.350 / 8009.659 |
| Cache10/supplied | eth3d/courtyard | 332.474 / 298.164 | 1519.847 / 1370.349 | 409.269 / 340.747 | 18.759 / 25.334 | 5865.630 / 7681.407 |
| Fixed10/supplied | 7scenes/chess/seq-03 | 21.866 / 22.503 | 16.848 / 21.688 | 16.848 / 21.013 | 19.209 / 127.334 | 4562.918 / 8009.659 |
| Fixed10/supplied | 7scenes/fire/seq-03 | 33.683 / 26.364 | 15.533 / 18.246 | 15.576 / 16.907 | 18.812 / 98.453 | 4562.918 / 8009.659 |
| Fixed10/supplied | 7scenes/heads/seq-01 | 16.858 / 16.911 | 12.410 / 13.035 | 12.867 / 13.370 | 18.921 / 27.391 | 4562.918 / 8009.659 |
| Fixed10/supplied | 7scenes/office/seq-02 | 26.720 / 25.939 | 28.390 / 33.718 | 24.353 / 27.404 | 18.323 / 64.901 | 4562.918 / 8009.659 |
| Fixed10/supplied | eth3d/courtyard | 322.196 / 274.373 | 1519.847 / 1370.349 | 409.269 / 340.747 | 16.832 / 25.334 | 4309.198 / 7681.407 |

| Candidate | Cohort | Time speedup | Peak live saving | Exposed point gates |
| --- | --- | ---: | ---: | --- |
| Cache10/supplied | development | 2.84× | 23.60% | did not pass |
| Cache10/supplied | stress | 1.94× | 23.62% | pass |
| Cache10/supplied | office | 3.42× | 23.60% | did not pass |
| Fixed10/supplied | development | 2.90× | 43.03% | did not pass |
| Fixed10/supplied | stress | 2.11× | 43.47% | pass |
| Fixed10/supplied | office | 3.54× | 43.03% | did not pass |

See the machine-readable results for the two-by-two depth–camera contrasts, matched first-seed time control, absolute differences, recorded failures, confidence bounds and individual-room sensitivity.
