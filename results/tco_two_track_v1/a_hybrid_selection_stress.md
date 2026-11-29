# Hybrid stress selection

Status — complete.

The registered rooms are office/seq-02, courtyard. The paired seeds are 7, 77, 777.

The stress design evaluates the selected hybrid against Full10 and Cache10 on Office and Courtyard. The other hybrid has no registered stress slots.

Accuracy measures prediction-to-reference distance. Completeness measures reference-to-prediction distance. Positive error changes are worse. An error pair always gives accuracy first. Each arm's room estimate is its median across three seeds. The aggregate equally weights within-room ratios. A room with any missing seed pair is excluded from the estimate and prevents a selection pass.

Selection requires accuracy error at most +1%, completeness error at most +3% and strictly shorter time than Full10. The reported ranges give the exact 5th and 95th percentiles from descriptive resampling of rooms and paired seeds. Development and stress use previously evaluated rooms.

## Narrow versus Full10

6 of 6 seed pairs and 2 of 2 rooms are complete.

| Room | Candidate errors (mm) | Reference errors (mm) | Change (mm) | Error change (%) | Candidate / reference time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| office/seq-02 | 34.201 / 41.033 | 28.120 / 34.219 | +6.081 / +6.814 | +21.63% / +19.91% | 17.85 / 24.75 |
| courtyard | 1549.097 / 1381.141 | 1543.024 / 1387.120 | +6.073 / -5.979 | +0.39% / -0.43% | 18.10 / 24.65 |

office/seq-02 used 736,931 evaluable points. Seed-only bounds were +14.16% to +40.56% for accuracy and +18.92% to +30.45% for completeness. Signed distance from the room's +1% / +3% limits was +5.800 / +5.788 mm (positive exceeds the limit).

courtyard used 77,863 evaluable points. Seed-only bounds were -6.83% to +3.46% for accuracy and -5.31% to +9.15% for completeness. Signed distance from the room's +1% / +3% limits was -9.357 / -47.592 mm (positive exceeds the limit).

Equal-room error changes were +11.01% and +9.74%. The hierarchical bounds were -2.10% to +37.94% and -1.54% to +27.68%, respectively. Speedup was 1.374× and peak allocated memory changed -21.80%.

Full10 point gate — missed.

## Narrow versus Cache10

6 of 6 seed pairs and 2 of 2 rooms are complete.

| Room | Candidate errors (mm) | Reference errors (mm) | Change (mm) | Error change (%) | Candidate / reference time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| office/seq-02 | 34.201 / 41.033 | 35.725 / 39.408 | -1.524 / +1.625 | -4.27% / +4.12% | 17.85 / 18.19 |
| courtyard | 1549.097 / 1381.141 | 1590.926 / 1421.138 | -41.829 / -39.996 | -2.63% / -2.81% | 18.10 / 17.68 |

office/seq-02 used 736,931 evaluable points. Seed-only bounds were -6.03% to +9.31% for accuracy and -5.07% to +18.29% for completeness.

courtyard used 77,863 evaluable points. Seed-only bounds were -8.53% to -0.46% for accuracy and -9.25% to +0.27% for completeness.

Equal-room error changes were -3.45% and +0.65%. The hierarchical bounds were -7.28% to +6.90% and -7.16% to +9.28%, respectively. Speedup was 0.997× and peak allocated memory changed +2.39%.

The selection rule retained no hybrid.
