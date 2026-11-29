# Archived five-view readouts

Each window contributes one seed-median error ratio. Changes compare the candidate with the named control against the same reference surface. Parentheses give the one-sided 95% upper bound. All rooms were previously exposed.

The source registers contain 387 slots and 384 completed runs. They represent 354 distinct predictions across 15 five-view windows.

| Register | Registered | Originally completed | Qualified now |
| --- | ---: | ---: | ---: |
| historical_development | 99 | 99 | 99 |
| historical_transfer | 216 | 216 | 216 |
| recent_development | 45 | 42 | 42 |
| recent_alternative | 9 | 9 | 9 |
| recent_stress | 18 | 18 | 18 |

The Office bridge passed. Independent replay covered 18 cases. The native/rebuilt tolerance check flagged 1 archive slots. Comparisons involving flagged slots require review.

## historical 7scenes development

| Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) | Both lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Cache10/supplied | Full10/native | 3/3 | +1.32% (+5.40%) | -5.09% (+0.58%) | 2 |
| Cache10/supplied | Full10/supplied | 3/3 | +0.21% (+4.40%) | -1.11% (+5.73%) | 2 |
| Cache10/supplied | ZERO/supplied | 3/3 | -12.69% (+1.14%) | -9.96% (+4.50%) | 2 |

| Window | Source arm | Native accuracy / completeness, mm | Supplied accuracy / completeness, mm |
| --- | --- | ---: | ---: |
| 7scenes/chess/seq-03 | ZERO (historical) | 18.519 / 26.039 | 17.665 / 20.910 |
| 7scenes/chess/seq-03 | Full10 (historical) | 16.759 / 21.580 | 16.813 / 20.580 |
| 7scenes/chess/seq-03 | Cache10 (historical) | 17.866 / 23.328 | 17.915 / 22.309 |
| 7scenes/fire/seq-03 | ZERO (historical) | 16.236 / 20.992 | 15.744 / 17.232 |
| 7scenes/fire/seq-03 | Full10 (historical) | 15.511 / 18.005 | 15.813 / 16.881 |
| 7scenes/fire/seq-03 | Cache10 (historical) | 15.603 / 18.468 | 15.459 / 16.552 |
| 7scenes/heads/seq-01 | ZERO (historical) | 13.398 / 13.927 | 19.478 / 17.386 |
| 7scenes/heads/seq-01 | Full10 (historical) | 12.467 / 13.098 | 12.607 / 12.982 |
| 7scenes/heads/seq-01 | Cache10 (historical) | 12.135 / 11.922 | 12.142 / 11.712 |

## historical 7scenes transfer

| Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) | Both lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Cache10/supplied | Full10/native | 4/4 | -0.71% (+7.28%) | -7.05% (-0.25%) | 3 |
| Cache10/supplied | Full10/supplied | 4/4 | +5.28% (+13.41%) | +3.70% (+9.66%) | 1 |
| Cache10/supplied | ZERO/supplied | 4/4 | -11.02% (-0.38%) | -4.72% (+2.85%) | 2 |

| Window | Source arm | Native accuracy / completeness, mm | Supplied accuracy / completeness, mm |
| --- | --- | ---: | ---: |
| 7scenes/office/seq-02 | ZERO (historical) | 77.414 / 53.181 | 38.446 / 34.119 |
| 7scenes/office/seq-02 | Full10 (historical) | 26.320 / 32.355 | 23.523 / 25.156 |
| 7scenes/office/seq-02 | Cache10 (historical) | 33.775 / 40.920 | 24.438 / 26.005 |
| 7scenes/pumpkin/seq-01 | ZERO (historical) | 34.801 / 33.531 | 33.580 / 30.433 |
| 7scenes/pumpkin/seq-01 | Full10 (historical) | 26.557 / 29.371 | 25.836 / 27.435 |
| 7scenes/pumpkin/seq-01 | Cache10 (historical) | 32.552 / 31.989 | 30.739 / 30.284 |
| 7scenes/redkitchen/seq-03 | ZERO (historical) | 42.669 / 38.491 | 37.326 / 31.656 |
| 7scenes/redkitchen/seq-03 | Full10 (historical) | 38.777 / 35.265 | 37.648 / 32.235 |
| 7scenes/redkitchen/seq-03 | Cache10 (historical) | 38.877 / 34.678 | 38.146 / 33.085 |
| 7scenes/stairs/seq-01 | ZERO (historical) | 32.452 / 62.763 | 33.932 / 62.921 |
| 7scenes/stairs/seq-01 | Full10 (historical) | 37.091 / 67.171 | 34.521 / 64.504 |
| 7scenes/stairs/seq-01 | Cache10 (historical) | 34.708 / 63.049 | 33.460 / 63.466 |

## historical eth3d transfer

| Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) | Both lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Cache10/supplied | Full10/native | 8/8 | +8.62% (+42.62%) | +0.25% (+30.57%) | 4 |
| Cache10/supplied | Full10/supplied | 8/8 | +32.31% (+76.82%) | +34.06% (+73.08%) | 1 |
| Cache10/supplied | ZERO/supplied | 8/8 | -0.78% (+22.98%) | +2.41% (+23.39%) | 5 |

| Window | Source arm | Native accuracy / completeness, mm | Supplied accuracy / completeness, mm |
| --- | --- | ---: | ---: |
| eth3d/courtyard | ZERO (historical) | 1812.200 / 2101.224 | 340.768 / 302.126 |
| eth3d/courtyard | Full10 (historical) | 1441.092 / 1289.167 | 370.908 / 290.475 |
| eth3d/courtyard | Cache10 (historical) | 1568.191 / 1371.603 | 342.372 / 305.766 |
| eth3d/delivery_area | ZERO (historical) | 463.513 / 421.751 | 131.366 / 134.868 |
| eth3d/delivery_area | Full10 (historical) | 189.002 / 189.381 | 177.950 / 173.455 |
| eth3d/delivery_area | Cache10 (historical) | 189.649 / 190.290 | 155.609 / 158.573 |
| eth3d/electro | ZERO (historical) | 491.456 / 3007.863 | 110.601 / 95.074 |
| eth3d/electro | Full10 (historical) | 100.209 / 102.555 | 73.521 / 62.915 |
| eth3d/electro | Cache10 (historical) | 450.870 / 748.425 | 192.738 / 158.397 |
| eth3d/facade | ZERO (historical) | 519.433 / 355.947 | 515.366 / 328.471 |
| eth3d/facade | Full10 (historical) | 462.019 / 392.046 | 399.509 / 269.523 |
| eth3d/facade | Cache10 (historical) | 460.733 / 353.946 | 445.093 / 320.457 |
| eth3d/kicker | ZERO (historical) | 57.024 / 51.921 | 53.406 / 48.154 |
| eth3d/kicker | Full10 (historical) | 34.411 / 32.952 | 28.892 / 26.317 |
| eth3d/kicker | Cache10 (historical) | 49.812 / 47.844 | 50.181 / 46.643 |
| eth3d/office | ZERO (historical) | 31.825 / 31.539 | 45.192 / 36.115 |
| eth3d/office | Full10 (historical) | 31.502 / 31.107 | 31.570 / 29.110 |
| eth3d/office | Cache10 (historical) | 34.215 / 33.610 | 35.517 / 32.159 |
| eth3d/playground | ZERO (historical) | 445.796 / 655.417 | 291.847 / 270.719 |
| eth3d/playground | Full10 (historical) | 235.487 / 213.514 | 215.986 / 192.514 |
| eth3d/playground | Cache10 (historical) | 288.468 / 252.861 | 204.978 / 195.725 |
| eth3d/terrains | ZERO (historical) | 35.864 / 36.936 | 69.315 / 51.768 |
| eth3d/terrains | Full10 (historical) | 38.484 / 33.231 | 39.868 / 34.959 |
| eth3d/terrains | Cache10 (historical) | 40.303 / 35.944 | 49.477 / 40.465 |

## recent 7scenes development

| Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) | Both lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Cache10/supplied | Full10/native | 3/3 | -0.09% (+4.20%) | -7.77% (-0.42%) | 2 |
| Cache10/supplied | Full10/supplied | 3/3 | -1.85% (+4.11%) | -4.89% (+4.10%) | 2 |
| Cache10/supplied | ZERO/supplied | 3/3 | -12.96% (+0.12%) | -10.40% (+3.77%) | 2 |
| Narrow/supplied | Full10/native | 3/3 | +0.53% (+5.19%) | -8.49% (-0.09%) | 1 |
| Narrow/supplied | Full10/supplied | 3/3 | -1.24% (+4.83%) | -5.63% (+4.44%) | 2 |
| Narrow/supplied | ZERO/supplied | 3/3 | -12.34% (+1.16%) | -11.14% (+3.36%) | 2 |

| Window | Source arm | Native accuracy / completeness, mm | Supplied accuracy / completeness, mm |
| --- | --- | ---: | ---: |
| 7scenes/chess/seq-03 | ZERO (historical) | 18.519 / 26.039 | 17.665 / 20.910 |
| 7scenes/chess/seq-03 | Full10 (recent) | 16.823 / 21.424 | 16.902 / 20.970 |
| 7scenes/chess/seq-03 | Cache10 (recent) | 17.726 / 23.634 | 17.976 / 22.350 |
| 7scenes/chess/seq-03 | Narrow (recent) | 17.920 / 23.819 | 18.011 / 21.870 |
| 7scenes/fire/seq-03 | ZERO (historical) | 16.236 / 20.992 | 15.744 / 17.232 |
| 7scenes/fire/seq-03 | Full10 (recent) | 15.505 / 18.449 | 15.654 / 16.852 |
| 7scenes/fire/seq-03 | Cache10 (recent) | 15.685 / 18.468 | 15.234 / 16.388 |
| 7scenes/fire/seq-03 | Narrow (recent) | 15.603 / 18.409 | 15.510 / 16.387 |
| 7scenes/heads/seq-01 | ZERO (historical) | 13.398 / 13.927 | 19.478 / 17.386 |
| 7scenes/heads/seq-01 | Full10 (recent) | 12.886 / 13.904 | 13.435 / 14.253 |
| 7scenes/heads/seq-01 | Cache10 (recent) | 11.818 / 11.723 | 12.194 / 11.615 |
| 7scenes/heads/seq-01 | Narrow (recent) | 11.565 / 11.716 | 12.176 / 11.628 |

## recent 7scenes transfer

| Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) | Both lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Cache10/supplied | Full10/native | 1/1 | -3.21% (+28.90%) | -21.24% (+5.37%) | 1 |
| Cache10/supplied | Full10/supplied | 1/1 | +0.18% (+32.42%) | -0.54% (+21.18%) | 0 |
| Cache10/supplied | ZERO/supplied | 1/1 | -29.20% (-19.92%) | -21.01% (-7.79%) | 1 |
| Narrow/supplied | Full10/native | 1/1 | -11.36% (+0.20%) | -25.82% (-17.27%) | 1 |
| Narrow/supplied | Full10/supplied | 1/1 | -8.25% (+2.93%) | -6.33% (-4.86%) | 1 |
| Narrow/supplied | ZERO/supplied | 1/1 | -35.17% (-32.70%) | -25.61% (-24.43%) | 1 |

| Window | Source arm | Native accuracy / completeness, mm | Supplied accuracy / completeness, mm |
| --- | --- | ---: | ---: |
| 7scenes/office/seq-02 | ZERO (historical) | 77.414 / 53.181 | 38.446 / 34.119 |
| 7scenes/office/seq-02 | Full10 (recent) | 28.120 / 34.219 | 27.169 / 27.098 |
| 7scenes/office/seq-02 | Cache10 (recent) | 35.725 / 39.408 | 27.218 / 26.952 |
| 7scenes/office/seq-02 | Narrow (recent) | 34.201 / 41.033 | 24.926 / 25.382 |

## recent eth3d transfer

| Candidate | Control | Rooms | Accuracy change (upper) | Completeness change (upper) | Both lower |
| --- | --- | ---: | ---: | ---: | ---: |
| Cache10/supplied | Full10/native | 1/1 | -78.13% (-77.47%) | -78.33% (-76.25%) | 1 |
| Cache10/supplied | Full10/supplied | 1/1 | -3.75% (-1.58%) | +6.78% (+10.17%) | 0 |
| Cache10/supplied | ZERO/supplied | 1/1 | -0.98% (+1.16%) | -0.52% (+2.11%) | 1 |
| Narrow/supplied | Full10/native | 1/1 | -77.94% (-77.00%) | -78.14% (-75.63%) | 1 |
| Narrow/supplied | Full10/supplied | 1/1 | -2.88% (+0.44%) | +7.73% (+13.03%) | 0 |
| Narrow/supplied | ZERO/supplied | 1/1 | -0.09% (+1.05%) | +0.36% (+2.07%) | 0 |

| Window | Source arm | Native accuracy / completeness, mm | Supplied accuracy / completeness, mm |
| --- | --- | ---: | ---: |
| eth3d/courtyard | ZERO (historical) | 1812.200 / 2101.224 | 340.768 / 302.126 |
| eth3d/courtyard | Full10 (recent) | 1543.024 / 1387.120 | 350.552 / 281.460 |
| eth3d/courtyard | Cache10 (recent) | 1590.926 / 1421.138 | 337.414 / 300.549 |
| eth3d/courtyard | Narrow (recent) | 1549.097 / 1381.141 | 340.456 / 303.218 |

## Crossed archived cameras and depths

Median within-seed shifts in surface error, in millimetres, relative to the Full10-depth/Full10-camera reconstruction. The interaction is the combined shift minus the individual camera and depth shifts.

| Window | Alternative | Error | Depth only | Camera only | Interaction | Both |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| eth3d/terrains | Cache10 | accuracy_mm | +11.454 | +12.449 | -22.608 | +1.295 |
| eth3d/terrains | Cache10 | completeness_mm | +8.007 | +9.614 | -14.876 | +1.147 |
| 7scenes/office/seq-02 | Narrow | accuracy_mm | +2.084 | +8.942 | -3.829 | +9.688 |
| 7scenes/office/seq-02 | Narrow | completeness_mm | -1.258 | +7.372 | +2.867 | +8.520 |

The machine-readable tables include signed within-arm changes, matched control comparisons, failures, wins and losses by metric, uncertainty, and leave-one-room-out estimates.
