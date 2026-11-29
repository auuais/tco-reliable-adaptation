# Forty-step reconstruction errors against frozen VGGT

This release covers 9 registered room/seed pairs. Each cell gives **accuracy / completeness in millimetres**, followed by the percentage change from the same-camera frozen prediction. Negative changes mean lower errors. A timeout has no relative accuracy. The five views and the same ground-truth point mask are used throughout.

Accuracy measures the mean nearest distance from reconstruction to the reference. Completeness reverses that direction. The evaluator first estimates a similarity transform, then runs rigid ICP with a 0.1 m correspondence threshold. These errors measure reconstructed shape after alignment. [Upstream-compatible evaluation](../../../../scripts/run_experiment.py)

## Reference surfaces

| Dataset and room | Five frame IDs | Valid ground-truth samples / all pixels | Valid fraction |
| --- | --- | ---: | ---: |
| 7scenes/chess/seq-03 | 0, 200, 400, 600, 800 | 716,290 / 1,015,280 | 70.55% |
| 7scenes/fire/seq-03 | 0, 200, 400, 600, 800 | 697,344 / 1,015,280 | 68.68% |
| 7scenes/office/seq-02 | 0, 200, 400, 600, 800 | 736,931 / 1,015,280 | 72.58% |
| eth3d/courtyard | 0, 5, 10, 15, 20 | 77,863 / 906,500 | 8.59% |
| eth3d/electro | 0, 5, 10, 15, 20 | 269,035 / 906,500 | 29.68% |

## Supplied cameras, final scale

| Room | Seed | Frozen VGGT | Full10 | PackedStorage10 | Full40 | PackedStorage40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7scenes/chess/seq-03 | 17 | 17.67 / 20.91 | 16.68 / 20.15 (-5.6% / -3.6%) | 17.09 / 21.82 (-3.3% / +4.4%) | timeout | 17.93 / 22.28 (+1.5% / +6.5%) |
| 7scenes/chess/seq-03 | 117 | 17.67 / 20.91 | 17.06 / 21.58 (-3.4% / +3.2%) | 17.59 / 22.82 (-0.4% / +9.1%) | timeout | 16.05 / 19.79 (-9.2% / -5.4%) |
| 7scenes/fire/seq-03 | 17 | 15.74 / 17.23 | 15.44 / 16.49 (-1.9% / -4.3%) | 15.80 / 16.88 (+0.4% / -2.0%) | 15.98 / 16.59 (+1.5% / -3.7%) | 15.23 / 16.69 (-3.3% / -3.2%) |
| 7scenes/office/seq-02 | 17 | 38.45 / 34.12 | 22.14 / 24.63 (-42.4% / -27.8%) | 21.62 / 24.99 (-43.8% / -26.8%) | timeout | 17.76 / 22.07 (-53.8% / -35.3%) |
| 7scenes/office/seq-02 | 117 | 38.45 / 34.12 | timeout | 21.19 / 22.98 (-44.9% / -32.7%) | timeout | 18.49 / 21.86 (-51.9% / -35.9%) |
| eth3d/courtyard | 17 | 340.77 / 302.13 | 408.79 / 339.86 (+20.0% / +12.5%) | 375.33 / 286.73 (+10.1% / -5.1%) | 493.51 / 403.82 (+44.8% / +33.7%) | 974.88 / 803.04 (+186.1% / +165.8%) |
| eth3d/courtyard | 117 | 340.77 / 302.13 | 409.44 / 350.16 (+20.2% / +15.9%) | 348.73 / 270.33 (+2.3% / -10.5%) | 159.53 / 135.84 (-53.2% / -55.0%) | 181.12 / 156.98 (-46.9% / -48.0%) |
| eth3d/electro | 17 | 110.60 / 95.07 | 86.91 / 73.27 (-21.4% / -22.9%) | 98.93 / 79.87 (-10.6% / -16.0%) | 45.41 / 43.96 (-58.9% / -53.8%) | 41.72 / 40.05 (-62.3% / -57.9%) |
| eth3d/electro | 117 | 110.60 / 95.07 | 88.45 / 73.61 (-20.0% / -22.6%) | 76.26 / 66.74 (-31.1% / -29.8%) | 45.47 / 44.48 (-58.9% / -53.2%) | 47.66 / 46.59 (-56.9% / -51.0%) |

## Supplied cameras, starting scale

| Room | Seed | Frozen VGGT | Full10 | PackedStorage10 | Full40 | PackedStorage40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7scenes/chess/seq-03 | 17 | 17.67 / 20.91 | 16.48 / 20.48 (-6.7% / -2.1%) | 17.33 / 21.77 (-1.9% / +4.1%) | timeout | 21.91 / 22.43 (+24.0% / +7.3%) |
| 7scenes/chess/seq-03 | 117 | 17.67 / 20.91 | 17.23 / 21.55 (-2.5% / +3.0%) | 18.99 / 22.67 (+7.5% / +8.4%) | timeout | 16.18 / 19.75 (-8.4% / -5.5%) |
| 7scenes/fire/seq-03 | 17 | 15.74 / 17.23 | 15.38 / 16.55 (-2.3% / -4.0%) | 15.19 / 16.45 (-3.5% / -4.6%) | 14.76 / 15.91 (-6.2% / -7.7%) | 15.40 / 16.80 (-2.2% / -2.5%) |
| 7scenes/office/seq-02 | 17 | 38.45 / 34.12 | 22.05 / 24.57 (-42.6% / -28.0%) | 27.65 / 29.42 (-28.1% / -13.8%) | timeout | 25.55 / 27.47 (-33.5% / -19.5%) |
| 7scenes/office/seq-02 | 117 | 38.45 / 34.12 | timeout | 23.92 / 25.01 (-37.8% / -26.7%) | timeout | 27.06 / 28.09 (-29.6% / -17.7%) |
| eth3d/courtyard | 17 | 340.77 / 302.13 | 347.39 / 267.67 (+1.9% / -11.4%) | 340.70 / 250.35 (-0.0% / -17.1%) | 479.67 / 393.19 (+40.8% / +30.1%) | 892.93 / 743.92 (+162.0% / +146.2%) |
| eth3d/courtyard | 117 | 340.77 / 302.13 | 348.96 / 277.93 (+2.4% / -8.0%) | 325.09 / 244.66 (-4.6% / -19.0%) | 137.23 / 118.90 (-59.7% / -60.6%) | 164.58 / 150.29 (-51.7% / -50.3%) |
| eth3d/electro | 17 | 110.60 / 95.07 | 153.35 / 113.51 (+38.7% / +19.4%) | 161.97 / 115.57 (+46.4% / +21.6%) | 141.61 / 109.84 (+28.0% / +15.5%) | 145.52 / 114.66 (+31.6% / +20.6%) |
| eth3d/electro | 117 | 110.60 / 95.07 | 154.38 / 113.31 (+39.6% / +19.2%) | 151.01 / 110.64 (+36.5% / +16.4%) | 137.01 / 105.77 (+23.9% / +11.2%) | 127.44 / 98.09 (+15.2% / +3.2%) |

## Predicted cameras

| Room | Seed | Frozen VGGT | Full10 | PackedStorage10 | Full40 | PackedStorage40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7scenes/chess/seq-03 | 17 | 18.52 / 26.04 | 16.54 / 21.33 (-10.7% / -18.1%) | 17.11 / 22.15 (-7.6% / -14.9%) | timeout | 17.81 / 21.72 (-3.8% / -16.6%) |
| 7scenes/chess/seq-03 | 117 | 18.52 / 26.04 | 17.04 / 21.64 (-8.0% / -16.9%) | 17.62 / 22.83 (-4.8% / -12.3%) | timeout | 16.22 / 19.57 (-12.4% / -24.8%) |
| 7scenes/fire/seq-03 | 17 | 16.24 / 20.99 | 15.52 / 18.47 (-4.4% / -12.0%) | 15.40 / 18.00 (-5.2% / -14.2%) | 15.35 / 18.57 (-5.5% / -11.5%) | 15.45 / 19.01 (-4.9% / -9.4%) |
| 7scenes/office/seq-02 | 17 | 77.41 / 53.18 | 25.04 / 31.75 (-67.7% / -40.3%) | 23.42 / 29.52 (-69.7% / -44.5%) | timeout | 19.44 / 24.90 (-74.9% / -53.2%) |
| 7scenes/office/seq-02 | 117 | 77.41 / 53.18 | timeout | 23.88 / 30.04 (-69.2% / -43.5%) | timeout | 19.99 / 25.01 (-74.2% / -53.0%) |
| eth3d/courtyard | 17 | 1812.20 / 2101.22 | 1486.64 / 1299.31 (-18.0% / -38.2%) | 1544.66 / 1350.79 (-14.8% / -35.7%) | 543.72 / 497.18 (-70.0% / -76.3%) | 901.41 / 665.19 (-50.3% / -68.3%) |
| eth3d/courtyard | 117 | 1812.20 / 2101.22 | 1491.18 / 1369.16 (-17.7% / -34.8%) | 1574.79 / 1350.32 (-13.1% / -35.7%) | 394.71 / 391.34 (-78.2% / -81.4%) | 390.65 / 363.49 (-78.4% / -82.7%) |
| eth3d/electro | 17 | 491.46 / 3007.86 | 84.14 / 73.32 (-82.9% / -97.6%) | 76.88 / 70.99 (-84.4% / -97.6%) | 47.02 / 45.85 (-90.4% / -98.5%) | 43.07 / 42.80 (-91.2% / -98.6%) |
| eth3d/electro | 117 | 491.46 / 3007.86 | 84.25 / 72.77 (-82.9% / -97.6%) | 89.26 / 73.93 (-81.8% / -97.5%) | 50.83 / 50.56 (-89.7% / -98.3%) | 49.38 / 48.63 (-90.0% / -98.4%) |

The zero-update model uses a single deterministic frozen reconstruction per camera policy and window. The historical copies have identical point hashes and scores within 0.0001 mm. Exact figure and model hashes are in the accompanying JSON. Dataset camera poses and intrinsics enter construction of the depth reference, so these directed errors alone cannot diagnose the accuracy of the supplied poses or intrinsics. [ETH3D loader](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/datasets/eth3d.py) · [7-Scenes loader](https://github.com/cvlab-stonybrook/TCO/blob/65387333877723cf99086f7f29089379dd50c59a/datasets/sevenscenes.py)
