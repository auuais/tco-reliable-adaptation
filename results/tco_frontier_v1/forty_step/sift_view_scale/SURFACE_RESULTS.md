# Centered SIFT relative-scale correction: surface results

The fixed model-only correction improves both Courtyard seeds against their PackedStorage40 baselines, but worsens both Electro seeds. Courtyard seed 117 completeness is 4.99% worse than ordinary Full40 despite its accuracy improvement. These four cases do not establish a generally safe correction.

All cells are **accuracy / completeness in mm**, lower is better, using the same full five-view mask, supplied cameras, final scale, similarity fit and 0.1 m ICP. The frozen-depth correction is a separate rule shown for comparison.

| Scene · seed | Frozen VGGT | Ordinary Full40 | Packed baseline | Centered SIFT correction | Change % vs Packed | Frozen-depth correction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Courtyard · 17 | 340.77 / 302.13 | 493.51 / 403.82 | 974.88 / 803.04 | 139.21 / 140.17 | -85.72 / -82.55 | 336.16 / 295.88 |
| Electro · 17 | 110.60 / 95.07 | 45.41 / 43.96 | 41.72 / 40.05 | 98.53 / 89.53 | 136.20 / 123.56 | 89.88 / 73.25 |
| Courtyard · 117 | 340.77 / 302.13 | 159.53 / 135.84 | 181.12 / 156.98 | 145.77 / 142.62 | -19.52 / -9.15 | 337.33 / 278.23 |
| Electro · 117 | 110.60 / 95.07 | 45.47 / 44.48 | 47.66 / 46.59 | 106.46 / 90.76 | 123.36 / 94.80 | 92.66 / 76.44 |

All six declared source hashes, model/readout/input/reference joins, point counts and percentage arithmetic passed. Maximum unchanged surface discrepancy from published scores: 4.76e-12 mm. See [surface receipt](surface_scores.json), [sealed factors](model_only_factors.json), [axial audit](axial_scores.json) and [protocol discussion](README.md).

This archived CPU replay records $0 rental compute and does not measure deployed GPU time or memory. Office, Chess, Fire and prospective seed 1017 surface results are absent. No connectivity-only or method-generalization claim follows.
