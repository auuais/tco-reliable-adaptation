# Frozen-depth correction: achieved ground-truth results

The fixed reference-free correction rescues the failed Courtyard seed 17, but does not preserve the good Courtyard seed 117 or either Electro seed. It therefore fails the stated rescue-with-preservation aim. Axial depth alone is insufficient: Courtyard 117 axial MAE improves while both surface errors worsen.

Each cell below is **accuracy / completeness in mm**, lower is better. The controls share the registered five-view reference support, supplied cameras and final scale. The correction changes relative depths around the supplied camera centres, followed by the same similarity fit and 0.1 m point-to-point ICP.

| Scene · seed | Frozen VGGT | Ordinary Full40 | PackedStorage40 baseline | Packed + correction |
| --- | ---: | ---: | ---: | ---: |
| Courtyard · 17 | 340.77 / 302.13 | 493.51 / 403.82 | 974.88 / 803.04 | 336.16 / 295.88 |
| Electro · 17 | 110.60 / 95.07 | 45.41 / 43.96 | 41.72 / 40.05 | 89.88 / 73.25 |
| Courtyard · 117 | 340.77 / 302.13 | 159.53 / 135.84 | 181.12 / 156.98 | 337.33 / 278.23 |
| Electro · 117 | 110.60 / 95.07 | 45.47 / 44.48 | 47.66 / 46.59 | 92.66 / 76.44 |

![Ground-truth controls](ground_truth_controls.png)

## Axial audit (equal view weight)

| Scene · seed | Baseline MAE mm | Corrected MAE mm | Change |
| --- | ---: | ---: | ---: |
| courtyard · 17 | 2442.65 | 1538.53 | -37.0% |
| electro · 17 | 110.68 | 256.19 | +131.5% |
| office/seq-02 · 17 | 63.54 | 97.21 | +53.0% |
| chess/seq-03 · 17 | 85.30 | 87.95 | +3.1% |
| fire/seq-03 · 17 | 59.08 | 61.14 | +3.5% |
| courtyard · 117 | 1087.95 | 973.66 | -10.5% |
| electro · 117 | 155.25 | 266.19 | +71.5% |
| office/seq-02 · 117 | 60.80 | 94.75 | +55.8% |

Surface replay currently covers Courtyard and Electro at two seeds. Office, Chess and Fire surface corrections and the prospective seed 1017 are absent from this release; no outcomes are imputed. The axial release has eight cases, and includes every available optimized case at its eight-pair milestone.

## Provenance and limits

Checked design, replay and eight-pair release SHA-256 identities in both correction files; joined model-receipt and prediction identities to the released supplied-camera rows; checked valid-point counts against matched frozen controls. Unchanged surface replay agrees with published errors to a maximum absolute difference of 4.76e-12 mm. All axial means equal the arithmetic mean of their five view entries (tolerance 1e-8 mm).

This is an archived CPU geometry replay, with $0 rental compute recorded. It supplies no new end-to-end GPU latency or memory measurement. Frozen-depth retention costs remain unmeasured. These scene/seed observations do not establish method generalization or an isolated connectivity effect.

Sources: [surface](surface_08.json), [axial](axial_08.json), [matched frozen controls](../frozen/baselines_08.json), [forty-update release](../pairs_08.json).
