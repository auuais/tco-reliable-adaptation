# Archived ten-update missing-baseline sensitivity

CPU-only reproduction: `python -B scripts/check_tco_ten_recovered_sensitivity.py`. Errors are mm; each cell is accuracy / completeness. No new model run.

| Office seed | Original 3080 Full10 | Original 3080 PackedStorage10 | Extended 3080 Full10 | Extended 3080 PackedStorage10 | Recovered 3090 Full10 |
|---|---:|---:|---:|---:|---:|
| 17 | 22.1403 / 24.6266 | 21.6197 / 24.9876 | unknown | unknown | unknown |
| 117 | unknown | 21.1884 / 22.9783 | 21.5632 / 23.9676 | 22.3940 / 23.9989 | 24.9806 / 26.8085 |
| 1017 | unknown | 21.8598 / 23.4465 | unknown | unknown | 24.1970 / 28.4871 |

## Recovered RTX 3080 triplets

| Room and seed | Full10 | PackedDirect10 | PackedStorage10 |
|---|---:|---:|---:|
| fire/seq-03, 117 | 15.8858 / 16.6143 | 15.5305 / 16.6627 | 16.1159 / 16.5772 |
| office/seq-02, 117 | 21.5632 / 23.9676 | 21.3924 / 25.3820 | 22.3940 / 23.9989 |

Five-room estimates use the mean of room ratios after paired-seed medians within each room. These are explicitly missing-baseline sensitivity points, without a fresh gate or confidence claim.

| Error sensitivity | Paired blocks / 15 | Accuracy change | Completeness change |
|---|---:|---:|---:|
| Original RTX 3080 | 12 | -0.3561% | -0.6307% |
| RTX 3080 with Fire117 and Office117 triplets | 14 | +0.1948% | -0.7665% |
| Original RTX 3080 with two RTX 3090 Office Full10 controls | 14 | -2.0162% | -3.4321% |
| Extended RTX 3080 with RTX 3090 Office1017 Full10 control | 15 | -0.2005% | -1.4378% |

## Absolute room medians

| Cohort | Room | Matched seeds | Full10 | PackedStorage10 |
|---|---|---|---:|---:|
| Original RTX 3080 | 7scenes/chess/seq-03 | 17, 117, 1017 | 16.6810 / 20.1507 | 17.0905 / 21.8240 |
| Original RTX 3080 | 7scenes/fire/seq-03 | 17, 1017 | 15.7314 / 16.6873 | 15.6953 / 16.8073 |
| Original RTX 3080 | 7scenes/office/seq-02 | 17 | 22.1403 / 24.6266 | 21.6197 / 24.9876 |
| Original RTX 3080 | eth3d/courtyard | 17, 117, 1017 | 409.4372 / 350.1567 | 375.3284 / 286.7330 |
| Original RTX 3080 | eth3d/electro | 17, 117, 1017 | 86.9063 / 73.2737 | 92.7077 / 76.5495 |
| RTX 3080 with Fire117 and Office117 triplets | 7scenes/chess/seq-03 | 17, 117, 1017 | 16.6810 / 20.1507 | 17.0905 / 21.8240 |
| RTX 3080 with Fire117 and Office117 triplets | 7scenes/fire/seq-03 | 17, 117, 1017 | 15.8858 / 16.6143 | 15.8007 / 16.7303 |
| RTX 3080 with Fire117 and Office117 triplets | 7scenes/office/seq-02 | 17, 117 | 21.8517 / 24.2971 | 22.0069 / 24.4932 |
| RTX 3080 with Fire117 and Office117 triplets | eth3d/courtyard | 17, 117, 1017 | 409.4372 / 350.1567 | 375.3284 / 286.7330 |
| RTX 3080 with Fire117 and Office117 triplets | eth3d/electro | 17, 117, 1017 | 86.9063 / 73.2737 | 92.7077 / 76.5495 |
| Original RTX 3080 with two RTX 3090 Office Full10 controls | 7scenes/chess/seq-03 | 17, 117, 1017 | 16.6810 / 20.1507 | 17.0905 / 21.8240 |
| Original RTX 3080 with two RTX 3090 Office Full10 controls | 7scenes/fire/seq-03 | 17, 1017 | 15.7314 / 16.6873 | 15.6953 / 16.8073 |
| Original RTX 3080 with two RTX 3090 Office Full10 controls | 7scenes/office/seq-02 | 17, 117, 1017 | 24.1970 / 26.8085 | 21.6197 / 23.4465 |
| Original RTX 3080 with two RTX 3090 Office Full10 controls | eth3d/courtyard | 17, 117, 1017 | 409.4372 / 350.1567 | 375.3284 / 286.7330 |
| Original RTX 3080 with two RTX 3090 Office Full10 controls | eth3d/electro | 17, 117, 1017 | 86.9063 / 73.2737 | 92.7077 / 76.5495 |
| Extended RTX 3080 with RTX 3090 Office1017 Full10 control | 7scenes/chess/seq-03 | 17, 117, 1017 | 16.6810 / 20.1507 | 17.0905 / 21.8240 |
| Extended RTX 3080 with RTX 3090 Office1017 Full10 control | 7scenes/fire/seq-03 | 17, 117, 1017 | 15.8858 / 16.6143 | 15.8007 / 16.7303 |
| Extended RTX 3080 with RTX 3090 Office1017 Full10 control | 7scenes/office/seq-02 | 17, 117, 1017 | 22.1403 / 24.6266 | 21.8598 / 23.9989 |
| Extended RTX 3080 with RTX 3090 Office1017 Full10 control | eth3d/courtyard | 17, 117, 1017 | 409.4372 / 350.1567 | 375.3284 / 286.7330 |
| Extended RTX 3080 with RTX 3090 Office1017 Full10 control | eth3d/electro | 17, 117, 1017 | 86.9063 / 73.2737 | 92.7077 / 76.5495 |

Original Full10 Fire117 and Office117/1017 exhausted their original deadlines. Local recovered Fire117 and Office117 triplets match RTX3080, 8960MiB, ten updates, ordered inputs, raster and surface support. Office1017 has no local recovered model. The extended analysis is conditional on the registered 3600s opportunity; it does not repair the original 1200s primary.

The two Office RTX3090 Full10 supplied readouts reuse the existing published session surface. Inputs, seed, raster, update order and surface support match original RTX3080 PackedStorage10. Supplied readout uses each model’s final calibrated scale (the numerical scales need not equal). Mixed-device rows are error sensitivity only; no cross-device speed or peak claim. The combined sensitivity uses local extended triplets when available and the 3090 control only for Office1017.

The local archive snapshot covers six supplemental runs. Office1017 remains outside this archive reduction. The completion policy requires 45 successful scored outcomes in the composite, a frozen eligible nominee, and lead confirmation before fresh execution.

Provenance hashes, per-room arithmetic, missing cells and identity checks are in checked.json. Arithmetic is independently recomputed by explicit sum and median reduction. Existing primary publication and signed policies are unchanged.
