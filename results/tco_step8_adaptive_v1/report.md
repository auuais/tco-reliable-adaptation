# Adaptive step-eight stopping on the local RTX 3080

Geometry gate **pass**. Useful win **fail**.

Four prospectively selected ARKitScenes Validation sites carry equal weight. Both seeds within a site carry equal weight. Historical Office seq-02 is evaluated separately. Rental compute cost was USD 0.

Calibration used four earlier ARKitScenes sites and their two seeds. The frozen rule stopped in 4/8 calibration runs with no out-of-margin stops. Leave-one-site-out calibration selected 3/8 stops with no out-of-margin stops. The test panels used the frozen rule without threshold changes.

## Native geometry

Positive values increase error. Cells give paired accuracy and completeness changes in mm and percent. The prospective guide is +5% for each endpoint.

| Panel and comparison | Accuracy Δ mm | Accuracy Δ % | Completeness Δ mm | Completeness Δ % |
|---|---:|---:|---:|---:|
| **Shared adaptive, fresh mean** | +0.005 | +0.022 | +0.070 | +0.201 |
| arkit__421372__42445429 | +0.000 | +0.000 | +0.000 | +0.000 |
| arkit__421378__42445028 | +0.000 | +0.000 | +0.000 | +0.000 |
| arkit__421380__42445021 | +0.000 | +0.000 | +0.000 | +0.000 |
| arkit__421383__42444966 | +0.020 | +0.089 | +0.279 | +0.803 |
| **Shared adaptive, office mean** | +0.000 | +0.000 | +0.000 | +0.000 |
| office__seq-02 | +0.000 | +0.000 | +0.000 | +0.000 |
| **Live standalone adaptive, fresh mean** | -0.099 | +0.879 | -0.674 | -0.870 |
| arkit__421372__42445429 | -2.712 | -4.438 | -3.274 | -4.084 |
| arkit__421378__42445028 | +2.960 | +10.551 | +2.021 | +4.779 |
| arkit__421380__42445021 | -0.255 | -0.796 | -1.135 | -3.294 |
| arkit__421383__42444966 | -0.389 | -1.800 | -0.307 | -0.881 |
| **Live standalone adaptive, office mean** | -0.089 | -0.331 | +0.345 | +1.139 |
| office__seq-02 | -0.089 | -0.331 | +0.345 | +1.139 |
| **Shared unconditional step eight, fresh mean** | -0.843 | -1.061 | -0.949 | -0.800 |
| arkit__421372__42445429 | -3.855 | -5.790 | -4.635 | -5.364 |
| arkit__421378__42445028 | -0.002 | +0.018 | +0.484 | +1.094 |
| arkit__421380__42445021 | +0.466 | +1.440 | +0.078 | +0.266 |
| arkit__421383__42444966 | +0.020 | +0.089 | +0.279 | +0.803 |
| **Shared unconditional step eight, office mean** | +1.711 | +7.083 | +3.013 | +9.853 |
| office__seq-02 | +1.711 | +7.083 | +3.013 | +9.853 |

Four-site leave-one-site-out percent ranges and +5% site exceptions.

| Comparison | Accuracy range | Completeness range | Accuracy exceptions | Completeness exceptions |
|---|---:|---:|---|---|
| Shared adaptive | +0.000 to +0.030 | +0.000 to +0.268 | None | None |
| Live standalone adaptive | -2.345 to +2.652 | -2.753 to +0.201 | arkit__421378__42445028 | None |
| Shared unconditional step eight | -1.894 to +0.516 | -1.431 to +0.721 | None | None |

## Decisions and coverage

- **shared, fresh**. 2/8 observed stops (8 planned pairs). Stops arkit__421383__42444966/7, arkit__421383__42444966/77. Out-of-margin early stops none.
  Rejected shared step-eight heads within both 5% margins: arkit__421372__42445429/7, arkit__421372__42445429/77, arkit__421378__42445028/7, arkit__421378__42445028/77, arkit__421380__42445021/7, arkit__421380__42445021/77.
  1/4 sites stopped on at least one seed (exact illustrative 95% interval 0.6%–80.6%).
  0/1 stopping sites exceeded a margin on an accepted seed (95% interval 0.0%–97.5%).
- **shared, office**. 0/2 observed stops (2 planned pairs). Stops none. Out-of-margin early stops none.
  Rejected shared step-eight heads within both 5% margins: none.
- **standalone, fresh**. 1/8 observed stops (8 planned pairs). Stops arkit__421383__42444966/7. Out-of-margin early stops none.
  1/4 sites stopped on at least one seed (exact illustrative 95% interval 0.6%–80.6%).
  0/1 stopping sites exceeded a margin on an accepted seed (95% interval 0.0%–97.5%).
- **standalone, office**. 0/2 observed stops (2 planned pairs). Stops none. Out-of-margin early stops none.

## Standalone resource cost

Positive values are savings for adaptive. Warm times include the full synchronized update-eight check. Memory values are peak GiB deltas.

| Panel / actual branch | Pairs | Warm s | Cold s | Occupied s | Allocated GiB | Reserved GiB |
|---|---:|---:|---:|---:|---:|---:|
| fresh / all | 8 | -0.294 | -0.658 | -0.158 | +0.000 | -0.020 |
| fresh / stop8 | 1 | +3.712 | +3.118 | +3.860 | +0.000 | -0.215 |
| fresh / fallback10 | 7 | -0.808 | -1.098 | -0.668 | +0.000 | +0.007 |
| office / all | 2 | -1.300 | -1.757 | -0.461 | +0.000 | +0.010 |
| office / stop8 | 0 | — | — | — | — | — |
| office / fallback10 | 2 | -1.300 | -1.757 | -0.461 | +0.000 | +0.010 |

Full fresh check elapsed averaged 0.516 s (range 0.505–0.538 s).

Full office check elapsed averaged 0.732 s (range 0.498–0.967 s).

Terminal outcomes by method are in the launch release. completed 30.
CPU audit verified both directed distances on 40 sealed maps. Maximum absolute SciPy/Open3D difference was 0 mm.

The interval calculations use sites as units and are descriptive for this fixed, small publisher panel. See summary.json for raw matched scores, per-site seed spreads, per-pair check and resource costs, and complete planned and observed counts.
