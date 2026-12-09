# Independent review analyses, December 2026

CPU-only analyses of stored frozen-VGGT predictions, run during an independent review of this repository on 2026-12-09 and 2026-12-10. There are no new GPU runs. No registered study, manifest or earlier result in this repository was changed.

Every score uses the evaluation of the corresponding benchmark: upstream Umeyama Sim(3), then rigid ICP at 0.1 m, then nearest-neighbour accuracy and completeness, with the pinned upstream metric code. Before scoring anything new, the scripts re-score a published readout and reproduce it (see [Reproducing](#reproducing)).

## Questions

1. How much of TCO's gain comes from simply *using* the supplied cameras, with no adaptation at all?
2. Which part of the camera prior does the work: rotation or position?
3. Does the answer change on the six-dataset SIX120 benchmark?

## How the no-adaptation baseline is built

- Frozen VGGT's depth readout is its depth unprojected with its own predicted cameras. A Hartley-normalised DLT recovers each view's camera from that point map with a reprojection residual below 0.001 px, so the recovered cameras and camera-frame depths are exact.
- **Substitution** keeps VGGT's camera-frame depth and re-places it with the supplied intrinsics, rotations and camera centres, plus one global depth scale. Two scale rules need no ground truth:
  - a Sim(3) fit on camera centres ("centre fit");
  - the median ratio of pairwise camera-centre distances ("pairwise").
- A third scale, the median ratio of reference depth to VGGT depth, uses ground truth. It is reported only as a diagnostic bound.

## 1. Official 7-Scenes (18 recordings)

| Readout, mean over 18 recordings | Accuracy (mm) | Completeness (mm) |
|---|---:|---:|
| Frozen VGGT, depth + predicted cameras (paper protocol) | 47.49 | 57.93 |
| Substitution, centre-fit scale | 31.82 | 33.98 |
| Substitution, pairwise scale | 29.76 | 32.42 |
| Substitution, ground-truth depth scale (bound only) | 28.46 | 31.17 |
| TCO40 (`results/tco_official_7scenes_a40_v1`) | 22.31 | 32.18 |

- Substitution captures 62–70% of TCO40's accuracy gain and 93–99% of its completeness gain, depending on the scale rule.
- With either rule, it beats TCO40 by more than 5% on at least one metric on 5 of 18 recordings: fire/seq-04, office/seq-06, redkitchen/seq-03, redkitchen/seq-06 and stairs/seq-01.
- What TCO40 adds beyond substitution is accuracy, not completeness. Even against the ground-truth-scale bound, its accuracy error is 22% lower, while its completeness error is 3% higher.
- Both scale rules are within 3–4% of the ground-truth depth scale in the median. Each fails on one recording with misregistered views: the centre fit is 30% low on office/seq-07, and the pairwise rule is 16.5% high on office/seq-06.
- On heads/seq-01, the recording with the shortest baseline (cameras 0.38 m from their centroid), substitution is 45% worse than frozen. With the ground-truth scale it is close to frozen, so a 6% scale error is what hurts there.

## 2. Rotation vs position (official 7-Scenes)

The same substitution with the pairwise scale, replacing only one part of each camera. Each partial arm carries VGGT's poses into the supplied frame using only its own kind of prior, with an outlier-resistant fit (`rotation_vs_translation_robust_2026-12-10.py`). A first run with least-squares fits (`rotation_vs_translation_2026-12-09.py`) gives the same picture with somewhat worse partial arms.

| Mean accuracy / completeness (mm) | All 18 | office/seq-02, -06, -07 | Other 15 |
|---|---:|---:|---:|
| Frozen VGGT | 47.5 / 57.9 | 130.1 / 159.0 | 31.0 / 37.7 |
| Supplied rotations only | 41.1 / 47.9 | 90.4 / 104.2 | 31.3 / 36.6 |
| Supplied positions only | 50.4 / 55.0 | 141.5 / 153.6 | 32.2 / 35.3 |
| Both (full substitution) | 29.8 / 32.4 | 36.6 / 32.2 | 28.4 / 32.5 |
| TCO40 | 22.3 / 32.2 | 25.4 / 30.3 | 21.7 / 32.6 |

- **The two priors only help together.** On the three Office failures, rotations alone recover 42% of the full-substitution gain; positions alone recover none.
- **The failures are whole-view misregistrations** (`view_errors_rows.json`):
  - office/seq-07: one view is 93° off and 1.8 m out of place, while the cameras sit on average 0.85 m from their centroid;
  - office/seq-06: one view is 64° and 1.0 m off, and the others are distorted too (median 20° and 0.42 m);
  - office/seq-02: rotations are nearly right, but most views are about 0.2 m out of place;
  - on the other 15 recordings, no view is more than 7.9° off.
- **Consequence.** A rotation-only prior, such as a gyroscope provides, cannot repair these failures by substitution: a method has to re-solve the misregistered view's position. Rotation disagreement does flag the two largest failures cleanly (64° and 93°, against at most 7.9° elsewhere).

## 3. Six datasets (SIX120, 120 windows)

The same substitution on every SIX120 window, compared with the frozen depth readout. Gains use the repository's own aggregation from `scripts/report_tco_six120_a40.py`:
- within a dataset, average raw errors over windows, then recordings, then site groups;
- gain = 1 − candidate / reference;
- average the six datasets.

Applied to the published TCO arms, this reproduces the gains in `results/tco_six120_a40_v1/README.md` exactly.

| Gain vs frozen depth readout, % (positive = lower error) | Accuracy | Completeness |
|---|---:|---:|
| Substitution, pairwise scale | −2.21 | +5.98 |
| Substitution, centre-fit scale | −2.30 | +6.10 |
| Substitution, ground-truth depth scale (bound only) | −2.13 | +6.17 |
| TCO10, learning rate 3e-4 | +9.98 | +9.06 |
| TCO40, learning rate 3e-4 | +13.02 | +9.04 |
| TCO40, learning rate 1e-3 | +5.74 | −6.61 |

Per dataset, pairwise scale against TCO40 at 3e-4 (accuracy / completeness gain, %):

| Dataset | Substitution | TCO40 |
|---|---:|---:|
| Argoverse 2 | +1.9 / +2.1 | +1.0 / +2.5 |
| ARKitScenes | −3.2 / +5.8 | −1.8 / −2.2 |
| KITTI | −4.2 / −2.8 | +9.1 / −20.4 |
| SceneNN | −12.2 / +13.4 | +22.0 / +19.5 |
| SUN3D | +4.6 / +13.9 | +24.9 / +22.7 |
| TUM RGB-D | −0.1 / +3.5 | +22.8 / +32.2 |

- **In this near-video regime, the camera priors explain none of TCO40's accuracy gain**, and about two-thirds of its completeness gain. On official 7-Scenes, the same baseline explains 62–70% of the accuracy gain.
- The scale rule makes no difference here: all three agree within 0.2 points. That fits the absence of misregistered views.
- Substitution beats TCO40 by more than 5% on 25 of 120 windows for accuracy and on 44 of 120 for completeness.
- The geometric mean of per-window ratios gives the same picture. The equal-dataset accuracy ratio is 1.024 for substitution against 0.868 for TCO40, and the completeness ratio is 0.925 against 0.899 (`six120_substitution_summary.json`).

## 4. Camera disagreement and gating

Per-window features of frozen VGGT's recovered cameras against the supplied ones, for the 18 official recordings and the 120 SIX120 windows (`gate_rows.json`).

| Benchmark | Median camera spread | Median worst pairwise rotation error | TCO40 / frozen accuracy (geometric mean) | Spearman ρ, trajectory disagreement vs gain |
|---|---:|---:|---:|---:|
| Official 7-Scenes | 0.82 m | 6.75° | 0.570 | −0.67 |
| TUM RGB-D | 0.09 m | 0.73° | 0.717 | −0.04 |
| SceneNN | 0.06 m | 0.67° | 0.812 | −0.25 |
| SUN3D | 0.07 m | 1.27° | 0.814 | +0.46 |
| KITTI | 1.44 m | 0.22° | 0.866 | 0.00 |
| Argoverse 2 | 2.12 m | 0.52° | 0.978 | −0.32 |
| ARKitScenes | 0.07 m | 0.68° | 1.019 | +0.20 |

TCO40 here is the learning-rate 3e-4 arm of `results/tco_six120_a40_v1`. A negative ρ means more disagreement goes with a bigger gain.

- In the near-video SIX120 windows, frozen VGGT's cameras are already within about 1° of the supplied ones, and camera disagreement does not predict TCO40's gain.
- Gating on rotation disagreement does not help. Adapting only the half of the windows with the highest disagreement gives an equal-dataset accuracy ratio of 0.937, against 0.868 for always adapting (0.922 against 0.837 without ARKitScenes).

## Files

| Script → output | What it is |
|---|---|
| `gate_analysis_2026_12_09.py` → `gate_rows.json` | DLT camera recovery, disagreement features, correlations and the gating replay |
| `frozen_supplied_2026-12-09.py` → `frozen_supplied_rows.json` | 7-Scenes substitution with the centre-fit scale, with supplied and with predicted intrinsics |
| `rotation_vs_translation_2026-12-09.py` → `rotation_vs_translation_rows.json` | 7-Scenes rotation/position split with least-squares alignment, plus full substitution with the pairwise scale |
| `rotation_vs_translation_robust_2026-12-10.py` → `rotation_vs_translation_robust_rows.json` | the same split with outlier-resistant alignment |
| `summarise_rotation_vs_translation.py` | the tables of sections 1 and 2 |
| `view_errors_2026-12-10.py` → `view_errors_rows.json` | per-view rotation and position errors of frozen VGGT on 7-Scenes |
| `scale_rules_2026-12-10.py` → `scale_rules_rows.json` | both scale rules against the ground-truth depth scale |
| `rt_oracle_scale_2026-12-10.py` → `rt_oracle_scale_rows.json` | 7-Scenes substitution with the ground-truth depth scale (bound) |
| `six120_substitution_2026-12-10.py` → `six120_substitution_rows.json`, `six120_substitution_parity.json` | SIX120 substitution, with a per-window parity re-score |
| `summarise_six120_substitution.py` → `six120_substitution_summary.json` | the per-dataset tables of section 3 |

Scores are in metres in the 7-Scenes files (`Acc-mean`, `Comp-mean`) and in millimetres in the SIX120 files (`accuracy_mm`, `completeness_mm`), following the source benchmarks.

## Reproducing

- **Environment:** the repository's pinned scorer environment (numpy 2.1.2, scipy 1.15.2, open3d 0.19.0). Torch is not needed: point colours, its only use in the SIX120 scorer, do not enter the metrics.
- **Inputs:** set `TCO_REPO` to a checkout that contains the ignored inputs `data/official_7scenes_v1` and `third_party/TCO` at the pinned revision. By default, the scripts use the checkout they sit in.
- **Stored predictions** are read from `E:/ResearchData/TCO/runs/tco_official_7scenes_vggt_both_v1` and `E:/ResearchData/TCO/runs/tco_six120_a40_v1/jobs`, and SIX120 packets from `E:/ResearchData/TCO/preparation/tco_six120_v1`, as elsewhere in this repository.
- **Parity checks:**
  - 7-Scenes: rebuilding the frozen readout from the recovered cameras and re-scoring it reproduces the published scores on every recording, 47.49 / 57.93 mm on average, with the largest difference below 10⁻¹⁰ mm (`frozen_supplied_rows.json`, keys `pub_frozen` and `frozen_depth_pred_cam`);
  - SIX120: re-scoring the published frozen depth readout reproduces all 120 published window scores to 0.0000 mm (`frozen_rescore` against `frozen_published` in `six120_substitution_rows.json`), and the repository-style aggregation reproduces the published TCO gains exactly;
  - rerunning `view_errors_2026-12-10.py` and `scale_rules_2026-12-10.py` from this folder reproduces their JSON byte for byte.

## Caveats

- No GPU runs. Whether TCO with a rotation-only prior can re-solve a misregistered view's position is not tested here.
- TCO numbers are the published single-seed runs. This repository has shown that same-seed repeats can differ widely on hard recordings (office/seq-07: 21 vs 184 mm at ten updates).
- The supplied poses act as perfect priors. Real sensors are noisier.
- The ground-truth-scale bound is a median depth ratio, not the best scale for the metric. On stairs/seq-01 it scores worse than the pairwise rule.
