# Speed at 10 and 40 updates on identical windows

Warm time is the native-output `scene_seconds` receipt clock. Each row tracks the same five-view input and seed across both horizons. The table reports arm medians and medians of per-window differences separately. Percentage savings use within-window PackedStorage/NativeTCO ratios on a log scale. Windows receive equal weight within recordings, recordings within sites, sites within datasets and datasets within the aggregate. Pooled medians and counts are window-weighted.

| Cohort | Pairs | Native 10 → 40 s | Packed 10 → 40 s | Paired growth s, Native / Packed | Median paired saving s, 10 → 40 | Weighted warm saving, 10 → 40 | Change | 40 faster, Native / Packed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Argoverse 2 | 20 | 43.56 → 74.00 | 22.47 → 68.46 | +30.34 / +46.20 | 21.44 → 5.51 | 52.91% → 7.72% | -45.19 pp | 3 / 0 |
| ARKitScenes | 5 | 28.15 → 120.75 | 22.50 → 72.95 | +51.63 / +50.45 | 5.63 → 47.93 | 54.74% → 34.96% | -19.79 pp | 1 / 0 |
| KITTI | 20 | 18.64 → 45.44 | 14.56 → 41.53 | +26.65 / +27.20 | 4.16 → 3.97 | 21.89% → 8.28% | -13.62 pp | 0 / 0 |
| SceneNN | 14 | 55.45 → 75.28 | 22.98 → 68.86 | +23.55 / +46.60 | 33.33 → 6.30 | 58.47% → 12.90% | -45.57 pp | 3 / 0 |
| SUN3D | 20 | 36.82 → 75.69 | 22.53 → 68.25 | +36.22 / +45.73 | 14.39 → 7.45 | 50.06% → 10.19% | -39.87 pp | 3 / 0 |
| TUM RGB-D | 20 | 36.26 → 74.69 | 22.34 → 68.48 | +38.29 / +45.98 | 13.69 → 5.91 | 50.17% → 9.09% | -41.08 pp | 6 / 0 |
| Four complete cohorts | 80 | 32.84 → 73.68 | 22.28 → 68.18 | +27.55 / +45.64 | 10.55 → 5.46 | 45.00% → 8.83% | -36.17 pp | 12 / 0 |
| All shared selected windows | 99 | 35.02 → 74.18 | 22.36 → 68.35 | +27.46 / +45.75 | 12.74 → 5.72 | 49.19% → 14.47% | -34.72 pp | 16 / 0 |

## Allocation retries and selection

| Dataset | Native runs with retries at 10 → 40 (total retries) | 40 selected first / retry / completion-only | 40 without selected pair |
| --- | --- | --- | --- |
| Argoverse 2 | 20 (91) → 20 (381) | 0 / 20 / 0 | 0 |
| ARKitScenes | 5 (20) → 5 (90) | 0 / 1 / 4 | 15 |
| KITTI | 0 (0) → 0 (0) | 20 / 0 / 0 | 0 |
| SceneNN | 14 (72) → 14 (299) | 11 / 0 / 3 | 6 |
| SUN3D | 20 (74) → 20 (347) | 0 / 20 / 0 | 0 |
| TUM RGB-D | 20 (100) → 20 (472) | 20 / 0 / 0 | 0 |

All 217 PackedStorage40 launches recorded zero allocation retries or OOMs and compressed all 8,680 depth backward passes. This covers 120 first attempts, 69 retries and 28 completion-only launches, including windows whose native pair timed out. PackedStorage10 also had zero retries in the matched panel.

NativeTCO40 was faster than NativeTCO10 in 16 windows. The largest reversal was `sun3d__home_md__home_md_scan9_2012_sep_30__seq-01__0`, 138.63 → 71.77 s with 1 → 1 retries. The count of retries records no duration, and the separate attempts cannot distinguish allocator stalls from launch, host scheduling or other session effects. [SUN3D 10-step recovery](../tco_six120_v1/public/recovery/sun3d.json) · [SUN3D 40-step retry](../tco_six120_forty_v1/public/sun3d.json)

The denominator starts at 120 windows. The 40-step selection contributes 99 completed, scored pairs, leaving 15 ARKitScenes and 6 SceneNN windows outside the timing comparison. The 80-window subset uses four datasets with all 20 windows covered. It still includes 40 reversed-order retry pairs from Argoverse 2 and SUN3D. All figures describe selected successful runs. They exclude time spent on failed attempts. Both primary studies used a 210-second occupied budget, with distinct recovery schedules. [Ten-update selected passes](../tco_six120_v1/independent_completion_sensitivity.json) · [Forty-update attempt and selection ledger](../tco_six120_forty_v1/completion_only/public/attempts_and_selection.json) · [Completion-only coverage](../tco_six120_forty_v1/completion_only/public/report.md)

## Fresh clean KITTI check

Three identical drives ran all three horizons in the local profile. Clean warm clocks include initial and final work, adapter setup, flag restoration and native readout. The steady stream column uses the separate light traces and excludes updates 1, 3 and the final update.

| Updates | Native / Packed warm median s | Median paired saving s | Paired warm savings | Native / Packed steady stream median ms/update | Extra packed saving to match 10-step percentage |
| --- | --- | --- | --- | --- | --- |
| 10 | 18.85 / 15.30 | 3.56 | 21.19% | 902.9 / 825.6 | Reference |
| 20 | 27.73 / 23.53 | 3.88 | 14.70% | 924.6 / 914.7 | 89.88 ms/update (1.798 s/scene) |
| 40 | 46.29 / 41.43 | 3.30 | 7.66% | 911.3 / 896.7 | 154.82 ms/update (6.193 s/scene) |

The percentage advantage fell as the scene did more updates. The steady light traces give similar stream times in both arms. The profiling report separately measures parameter flag restoration as a once-per-scene saving. The last column is a planning target. It holds each native clock fixed and applies the same additional per-update saving to packed time on each drive until the paired warm ratio matches the 10-step value. [KITTI clean and traced clocks](README.md)

## Reproduce

The CPU reducer requires only Python's standard library.

```powershell
python -X utf8 scripts/report_tco_horizon_speed.py --write
```
