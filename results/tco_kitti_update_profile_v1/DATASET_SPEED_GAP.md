# Why the ten-update speedup varies across datasets

At 154 × 518, KITTI saved 21.89% of warm time in the historical paired panel, close to 21.19% in the later clean profile of three KITTI windows. The five 392 × 518 datasets saved 50.06–59.06% in the registered paired comparisons. Every selected Full10 run at 392 × 518 recorded allocator retries. PackedStorage recorded zero retries in all 120 selected runs, as did both methods at the smaller KITTI raster. Raster and retry status covary across these datasets, so this comparison cannot identify the timing effect of retries separately.

The model uses 14 × 14 image patches. KITTI has 407 patches per view and the larger raster has 1,036. In the later KITTI profile, PackedStorage10 saved a median 3.56 seconds in parameter restoration across the three clean pairs. That fixed saving is paid once per scene. [Later KITTI profile](README.md)

## Final matched runs by dataset

The panel takes the earliest complete same-pass triplet for each window (77 first pass, 41 registered recovery, 2 completion-only). Clock and memory cells show Full10 / PackedStorage10. Times are native warm medians across windows. Savings are the registered paired geometric estimates. TUM windows are grouped within recordings and recordings within physical sites. The 48.60% aggregate weights datasets equally.

| Dataset | Model H × W | Pairs | Warm median s | Paired warm savings | Peak allocated GiB | Peak reserved GiB | Runs with retries (total retries) | First-pass timeouts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Argoverse 2 | 392 × 518 | 20 | 43.56 / 22.47 | 52.91% | 7.822 / 6.103 | 8.449–8.666 / 7.068–7.205 | 20 (91) / 0 (0) | 6 / 0 |
| ARKitScenes | 392 × 518 | 20 | 34.26 / 22.48 | 50.81% | 7.822 / 6.103 | 8.449–8.746 / 7.146–7.225 | 20 (100) / 0 (0) | 11 / 0 |
| KITTI | 154 × 518 | 20 | 18.64 / 14.56 | 21.89% | 6.374 / 5.248 | 6.504–6.543 / 5.371–5.391 | 0 (0) / 0 (0) | 0 / 0 |
| SceneNN | 392 × 518 | 20 | 55.45 / 22.58 | 59.06% | 7.822 / 6.103 | 8.469–8.727 / 7.127–7.264 | 20 (108) / 0 (0) | 9 / 0 |
| SUN3D | 392 × 518 | 20 | 36.82 / 22.53 | 50.06% | 7.822 / 6.103 | 8.471–8.668 / 7.107–7.225 | 20 (74) / 0 (0) | 12 / 0 |
| TUM RGB-D | 392 × 518 | 20 | 36.26 / 22.34 | 50.17% | 7.822 / 6.103 | 8.469–8.668 / 7.127–7.225 | 20 (100) / 0 (0) | 5 / 0 |

Peak allocated is live PyTorch memory. Peak reserved is the allocator reservation and is shown as a range where it varied. Timeout counts are from the original 20 scheduled windows per arm in each dataset, including windows later recovered.

## Retry groups at 392 × 518

Across the 100 large-raster pairs, warm medians were 41.91 / 22.49 s and the median paired saving was 19.89 s. At KITTI's smaller raster, the median paired saving was 4.16 s. Retry groups are descriptive window-weighted summaries of completed receipts. Warm time does not increase monotonically across the groups.

| Full10 retries | Pairs | Warm median s, Full / Packed | Paired warm savings |
| --- | --- | --- | --- |
| 1–2 | 18 | 36.11 / 22.21 | 48.29% |
| 3–5 | 40 | 51.80 / 22.51 | 56.62% |
| 6–9 | 42 | 37.67 / 22.52 | 51.62% |

## Resolution and headroom follow-up

Cross two model rasters with two allocator headroom settings on each of the same five-view inputs, with camera intrinsics adjusted consistently to the input raster. Pair Full10 with PackedStorage10 within each cell and alternate launch order. Measure warm time, retries, peak allocation and reservation, and completion. Score supplied-camera geometry against the same reference support at 10 actual updates to check the speed–quality tradeoff. For a separate shape-versus-content check across windows, preserve native aspect ratios, recalibrate intrinsics to the model raster, and match patch counts across raster shapes within a prespecified tolerance.

## Reproduce

The script reads the public first-pass rows, public recovery rows, and public completion ledger using the selected-pass map. It requires only Python's standard library. [First-pass intervals](../tco_six120_v1/public/report.md) · [Example public counters](../tco_six120_v1/public/kitti.json) · [Example recovery counters](../tco_six120_v1/public/recovery/argoverse2.json) · [Completion ledger](../tco_six120_v1/public/completion.json) · [Selected-pass map](../tco_six120_v1/independent_completion_sensitivity.json) · [Later KITTI profile](README.md)

```powershell
python -X utf8 scripts/report_tco_kitti_speed_gap.py --write
```
