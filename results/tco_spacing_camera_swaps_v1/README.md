# Which camera component helps saved TCO depth?

Replacing the predicted intrinsics recovered most of the TCO40 improvement at 224 × 294. Replacing poses alone left both mean reconstruction errors substantially above the frozen supplied-camera baseline. At 392 × 518 the available comparisons showed much smaller changes.

Each cell gives the mean percentage reduction in **accuracy error / completeness error** against frozen VGGT depth reconstructed with supplied cameras. Positive values mean lower error. All four readouts in each row use exactly the same saved TCO depths and windows.

| Raster | Depth source | Available windows | Native cameras | Supplied intrinsics | Supplied poses | Both supplied |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 224 × 294 | TCO10 | 12/12 | −83.90 / −126.14 | −1.55 / +10.67 | −79.28 / −124.78 | +3.51 / +13.30 |
| 224 × 294 | TCO40 | 12/12 | −49.57 / −65.66 | +18.15 / +24.04 | −48.80 / −64.46 | +19.17 / +24.18 |
| 392 × 518 | TCO10 | 7/12 | +1.75 / −2.30 | +1.72 / −2.21 | +2.02 / −0.58 | +1.98 / −0.64 |
| 392 × 518 | TCO40 | 3/12 | +0.95 / −0.14 | +1.03 / +0.12 | +2.41 / +0.08 | +2.48 / +0.42 |

At the smaller raster, TCO40 with supplied intrinsics beat the frozen supplied-camera baseline on both endpoints in 11/12 windows. Supplying both components did so in 10/12. Office at stride 20 still had 20.1% higher accuracy error with both components supplied. The three available full-resolution TCO40 cases were RedKitchen at stride 20 and Stairs at strides 20 and 80. Both resolutions use the original recording roster, seed and reference data. Controls reproduced the archived scores within 1.1 × 10⁻¹¹ mm. The CPU replay used no rental compute.

The [registration](../../docs/TCO_SPACING_CAMERA_SWAPS.md) defines the camera-derived depth scale that accompanies a pose swap. The [numerical report](RESULTS.md) includes every window, timeout, comparison with native TCO, and score parity check. The [figure](paired_camera_swap_gains.png) and [machine-readable results](results.json) accompany the report.

To replay from the original archived inputs and predictions on the project host, run `python -B scripts/run_tco_spacing_camera_swaps.py` from the repository root, followed by `python -B scripts/report_tco_spacing_camera_swaps.py --plot`. The first command uses the pinned CPU container and checks local source hashes. The second regenerates the tables and figure from sealed scores. The [source study](../tco_matched_spacing_v1/README.md) documents the individual GPU runs that produced the saved depths.
