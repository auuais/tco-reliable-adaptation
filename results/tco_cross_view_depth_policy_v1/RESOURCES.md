# TCO40 resources and repeat sensitivity

All model executions used the local NVIDIA GeForce RTX 3080 with a 8,960 MiB allocation cap. Rental spend was **$0** in the registered study and packet ledger.

## Estimated post-checkpoint latency

Policy latency combines observed model stages with CPU readout and screening. The alternate estimate adds frozen native readout on adapt branches. Checkpoint loading, startup, file staging, device-to-host staging for the CPU decision, serialization and inter-process handoff are excluded. GPU peaks are sequential maxima from independent stage receipts. CPU memory is process high-water RSS.

| Cohort | Policy | Adaptations | Total s | Mean s | Median s | Alternate mean s | Max allocated / reserved MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| all | Always TCO40 | 16/16 | 7318.395 | 457.400 | 88.708 | 457.400 | 8009.7 / 8956.0 |
| all | Camera only | 0/16 | 53.518 | 3.345 | 3.163 | 3.345 | 6666.2 / 6912.0 |
| all | Camera plus depth | 12/16 | 4100.648 | 256.290 | 89.567 | 256.300 | 8009.7 / 8956.0 |
| hypersim | Always TCO40 | 12/12 | 1501.594 | 125.133 | 86.785 | 125.133 | 8009.7 / 8956.0 |
| hypersim | Camera only | 0/12 | 37.398 | 3.117 | 2.974 | 3.117 | 6666.2 / 6912.0 |
| hypersim | Camera plus depth | 9/12 | 1275.529 | 106.294 | 87.108 | 106.304 | 8009.7 / 8936.0 |
| arkitscenes | Always TCO40 | 4/4 | 5816.800 | 1454.200 | 1190.395 | 1454.200 | 8009.7 / 8956.0 |
| arkitscenes | Camera only | 0/4 | 16.120 | 4.030 | 4.079 | 4.030 | 6666.2 / 6912.0 |
| arkitscenes | Camera plus depth | 3/4 | 2825.119 | 706.280 | 507.782 | 706.288 | 8009.7 / 8956.0 |
| camera agreeing | Always TCO40 | 16/16 | 7318.395 | 457.400 | 88.708 | 457.400 | 8009.7 / 8956.0 |
| camera agreeing | Camera only | 0/16 | 53.518 | 3.345 | 3.163 | 3.345 | 6666.2 / 6912.0 |
| camera agreeing | Camera plus depth | 12/16 | 4100.648 | 256.290 | 89.567 | 256.300 | 8009.7 / 8956.0 |

Across all sites, camera plus depth changed estimated total time by +4047.129 s versus camera only and -3217.747 s versus always TCO40.

The camera decision took 0.416 ms on average. The depth feature ran on 16 sites and took 32.597 ms on average (21.641 ms median). Maximum observed CPU worker high-water RSS was 73.0 MiB immediately before decision computation, 75.6 MiB after decision computation and 1047.1 MiB after supplied-focal readout.

## Occupied local time

| Phase / method | First attempts | First attempt total / mean / median s | Watchdogs | Watchdog total s | Other failures | All attempt total s |
|---|---:|---:|---:|---:|---:|---:|
| primary / FrozenVGGT | 16 | 583.218 / 36.451 / 36.063 | 0 | 0.000 | 0 | 583.218 |
| primary / TCO40 | 16 | 7446.030 / 465.377 / 118.852 | 1 | 2700.625 | 0 | 10481.358 |
| repeat / TCO40 | 2 | 3864.516 / 1932.258 / 1932.258 | 0 | 0.000 | 0 | 3864.516 |

Watchdog durations include shutdown time and also count toward the applicable first-attempt or retry total. The attempt ledger records the timeout, last logged loss step and admitted receipt for each attempt.

Attempts occupied 248.82 minutes in total. Elapsed wall time was 250.16 minutes from first model start to final model termination and 250.66 minutes to the last CPU score timestamp. These elapsed intervals include gaps between processes.

## Independent repeats

The first two camera-agreeing sites in the locked source order were chosen from sealed frozen decisions. The original executions remain in the primary analysis.

| Site | Readout | Endpoint | Repeat minus primary, mm | Primary / repeat benefit vs frozen | Sign changed |
|---|---|---|---:|---:|---|
| hypersim__ai_024_002__cam_00 | TCO40Native | accuracy | +4.1351 | — | — |
| hypersim__ai_024_002__cam_00 | TCO40Native | completeness | +4.0688 | — | — |
| hypersim__ai_024_002__cam_00 | TCO40SuppliedFocal | accuracy | +4.2849 | -80.459% / -89.097% | no |
| hypersim__ai_024_002__cam_00 | TCO40SuppliedFocal | completeness | +4.6647 | -177.020% / -194.765% | no |
| hypersim__ai_026_002__cam_00 | TCO40Native | accuracy | +2.6605 | — | — |
| hypersim__ai_026_002__cam_00 | TCO40Native | completeness | +1.2557 | — | — |
| hypersim__ai_026_002__cam_00 | TCO40SuppliedFocal | accuracy | +3.1988 | -43.992% / -71.230% | no |
| hypersim__ai_026_002__cam_00 | TCO40SuppliedFocal | completeness | +1.5557 | -37.644% / -50.900% | no |

The repeated TCO40 shared model stage averaged 1898.060 s and CPU supplied-focal reprojection averaged 6.815 s.

| Site | Primary / repeated TCO40 shared model, s | Primary / repeated CPU focal readout, ms |
|---|---:|---:|
| hypersim__ai_024_002__cam_00 | 201.763 / 2164.032 | 8204.220 / 6911.789 |
| hypersim__ai_026_002__cam_00 | 78.875 / 1632.088 | 5929.544 / 6718.692 |

Each substitution keeps the original gate decisions and per-dataset adaptation budget. The values are the selected policy’s gains over the equal-budget random expectation, in percentage points. The denominator includes all camera-agreeing sites. The random upper tail is the fraction of assignments that match or exceed the selected gain.

| Substitution | Accuracy advantage | Accuracy random upper tail | Completeness advantage | Completeness random upper tail |
|---|---:|---:|---:|---:|
| primary | +2.6247 | 0.164 | +0.5107 | 0.236 |
| hypersim__ai_024_002__cam_00 | +2.5265 | 0.200 | +0.3090 | 0.236 |
| hypersim__ai_026_002__cam_00 | +4.0175 | 0.091 | +1.1886 | 0.236 |
| both_repeats | +3.9193 | 0.109 | +0.9869 | 0.236 |

[Resource and repeat evidence](resources.json)
