# Four methods on the same 12 exposed Full10 pairs

Each arm used ten updates and the supplied cameras. The percentages compare each method with ordinary ten-update TCO. Negative error changes and larger peak savings are favorable. Speedup is the reciprocal of the equal-room time ratio.

| Method | Accuracy error | Completeness error | Speedup | Peak live memory saved | Both error points within +5% | Both practical resource targets |
|---|---:|---:|---:|---:|:---:|:---:|
| Cache10 | +35.75% | +35.97% | 2.810× | 23.62% | No | Yes |
| Narrow | +30.27% | +29.52% | 2.796× | 21.79% | No | Yes |
| PackedDirect10 | -0.27% | -0.84% | 2.445× | 14.64% | Yes | No |
| PackedStorage10 | -0.36% | -0.63% | 2.659× | 22.02% | Yes | Yes |

**Methods meeting all four point targets:** PackedStorage10. The practical targets are a speedup of at least 1.25× and a peak-live saving of at least 20%.

**Nondominated on the four point estimates:** Cache10, Narrow, PackedDirect10, PackedStorage10. A method dominates another when it is at least as good on all four ratios and strictly better on at least one.

| One-sided 95% upper ratio versus Full10 | Accuracy error | Completeness error | Scene time | Peak live bytes |
|---|---:|---:|---:|---:|
| Cache10 | 1.9960 | 1.9902 | 0.6140 | 0.7640 |
| Narrow | 1.8135 | 1.8150 | 0.6017 | 0.7823 |
| PackedDirect10 | 1.0381 | 1.0502 | 0.7034 | 0.8561 |
| PackedStorage10 | 1.0408 | 1.0505 | 0.6175 | 0.7802 |

PackedStorage10's upper bounds correspond to +4.08% accuracy error and +5.05% completeness error. The latter narrowly crosses the 5% limit on these observed pairs.

Each room contributes equally. Within each room, compute the two arm medians over its available paired seeds before dividing. The one-sided bounds come from 10,000 paired room/seed bootstrap draws. A ratio of 1.05 is the error limit; 0.80 is the ratio corresponding to either practical resource target.

Three ordinary runs exhausted both 1,200-second attempts: Fire at seed 117 and Office at seeds 117 and 1017. Office contributes one observed seed, Fire two, and the other three rooms contribute three each. These bounds cover the five exposed rooms conditional on successful ordinary reconstruction. The missing surfaces and times limit inference about the full 15-case roster. A separate NumPy reduction reproduced all sixteen metric ratios.

[Per-room estimates, absolute units, matched rows and source hashes](comparison.json)
