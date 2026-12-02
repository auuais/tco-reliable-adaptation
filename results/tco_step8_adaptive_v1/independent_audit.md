# Independent step-eight audit

I reproduced all 20 live and shared gate decisions from checksum-verified step-eight depth and camera arrays. A separate NumPy implementation used direct relative world-to-camera transforms, bilinear depth lookup, and graph connectivity. Its scores agreed within 1.6 × 10⁻¹⁶ in fractional depth units. The sole live stop delivered exactly the depth and camera arrays used for its decision.

The worker checks agreement immediately after the eighth Adam update. A stop returns that readout to the native deployment finalizer, while a fallback runs updates nine and ten and the stock final readout. The shared diagnostic restores Python, NumPy, CPU and CUDA random states and checks tensor version counters for parameters, buffers, Adam state and patch tokens. The live warm timer includes the synchronized step-eight readout, transfer and CPU decision. A stop also avoids the stock final head’s intermediate point unprojection, which the deployment finalizer otherwise repeats. Archive writes enter occupied time.

| Site | Seed | Live decision, residual, pairs | Shared decision, residual, pairs |
| --- | ---: | --- | --- |
| 421372 | 7 | Continue, 0.5429%, 10 | Continue, 0.5231%, 10 |
| 421372 | 77 | Continue, 0.4244%, 10 | Continue, 0.4949%, 10 |
| 421378 | 7 | Continue, 0.6141%, 10 | Continue, 0.6224%, 10 |
| 421378 | 77 | Continue, 0.6476%, 10 | Continue, 0.5165%, 9 |
| 421380 | 7 | Continue, 0.5276%, 9 | Continue, 0.4997%, 9 |
| 421380 | 77 | Continue, 0.5483%, 9 | Continue, 0.5146%, 9 |
| 421383 | 7 | Stop, 0.3537%, 10 | Stop, 0.3534%, 10 |
| 421383 | 77 | Continue, 0.4004%, 10 | Stop, 0.3571%, 10 |
| Office | 7 | Continue, no score, 4 | Continue, no score, 4 |
| Office | 77 | Continue, no score, 4 | Continue, no score, 4 |

The score is the largest of the five per-view median reprojection residuals. At site 421383, view 5 set the score for both seeds. At seed 77 its pair with view 1 had a 0.3963% shared residual and a 0.4415% live residual, with about 74–80% bilateral overlap in both runs. All ten pairs stayed supported. The live score was 0.0004 percentage points above the 0.4000% cutoff. In all four Office archives, views 1, 2 and 5 formed one connected group and views 3 and 4 formed another. All six cross-group pairs had zero valid projected overlap in both directions, so Office continued to ten. Unconditional shared step eight on Office increased mean accuracy error by 7.083% and completeness error by 9.853%.

The independent arithmetic reproduced the following paired changes relative to the matched step-ten output. Positive error changes indicate worse geometry. Positive time savings indicate a faster adaptive run.

| Cohort | Shared accuracy | Shared completeness | Live accuracy | Live completeness | Live warm time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh | +0.022% | +0.201% | +0.879% | −0.870% | −0.294 s |
| Office | 0.000% | 0.000% | −0.331% | +1.139% | −1.300 s |

There were zero false stops among the two shared fresh stops and the one live fresh stop. All six continued fresh runs on the shared trajectories were within the error margin at step eight. The largest missed improvement was site 421372 seed 7. The worst view scored 0.5231% with all ten pairs supported, and the step-eight accuracy and completeness errors were 8.662% and 8.571% lower than at step ten. Three live fresh fallbacks exceeded +5% on at least one error on individual seeds. Both live runs at site 421378 continued to ten, and the site’s mean accuracy error was 10.551% higher than its independent step-ten control.

The sole live stop reduced accuracy error by 3.399% and completeness error by 1.749%, and saved 3.712 s. The full live check cost 0.505–0.538 s on fresh runs. All seven fresh fallbacks took longer than their controls, leaving the policy slower on average.
