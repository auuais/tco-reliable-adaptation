# Do the supplied cameras agree with the input photographs?

On Courtyard, the supplied cameras fit independent RGB matches more closely than frozen VGGT’s cameras in the view pairs we could check. The link between two groups of cameras remains weakly observed. The two forty-step seeds available at this audit used identical inputs and calibration, yet ordinary TCO’s supplied-camera accuracy error changed from 493.51 to 159.53 mm and the optimized method’s from 974.88 to 181.12 mm. A fixed calibration error alone cannot account for this seed dependence. [Surface errors against ground truth and frozen VGGT](../forty_step/frozen/baselines_06.md)

We matched SIFT descriptors in both directions on the exact five input rasters, before applying any camera or ground-truth geometry. A corresponding image point should lie close to the epipolar line predicted by the two cameras. We measured the square root of the Sampson distance in processed-image pixels. Smaller is better. The table gives each qualifying image pair equal weight and reports the median of its median residuals. The shuffled column pairs the same points with incorrect partners.

| Scene | Pairs with ≥12 matches, of 10 | Matches analyzed | Supplied cameras (px) | Frozen VGGT cameras (px) | Shuffled, supplied cameras (px) |
|---|---:|---:|---:|---:|---:|
| Courtyard | 5 | 282 | 1.28 | 5.51 | 37.97 |
| Electro | 3 | 96 | 0.70 | 1.27 | 36.78 |
| Chess | 10 | 453 | 3.98 | 1.65 | 40.49 |
| Fire | 10 | 364 | 7.50 | 0.96 | 48.95 |
| Office, 7-Scenes | 1 | 20 | 1.30 | 0.98 | 51.03 |

Courtyard’s strongest matches were within its two groups. Frames 0–5 had 136 matches and a 0.04 px median residual with supplied cameras. Frames 15–20 had 39 matches and a 0.25 px median. The bridge between frames 10 and 15 had only 16 descriptor matches. None lay within 1 px of the supplied epipolar constraint, and the median residual was 71.76 px. Frozen VGGT also gave a large 60.72 px residual on that bridge. These raw correspondences do not establish its true camera displacement. Neither the publisher’s selected feature tracks nor the sampled cross-view reference depths connected these groups. Absolute metric scale is unobservable from epipolar residuals. [All five windows and individual pairs](rgb_feature_consistency.json) · [Publisher tracks and reference-depth overlap](../reference_camera/README.md)

The camera issue differs by dataset. In Chess and Fire, frozen VGGT's cameras gave smaller image residuals than the supplied calibration. The 7-Scenes capture lacked measured RGB–depth calibration, and our inherited preprocessing uses different nominal focal lengths for depth registration and reconstruction. Raw SIFT matches include possible false correspondences. These results support a controlled test of camera calibration on those rooms. Office supplied only one qualifying pair. [Original dataset description](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) · [Audit of intrinsics and camera frames](../reference_camera/README.md)

For Courtyard, the direct depth check is more discriminating. Before placing any pixels in world coordinates, the optimized seed-17 model overestimated depth for frames 0, 5, and 10 and underestimated it for frames 15 and 20. With one common starting scale, mean absolute depth error was 2,054 mm for the optimized model and 1,240 mm for standard TCO. A separate ground-truth-fitted scale per view reduced these to 124 and 112 mm. That fit is an explanatory diagnostic using the answer key. Any deployable correction must infer scale from information available at test time. [Per-view depth and camera audit](README.md)
