# When did 40 TCO updates help a camera-agreeing site?

This CPU follow-up examines the 12 sites on which the registered frozen depth rule escalated. Four improved on both geometric errors and eight worsened on both. The comparison is the deployed choice between frozen VGGT with the supplied cameras and the TCO40 output with its native pose and principal point and the supplied focal lengths. The original 16-site outcomes were already public. All feature comparisons in this report are exploratory. [Original registered experiment](README.md) · [Site-level scores](SITES.md)

## What separates the groups

| Saved quantity | Four helpful adaptations | Eight harmful adaptations |
|---|---:|---:|
| Median frozen cross-view depth disagreement | 0.537% | 1.269% |
| Median number of supported view pairs, out of 10 | 10 | 10 |
| Median bilateral overlap across supported pairs, then across sites | 63.9% | 60.0% |
| Median camera rotation disagreement | 0.177° | 0.228° |
| Median paired change in accuracy error | 6.60% lower | 20.65% higher |
| Median paired change in completeness error | 5.19% lower | 31.88% higher |

The four wins were Hypersim `ai_033_002`, `ai_041_002`, `ai_044_004`, and ARKitScenes visit `434659`. For 28 of the 32 possible winner–loser comparisons, the winner had the smaller depth disagreement. The ordering was 16 of 18 within Hypersim and 2 of 2 within ARKitScenes. Only one real visit was a win. The 32 comparisons reuse the same 12 sites. Dropping one site at a time gave a rank AUC of 0.83–0.93 in the observed lower-is-better direction. This is a ranking of the win/loss label among triggered sites. The earlier report's rank correlation measured the *size* of the gain across all supported sites, a different question. [Feature definitions, case records and sensitivity](trigger_outcome_analysis.json)

Even with hindsight, retaining the depth-score interval from the smallest to the largest winner (0.4183% through 0.8367%, inclusive at unrounded values) keeps two losses. At 0.4722%, `ai_039_002` worsens by 28.47% accuracy and 31.40% completeness. At 0.5741%, `ai_034_002` worsens by 8.59% and 15.58%. The six selected runs together leave errors **0.24% and 1.42% higher** than camera-only across the original 16 sites. An upper veto can remove expensive mistakes, but a score near the winners' values is insufficient evidence to spend 40 updates. The two supported sites below the original cutoff also worsened when adapted. [Cutoff, assignments and outcomes](trigger_outcome_analysis.json)

![Twelve sites ordered by frozen disagreement, with paired changes in accuracy and completeness](trigger_outcomes.png)

## What the camera replay rules out

SOL reconstructed each saved TCO40 depth map again using the **full supplied camera rig**, the same poses and intrinsics as the frozen baseline. The CPU evaluator used the original reference masks and alignment. All 12 baseline scores reproduced within 0.0001 mm on both errors. **All four wins and all eight harms persisted** under this shared readout. Across the 12 triggers, adapted errors rose by 34.17% and 34.35% versus frozen. On the worst real visit, `434650`, accuracy / completeness went from 18.23 / 28.04 mm to 66.50 / 81.53 mm. Changing the final camera projection did not rescue this reconstruction. This replay kept the saved adaptation trajectory and estimated each model's depth-to-rig scale from its predicted camera baselines. [Full-rig replay and input hashes](trigger_fixed_rig.json) · [CPU renderer and scorer](../../scripts/score_tco_trigger_fixed_rig.py)

A stricter control held the **depth-to-camera scale** fixed as well. We divided each adapted five-view depth packet by its single median adapted-to-frozen axial-depth ratio, using all paired positive finite pixels before consulting the reference. Both outputs then used the frozen scale and the same supplied camera rig. Once again **all 12 classifications stayed the same**. Mean paired errors rose by 34.26% and 33.83% on the triggered sites. Even without `434650`, they rose by 13.46% and 18.89%. This places the persistent difference in the *relative structure of the saved depth maps*, which includes distortions between views and within each image. The replay cannot identify the training loss or parameter update that caused it. Reproduce with `python -B scripts/score_tco_trigger_fixed_rig.py --normalize-depth`. [Shared-camera, shared-scale results](trigger_normalized_fixed_rig.json)

The baseline choice also matters. Giving *both* models their native cameras resulted in five wins, six losses and one mixed outcome. Five sites reversed from a clear win to a clear loss or vice versa, all on Hypersim. Giving the frozen model its supplied cameras can itself change the size of the opportunity for TCO40. Hence the pre-update decision should predict whether adaptation beats the actual frozen, supplied-camera output. A comparison to frozen-native would answer a different question. [Four camera-readout combinations](trigger_camera_readouts.json)

## Independent image evidence

A second CPU analysis perturbed frozen depth in both directions by 0.05 in log depth (roughly 5%). It chose the direction using image patches in one neighboring view and checked whether it improved appearance agreement in another. Scores from frozen RGB, depth and cameras were saved before joining the public outcome labels. All 12 sites had support. TCO40 helped **one of three** sites with a positive RGB check and **three of nine** with a nonpositive check. Both groups had the same one-third success rate. Across these sites, some target pairs moved by a median of 44 pixels for the fixed perturbation. Occlusion, exposure, camera error and the size of the perturbation can all affect the measurement. This particular patch test supplies no reason to escalate. [CPU method, sealed scores and outcome replay](../tco_frozen_rgb_holdout_exploratory/README.md)

## Next RTX 3080 experiment

**Test whether the first update TCO would take points toward an independently observed image correspondence.** A large disagreement measures a problem. It does not tell us whether the optimizer will move the reconstruction toward a better solution. Use the following as a proposed local experiment. The December 14 sites are development cases for this proposal.

1. **Start with four known contrasts.** Use `ai_041_002` (helped) and `ai_039_002` (harmed), whose disagreement scores are 0.445% and 0.472%. Also use real visits `434659` (helped) and `434650` (harmed), at 0.837% and 0.918%. These test instrumentation, supported tracks, memory and timing. They cannot validate a newly designed decision rule. Include known geometry with an imposed depth bias as a sign and units check.
2. **Measure a direction before applying any weight update.** From the supplied cameras and five images, match textured landmarks across views. Require cycle consistency, adequate triangulation angle and spatial coverage. Use a fixed source group (frames 1, 3, 5) and two checking views (2, 4). The screening loss used to propose an update must exclude those two views' observations as supervision. All five RGB images may still be encoder inputs. Log this distinction. At the original weights compute the signed LoRA gradient on the source group and convert it to the displacement that the configured first Adam step would propose. No optimizer step is necessary.
3. **Compare the candidate against the actual skip output.** Let `V` be the robust pixel reprojection error of fixed RGB tracks in one checking view. Use supplied target cameras, the first camera as anchor and a camera-baseline scale. Keep the same valid track identities for every readout and charge missing projections. Evaluate the frozen full-rig output and the candidate readout at initialization. Apply this calculation separately to each checking view.

   ```text
   predicted advantage = V(frozen supplied) − V(candidate at initialization)
                        − dot(gradient of V for the candidate, proposed LoRA displacement)
   ```

   The first difference accounts for any change caused by switching cameras before learning. The dot product estimates whether TCO's proposed motion helps. Compute the gradient products sequentially to stay within the 8,960 MiB cap. On the engineering cases, check the sign with a small reversible finite difference and restore weights. A screening implementation that actually takes an optimizer step must be reported as a short adaptation probe.
4. **Freeze the decision before fresh data.** Set the correspondence/support requirements and a numerical margin from engineering controls. Require predicted improvement above that margin on *both* checking views to switch an originally depth-triggered site. Keep the camera-only choice when support fails. Include a score-only veto as a low-cost comparator. For example, retain the registered lower cutoff and veto disagreements above 0.90%. Label the upper cutoff as informed by the exposed sites. Also evaluate the original depth gate, camera-only and always TCO40.
5. **Use paired fresh sites to make the decision.** A practical first cohort is 16 five-view windows, targeting four unused Hypersim test prefixes and 12 distinct ARKitScenes visit groups, subject to a publisher and exposure audit before locking the roster. Use the same resolution, seed, optimizer, alignment, and 40-update endpoint as the registered study. Measure the pre-update decision first, then run the unchanged standard adaptation and frozen baseline on every enrolled site, including abstentions. Treat camera-agreeing sites as the primary subgroup and retain unsupported cases in that denominator. Disclose per-dataset results and missing outcomes. Record all screening passes, feature matching, memory, failed attempts, median time and mean time.
6. **Advance on geometric benefit.** Require lower site-paired mean accuracy *and* completeness error than camera-only and the inexpensive score veto, while beating selection of the same number of supported sites at random within each dataset. Report the number and magnitude of regressions over 5%, missed beneficial sites and leave-one-site-out sensitivity. For a compute-saving claim also require lower time than always TCO40 after charging the screen. A small or unsupported cohort remains inconclusive. RunPod budget for this proposal is $0.

## Reproduce the retrospective

The ranking, selector counts and hindsight interval reproduce from the public receipts alone.

```sh
python -B scripts/analyze_tco_depth_trigger_outcomes.py --output trigger_outcome_replay.json
```

The native-camera disagreement replay requires the archived predictions. The fixed-rig replay additionally requires the paired model/reference packets and the registered local Docker image. Both use CPU. The RGB diagnostic has its own two-stage replay so its frozen score can be reproduced separately from the outcome join. [Native-camera replay](../../scripts/analyze_tco_trigger_camera_readouts.py) · [Fixed-rig replay](../../scripts/score_tco_trigger_fixed_rig.py) · [RGB replay commands](../tco_frozen_rgb_holdout_exploratory/README.md)
