# Does overlap in the input photographs affect Courtyard reconstruction?

The original five ETH3D Courtyard images split into two groups under our preregistered visibility test. Frame 10 and frame 15 share zero in-bounds publisher tracks. The remaining links across the two groups fail at least one of the track-count, spatial-coverage and parallax criteria. These observations establish weak feature support. A blank part of a textureless wall may still be visible in both photographs. [Selection policy](../manifests/tco_publisher_view_bridge_v1.json) · [Complete pairwise evidence and RGB identities](../results/tco_frontier_v1/publisher_view_bridge/input_only.json)

| Site | Original groups at 30 tracks | Smallest additions connecting all original views | Alternative five-view set in chronological order | Weakest link in that set |
| --- | --- | --- | --- | --- |
| Courtyard, 38 available images | 0/5/10 and 15/20 | 33 and 35. Ten of 528 candidate pairs connect the original groups. No single image suffices. | 0, 15, 20, 33, 35 | 69 tracks between 15 and 20 |
| Electro, 45 available images | 0/15, 5/20 and 10 | 1 and 13. Twenty-four of 780 candidate pairs connect the original groups. No single image suffices. | 0, 1, 10, 12, 20 | 80 tracks between 0 and 12 |

The rule requires at least 30 common feature tracks, observations in at least four cells of a 4×4 grid spanning two rows and columns in each image, and median ray parallax of at least one degree. Both proposed five-view sets remain connected at 15 and 60 tracks. Both disconnect at 100. Within Courtyard frames 0–20, none of 969 eligible five-image sets retaining endpoints connects the groups. Across all 38 images, 56 of 7,140 eligible sets connect. Electro has six connected alternatives among 153 eligible sets within the original span; its registered five-image set has zero common tracks on every consecutive pair. This separate scene limits how much one should infer from a disconnected feature graph alone.

## Stage A on the local RTX 3080

Courtyard keeps frames 0, 15 and 20 and swaps frames 5 and 10 for 33 and 35. Compare each 40-update method with itself across these two input windows. Separately compare PackedStorage40 against Full40 within each window. Two seeds, 17 and 117, have opposing arm orders. New opportunities have a single 600-second watchdog and 8.75 GiB allocation cap. The original Courtyard seed 17 had a 3,600-second opportunity. Both original arms at that seed finished inside 600 seconds. The model worker, five-view raster and local learning rate 0.0003 are identical. [Frozen frame selection](../manifests/tco_view_bridge_selection_v1.json) · [Signed launcher and four-case roster](../manifests/tco_frontier_connected_40step_jobs.json)

The primary score is supplied-camera, final-scale surface accuracy and completeness in millimetres on the **same 50,733 reference pixels**. For each reconstruction, fit one similarity transform and one rigid ICP using all three common frames. For every frame report its contribution to both directed distances against the common three-frame surface using that single fitted alignment. Native-camera and shared-starting-scale readouts are additional endpoints. Report full five-view distances separately. Those five-frame targets change with context and cannot establish a same-target improvement. Per-frame RGB, pose, intrinsic matrix, valid mask and XYZ surface were independently regenerated from publisher files and checked against the original packet. All values matched exactly on all three retained frames. [Separated packet hashes and source checks](../results/tco_frontier_v1/connected_context/packets.json)

The prospective context-benefit criterion requires both primary errors to fall for a method at both seeds. The same-window optimization criterion allows at most 5% higher error in either direction. Each release records attempts, timeouts, actual runtime and memory, verifies all 40 source permutations, and checks recalculated original five-frame distances against their previously published values to within 0.0001 mm. A single seed supports a pilot comparison. The selected photographs also change viewpoint, baseline, texture and the span of the sequence. A positive result would support an input-context effect at this exposed site. Generalization and the isolated effect of connectivity require a separate multi-site design.

### Reproduction and scoring

Run these from the repository root. The input-only graph needs the public ETH3D calibration files and locally prepared undistorted RGB for both sites. Packet preparation needs the original two signed Courtyard packets and the public distorted depth maps. It runs one image at a time, selecting just the native nearest-resize depth samples. Original-layer hashes and undistortion code version are recorded with the packets. The original Windows staging script differs from its Git blob only in the final line ending. To replay the exact published Windows byte hash on another checkout, load that Git blob and replace its last LF with CRLF before running it. Staging used 10.53 seconds of observed host wall time at below-normal priority. [ETH3D dataset documentation](https://www.eth3d.net/documentation)

```powershell
python -B scripts/audit_tco_publisher_view_bridge.py --publish
python -B scripts/prepare_tco_view_bridge_packets.py
python -B scripts/run_tco_frontier_connected_40step.py verify
python -B scripts/test_tco_view_bridge_context.py -v
```

At an allocated GPU boundary, the registered launcher can run one two-arm seed block at a time. Once both original and connected comparators for a seed are terminal and the original score release is committed, run its CPU release during a quiet window. Scoring uses the shared host lock, read-only model/reference mounts, network-disabled container and no GPU. It writes immutable per-model progress for recovery. Incomplete opportunities retain their terminal receipts without synthetic scores.

```powershell
python -B scripts/run_tco_frontier_connected_40step.py run --limit 2
python -B scripts/score_tco_view_bridge_context.py release --seed 17
python -B scripts/run_tco_frontier_connected_40step.py run --limit 2
python -B scripts/score_tco_view_bridge_context.py release --seed 117
```

The public output directory is `results/tco_frontier_v1/connected_context/`. The per-seed files are `shared_seed_17.json` and `shared_seed_117.json`; the second release also writes `shared_both_seeds.json` after verifying both evaluator identities. They can be versioned without publishing the raw images, reference surfaces or model predictions.
