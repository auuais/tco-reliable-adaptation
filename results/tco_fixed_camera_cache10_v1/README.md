# Supplied camera and cached ten-update TCO study

The study is complete. See the [verdict](VERDICT.md), [archive replay](archive_analysis.md) and [RTX 3080 measurements](gpu_analysis.md).

Read the [execution handoff](../../docs/TCO_FIXED_CAMERA_CACHE10_SOL_HANDOFF.md) and [preregistered cases](../../manifests/tco_fixed_camera_cache10_v1.json). The archive compares reconstructions from the same saved depth through predicted and supplied cameras. The new local runs test that readout by itself and test fixed cameras during ten actual LoRA updates. The equal-update reference is the established all-24-stage TCO comparator, which uses its four required head inputs. All timed paths include production of the point map and its transfer to the host. The alternate supplied readout for an ordinary arm adds its measured isolated readout cost to the shared model time, with a warm allocator after the first readout. Resource results are specific to this RTX 3080 and the pinned stack.

Use the [archive runner](../../scripts/run_tco_fixed_camera_archive.py) first. Use the following commands from the repository root after archive verification.

```powershell
python -B -u scripts/run_tco_fixed_camera_archive.py run
python -B -S scripts/report_tco_fixed_camera_cache.py archive
python -B scripts/qualify_tco_fixed_camera.py fixture
python -B scripts/run_tco_fixed_camera_local.py engineering
python -B scripts/qualify_tco_fixed_camera.py verify
python -B scripts/run_tco_fixed_camera_local.py pilot
python -B scripts/run_tco_fixed_camera_local.py matrix
python -B scripts/run_tco_fixed_camera_local.py mechanism
python -B scripts/score_tco_fixed_camera.py
python -B -S scripts/report_tco_fixed_camera_cache.py gpu
python -B scripts/archive_tco_fixed_camera.py
```

The real three-way qualification recorded renderer-gradient drift and failed its initial strict equivalence check. The unchanged results are in [the initial audit](gpu_qualification_real_initial.json). The [supplemental registration](../../manifests/tco_fixed_camera_cache10_v1_vjp.json) repeated the uncached run, then supplied the exact signed depth, confidence and scale gradients from that run to all three implementations. It passed with identical LoRA gradients and fixed-rig point maps. To reproduce the supplemental check after the initial audit, use `python -B scripts/run_tco_fixed_camera_local.py vjp` and `python -B scripts/qualify_tco_fixed_camera_vjp.py verify`. The timed methods train through the actual renderer.

Add `--status` to the local launcher to check a batch. The model receives only one read-only RGB/camera packet. The CPU scorer separately verifies hashed outputs before loading the evaluation reference. The launcher keeps immutable attempts and supports a case-boundary pause with `reports/tco_fixed_camera_cache10_v1/PAUSE`. Archive and full-resolution prediction files are retained on the workstation and mirrored to its second disk. RunPod spend is USD 0.
