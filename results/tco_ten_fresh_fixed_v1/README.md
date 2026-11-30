# Fixed ten-step fresh comparison

This independent registration directly tests the named PackedStorage10 candidate against Full10 after the user abandoned forty-step testing. The older nomination study remains intact. No forty-update arm exists in this queue. These inputs have geometry/intake audits, but no scientific model completion receipt was found for any of the twelve exact slugs in local `reports/` or `results/`; the old confirmation model/score directories are absent. No fresh scientific score has been opened by this preparation.

[Frozen registration](../../manifests/tco_ten_fresh_fixed_v1.json) · [Read-only runtime/packet preflight](preflight.json) · [Thin launcher reusing historical workers and scoring escrow](../../scripts/run_tco_ten_fresh_fixed.py)

There are 72 predefined jobs: six ARKitScenes visits plus six Hypersim scenes, seeds 7/77/777, Full10 and PackedStorage10. The primary readout uses supplied cameras and each arm's final scale; native is separate. Both arms use ten actual Adam updates, LR 0.0003, rank4/alpha16, identical five inputs and initialization seed. Existing workers capture synchronized warm/cold time, peak allocated/reserved, actual update counts, CUDA allocator retries and model hashes. Allocation cap is 8,960 MiB (8.75 GiB).

Preparation verified all 24 model and reference packet SHA-256 values. Model NPZ keys are exactly images, extrs and intrs. Runtime matches Docker image `541dd1e09a32…`, checkpoint `f164acf60724…`, upstream TCO `653873338777…` and the registered interface patch. The pinned historical stack is Torch 2.7.1+cu128, CUDA 12.8 and the same compiled renderer. Offline model containers mount code, the checkpoint, one model packet, their own case and the extension cache. Local data remains on the preparation drive.

First pair is fixed: ARKit visit381879/video41159519, seed7, Full10 then PackedStorage10. It is a feasibility test only. Full10 could stall: three original ten-step ordinary cases missed their deadlines. Each process has one occupied600s opportunity and no retry. Creation/validation time and a30s cleanup reserve are subtracted before attachment. Actual occupancy and any termination/cleanup overrun are preserved separately; an overrun must be reported as a missed600s opportunity even if model output exists. Failure geometry remains missing, without outcome-based queue changes.

After lead approval and with the local host quiet, run the signed feasibility pair and verify its terminal receipts.

```powershell
python -B -u scripts/run_tco_ten_fresh_guarded.py run --lead-go --limit 2
python -B -u scripts/run_tco_ten_fresh_guarded.py first-pair
```

After the lead approves continuation, admit the remaining signed cases in order.

```powershell
python -B -u scripts/run_tco_ten_fresh_guarded.py run --lead-go
```

The launcher holds the local host lock, checks for competing containers, and reads the live weekly quota before each admission and during each active job. It stops admissions at or below 1% weekly quota or when `reports/tco_ten_fresh_fixed_v1/PAUSE` exists. Restarts skip jobs with terminal receipts. Compute runs on the local RTX 3080.

Seal all 72 terminal receipts across both cohorts, then commit the global prediction manifest before running the CPU scorer.

```powershell
python -B -u scripts/run_tco_ten_fresh_guarded.py seal
git add -- results/tco_ten_fresh_fixed_v1/sealed_model_predictions.json
git commit -m "Seal fixed ten-step prediction hashes and deadlines"
python -B -u scripts/run_tco_ten_fresh_guarded.py score
```

The seal includes occupied time and any deadline overrun for each case. The CPU scorer uses in-deadline model outputs and independently verifies a predefined representative per arm and dataset. Analyze each dataset separately using paired sites and seeds, with missing cases and both camera readouts visible. The first pair is a feasibility check.
