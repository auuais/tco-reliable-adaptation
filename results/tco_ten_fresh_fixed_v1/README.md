# Fixed ten-step fresh comparison — prepared, not launched

This independent registration directly tests the named PackedStorage10 candidate against Full10 after the user abandoned forty-step testing. The older nomination study remains intact. No forty-update arm exists in this queue. These inputs have geometry/intake audits, but no scientific model completion receipt was found for any of the twelve exact slugs in local `reports/` or `results/`; the old confirmation model/score directories are absent. No fresh scientific score has been opened by this preparation.

[Frozen registration](../../manifests/tco_ten_fresh_fixed_v1.json) · [Read-only runtime/packet preflight](preflight.json) · [Thin launcher reusing historical workers and scoring escrow](../../scripts/run_tco_ten_fresh_fixed.py)

There are 72 predefined jobs: six ARKitScenes visits plus six Hypersim scenes, seeds 7/77/777, Full10 and PackedStorage10. The primary readout uses supplied cameras and each arm's final scale; native is separate. Both arms use ten actual Adam updates, LR 0.0003, rank4/alpha16, identical five inputs and initialization seed. Existing workers capture synchronized warm/cold time, peak allocated/reserved, actual update counts, CUDA allocator retries and model hashes. Allocation cap is 8,960 MiB (8.75 GiB).

Preparation verified all 24 model/reference packet SHA-256 values; model NPZ keys are exactly images/extrs/intrs. Runtime matches Docker image `541dd1e09a32…`, checkpoint `f164acf60724…`, upstream TCO `653873338777…` and the registered interface patch. The pinned historical stack is Torch2.7.1+cu128/CUDA12.8 and the same compiled renderer. Model containers use network none and mount only code, checkpoint, one model packet, owned case and extension cache; no reference packet or preparation root is mounted. Local data remains on the existing preparation drive.

First pair is fixed: ARKit visit381879/video41159519, seed7, Full10 then PackedStorage10. It is a feasibility test only. Full10 could stall: three original ten-step ordinary cases missed their deadlines. Each process has one occupied600s opportunity and no retry. Creation/validation time and a30s cleanup reserve are subtracted before attachment. Actual occupancy and any termination/cleanup overrun are preserved separately; an overrun must be reported as a missed600s opportunity even if model output exists. Failure geometry remains missing, without outcome-based queue changes.

Verified preparation command (no model or score launch):

```powershell
python -B scripts/run_tco_ten_fresh_fixed.py verify
```

**Awaiting explicit lead go and a quiet host.** The bounded first-pair command, only after that go and a current quota check greater than1%, is:

```powershell
python -B -u scripts/run_tco_ten_fresh_fixed.py run --limit 2 --lead-go --quota-remaining-percent 5
```

Replace5 with the actual remaining weekly percentage; at or below1 do not launch. The host lock and quiet-container check also apply. A `reports/tco_ten_fresh_fixed_v1/PAUSE` file stops subsequent cases. No RunPod or paid compute is authorized. Do not automatically continue after the first pair without the lead's instruction.

All72 jobs across both cohorts must be terminal before `seal`; commit the global prediction manifest before `score`. The reused scorer independently verifies a predefined representative per arm/dataset. Keep the datasets separate, show missing cases and native versus supplied readouts, and use paired site/seed analysis. No generalization conclusion follows from the first pair. Current model launches:0; scoring launches:0.
