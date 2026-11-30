# RTX 3090 checks for five fresh Full10 timeouts

The [recovery registration](../manifests/tco_ten_fresh_rtx3090_recovery_v1.json) selects the five Full10 timeouts in the [sealed RTX 3080 ledger](../results/tco_ten_fresh_fixed_v1/sealed_model_predictions.json). The order, five-view model inputs, frames, cameras, seed, ten Adam updates and all 384 adapter tensors follow the original case. The RTX 3090 uses a 20 GiB allocation ceiling and one 210-second occupied opportunity per case. The original 72-arm ledger retains its 8.75 GiB cap, 600-second opportunities and timeout outcomes. Evaluate the recovered geometry as hardware and headroom sensitivity and report rental timing and memory separately.

## Workstation preparation

Run `python -B scripts/prepare_tco_ten_fresh_3090.py` from the repository root. It verifies the primary seal and archived timeout receipts, then builds and reopens a model-only archive. The packet contains only the five registered RGB and camera files, pinned code and compiled SM86 renderer. Reference surfaces stay on the workstation. The retained RTX 3090 is expected to have the exact checkpoint and runtime. The historical bootstrap is available as a hash-verified fallback if the retained environment fails verification.

## Approved rental operation

Record the provider's paid start and all-in running rate before admission. Use the provider-confirmed endpoint, existing local identity and any matching pinned SSH host key. An endpoint confirmed by the provider can be pinned on first use with SSH's `accept-new` mode. If a known endpoint offers a changed key, verify the offered fingerprint through the provider's authenticated console before trusting it. The local collector attaches only to an already-running pod, arms the independent weekly reserve lease and checks for a physical RTX 3090. It stops admissions at 1% weekly reserve and requires enough lease time for a full case and collection. Each fresh process is limited to 210 occupied seconds, including per-case validation and cleanup. The collector returns each case separately with checksums and requests shutdown after collection. The lease also requests shutdown at the deadline or if its workstation heartbeat expires. Verify the stopped state and actual charges in the provider console.

```powershell
python -B -u scripts/operate_tco_ten_fresh_3090.py `
  --transfer <TRANSFER_JSON> --host <SSH_HOST> --port <SSH_PORT> --pod-id <POD_ID> `
  --paid-start-epoch <PAID_START_UTC_EPOCH> --deadline <STOP_UTC_EPOCH> --all-in-hourly-usd <HOURLY_QUOTE>
```

The deadline must fall at most 38 minutes after paid start. At the $0.51 hourly ceiling, a 40-minute interval including two minutes for shutdown costs $0.34. Confirm the rate includes any running storage component and record any ongoing stopped-volume charge separately. A fresh runtime or 5 GB checkpoint download can consume the work interval. The lease still applies when setup takes longer than planned.

## Returned evidence

The collector saves the raw archives and session receipt under `reports/tco_ten_fresh_fixed_v1/rtx3090_recovery/sessions/<session>`. Verify provider stop independently, then import the returned evidence and score the native and final supplied readouts on the workstation. Retain any timeout, failure or uncollected case in the session ledger. Keep the recovery surface results under `results/tco_ten_fresh_fixed_v1/rtx3090_recovery/<session>`.

## A40 and Ada recovery profiles

The [CUDA recovery registration](../manifests/tco_ten_fresh_cuda_recovery_v1.json) uses the same five cases and keeps the returned geometry in a separate hardware namespace. Prepare the exact provider-confirmed device with `python -B scripts/prepare_tco_ten_fresh_cuda_recovery.py --gpu "NVIDIA A40"`, then use `scripts/operate_tco_ten_fresh_cuda_recovery.py` with the same collector arguments. The collector binds the named device, compute capability, visible memory and an on-device 2DGS forward and backward probe before admitting any model. It preserves the probe hash with its session receipt.

The signed renderer contains 20 SM86 cubins. SM86 devices use those cubins directly. For SM89 devices the collector checks CUDA's Ampere-to-Ada binary compatibility with the same synchronized renderer probe. The A40 and SM89 profiles keep the 20 GiB allocation ceiling and the 210-second occupied opportunity. [NVIDIA Ada compatibility guide](https://docs.nvidia.com/cuda/ada-compatibility-guide/)
