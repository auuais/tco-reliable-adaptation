# Four-case RTX 3090 or A40 pilot

The question is whether the compound ten-update method retains its memory and speed advantage when the card has more physical headroom. Both arms retain the 8,960 MiB allocator cap. The four exposed trials cannot resolve missing RTX 3080 measurements or establish held-out accuracy. [Registered cases and runtime](../manifests/tco_frontier_portability_v1.json)

## When the session is worth buying

Finish the local long-deadline comparisons first. If the available local evidence still leaves hardware-dependent stalls or speed uncertain, use one SM86 RTX 3090 or A40, with the live balance, complete running rate, storage terms and absolute session ceiling checked before starting. At a hypothetical all-in rate of $0.60/hour, 35 billed minutes cost $0.35. Setup, transfer and shutdown consume this time. Prior rates and balances cannot establish a current quote.

| Needed on a cold machine | Size | Source |
|---|---:|---|
| Two exposed RGB/camera packets, code and exact local renderer | 9,837,469 bytes | Locally prepared content-addressed archive and private transfer receipt |
| Pinned full Linux wheel/deb delta | 726,582,988 bytes | Local `cloud/tco_runtime.tar.gz`; its SHA-256 is in the bootstrap script |
| VGGT weights and configuration | 5,026,367,224 + 62 bytes | Local verified checkpoint or the pinned public VGGT revision |
| Expected returned predictions for four completed jobs | About 190 MB | Estimate from completed five-view Fire and Courtyard jobs; retain all emitted files |

The 5.763 GB incoming total would take **30.7 minutes at 25 Mbit/s** or **7.7 minutes at 100 Mbit/s** before protocol overhead. The 67.3 MB historical core delta omits wheels and needs additional downloads. One earlier deployment took 211 seconds to reach SSH. Its archival dependency installation record from another session measured 35.25 seconds after arrival. Image startup, input and output transfer, model loading and stop confirmation add time. A verified checkpoint on the particular running volume, or a fast direct checkpoint fetch from the publisher, changes this calculation. The live throughput and cache state require verification.

In a workstation check, the pinned public checkpoint URL returned HTTP 206 without credentials. Bytes 0–65,535 matched the same range of the local file. The advertised length was 5,026,367,224 bytes, and the publisher's file metadata listed the expected whole-file SHA-256. A future rental can fetch directly from the publisher to avoid uploading the 5 GB checkpoint from the workstation. The range check measured availability from this workstation only. Verify the complete download by hash before a trial. [Pinned publisher revision](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9)

For a 35-minute budget, a workable plan is to reach model readiness by minute 10, allow up to 4 minutes wall time for each of four workers, and reserve the remaining 9 minutes for copying, checks and shutdown. Start only if a quoted session can cover the plan with margin. If the cold transfer would use up the work interval, keep the allocation for a later test. Do not spend time fetching full datasets or reference surfaces.

## Prepare on the workstation

1. Run `python -B scripts/prepare_tco_frontier_portability.py`. Keep the named archive and `transfer.json` from `reports/tco_frontier_v1/portability`. Record their SHA-256 hashes separately before transfer. The script verifies every archive entry and rehearses the exact renderer import.
2. Run `./scripts/rehearse_tco_frontier_portability.ps1` on Windows when the local host has an untimed CPU slot. It uses the cached stock rental image by digest, with one CPU, 3 GiB RAM and network disabled. It mounts code and renderer only, installs the complete historical delta, and loads both model workers. Its timestamped log stays in the private portability folder. The last line on success is a JSON preflight receipt.
3. For the transfer, stage the two pinned checkpoint files, the complete runtime archive, `install_cloud_runtime.py`, `bootstrap_tco_frontier_portability.py`, the pilot archive and its receipt. Weights are SHA-256 `f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e` and the configuration is `a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855`. The previous CUDA wheel has a different binary. The pilot loads the exact bundled SM86 shared object ahead of that wheel in each fresh process.

## Start, verify and stop a future approved session

Select the official archived base `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel@sha256:3d614dfd422b7e43647491cbf07d6acc516c032fc49c594a94afdebd52552fb9`. Record the live GPU and storage quote, balance observation, paid start time and expected stopped storage charge privately. Derive the independent stop deadline from the paid start, allowing provider stop latency before the monetary ceiling. Prior sessions also required operator oversight during startup, before SSH became reachable.

1. As soon as SSH is available, verify its host key and arm the existing workstation watcher in a separate terminal. Use the exact new pod identity and the agreed weekly reserve. The matching provider identity is read inside that pod. Wait for the watcher to print that the remote lease is armed. If this fails, request **Stop** for this allocation in the provider console and verify the resulting state. The historical first canonical attempt recorded an unarmed lease. [Local watcher](../scripts/weekly_pod_guard.py) · [Remote lease](../scripts/pod_lease.py)

   ```text
   python -B scripts/weekly_pod_guard.py --reserve RESERVE_PERCENT watch-pod --host SSH_HOST --port SSH_PORT --pod-id POD_ID --deadline UTC_EPOCH --identity KEY_PATH
   ```

2. Keep the workstation watcher alive during setup, trials and collection. Verify the uploaded pilot archive against its source receipt and extract into a new directory. Keep the full runtime archive intact. Start the bootstrap with the sole active matching lease directory. In the example, `/pilot` is the extracted bundle, `/incoming` has the two scripts, receipt and full runtime tarball, and `/weights` has the two checkpoint files. Read the expected transfer-receipt digest from the workstation.

   ```sh
   export PYTORCH_CUDA_ALLOC_CONF='garbage_collection_threshold:0.75,expandable_segments:True'
   export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
   python -B /incoming/bootstrap_tco_frontier_portability.py rental \
     --bundle /pilot --transfer /incoming/transfer.json --transfer-sha256 "$TRANSFER_SHA" \
     --runtime /incoming/tco_runtime.tar.gz --installer /incoming/install_cloud_runtime.py \
     --work /workspace/frontier-pilot-setup --checkpoint /weights \
     --pod-id "$POD_ID" --lease-dir "$LEASE_DIR" --deadline "$STOP_EPOCH"
   ```

   This validates the exact weight/configuration, each payload file, the runtime delta and installer. It loads both production workers and runs a small GPU warm-up at the common cap. Preserve `preflight.json`, the time, driver output and boot log. If setup consumes the working allowance, stop and record the jobs that did not start. On an empty volume the pinned public checkpoint can be obtained before setting `HF_HUB_OFFLINE` using `download_assets.py --checkpoint-only` at the archived VGGT revision. Pass the resulting checkpoint directory as `--checkpoint`. [Pinned checkpoint source](../scripts/download_assets.py)

3. In the registered order below, start each case once, in its own process. Create a new output root so earlier trials cannot be mistaken for current results. Apply the same predeclared wall timeout to all four workers and leave enough remaining lease time for collection and shutdown. The command includes model-loading time in its operational timeout. The scientific comparison uses same-GPU scene timers and worker peaks recorded inside the program.

   ```sh
   timeout --kill-after=10s 240s python -B /pilot/scripts/run_tco_frontier_portability.py \
     --bundle /pilot --checkpoint /weights --out /workspace/frontier-returned --case "$CASE_NUMBER"
   ```

   | Case | Returned directory under the output root |
   |---:|---|
   | 1 | `g_fire__seq-03_117_Full10` |
   | 2 | `ds_fire__seq-03_117_PackedStorage10` |
   | 3 | `ds_courtyard_117_PackedStorage10` |
   | 4 | `g_courtyard_117_Full10` |

4. After each worker, preserve and incrementally copy its stdout and outcome. For success, return `complete.json`, `prediction.npz` and `readouts.npz` from the corresponding directory, verifying the two file digests against the completion receipt. For failure, return `failed.json` with the exact job `id`, integer `case_number`, a `status` of `timeout`, `oom`, `error` or `not_run`, and a human-readable `reason`. A generic failure or lost connection does not establish OOM. If the pod shuts down before collection, preserve the actual evidence on the workstation, identify which cases were observed to start, and distinguish unknown outcomes from jobs known never to have launched. Keep the raw attempted output outside the scored bundle if its integrity is incomplete. The two reference-backed surface scores are computed locally after the four outcomes are accounted for.
5. Touch the active lease directory's `stop` file once the artifacts have been collected, or sooner at the deadline. The in-pod guard polls every two seconds and retries provider stop requests. It requests a stop at its monotonic deadline or after 120 seconds without a heartbeat. API failure or an unreachable provider can delay actual shutdown. Confirm **Stopped** independently through the provider, record the timestamp, running charges and any ongoing storage. Stop manually if needed. An accepted API request or a disconnected shell does not prove billing has stopped. Verify backup copies and keep actual session accounting separate from model receipts.
