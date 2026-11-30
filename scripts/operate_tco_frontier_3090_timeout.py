"""Stage, run, retrieve, and request stop for an already started, SSH-confirmed RTX 3090."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time
from uuid import uuid4

from tco_final_ln_protocol import ROOT, read, seal, sha


PRIVATE = ROOT / "reports/tco_frontier_v1/rtx3090_timeout"
DEFAULT = PRIVATE / "631d1dc901032633/transfer.json"
DEPLOY = ROOT / "reports/tco_cloud_depth_pilot_20261128/deploy/pilot_deploy.tar"
BOOT_HASH = "5f837909da79c2f5763e6c3549b455ddeaff5798e54f0e15d7aefefb340d0453"
PILOT = "/workspace/tco-pilot"


def verify_archive(archive, case, device="NVIDIA GeForce RTX 3090", namespace="rtx3090_timeout"):
    with tarfile.open(archive) as tar:
        entries = {m.name.removeprefix("./"): m for m in tar if m.isfile()}
        if any("/" in n or n in ("", "..") for n in entries):
            raise ValueError("Unexpected file path in the case archive")
        terminal = json.load(tar.extractfile(entries["terminal.json"]))
        if terminal["id"] != case or terminal["status"] not in ("completed", "failed", "timeout"):
            raise ValueError("Unexpected cloud terminal")
        if terminal["status"] == "completed":
            data = tar.extractfile(entries["complete.json"]).read()
            model = json.loads(data)
            if (hashlib.sha256(data).hexdigest() != terminal["complete_sha256"] or model["id"] != case or
                    model["hardware_namespace"] != namespace or model["runtime"]["gpu"] != device):
                raise ValueError("Completed output differs from cloud receipt")
            for name, digest in (("prediction.npz", model["predictions_sha256"]), ("readouts.npz", model["readouts_sha256"])):
                if hashlib.sha256(tar.extractfile(entries[name]).read()).hexdigest() != digest:
                    raise ValueError("Prediction or readout differs: " + name)
        return terminal


def main(*, private=PRIVATE, default=DEFAULT, worker="run_tco_frontier_3090_timeout.py", fixed_timeout=None,
         validate_transfer=None, max_hourly_usd=.50, max_session_minutes=45, max_session_usd=None,
         device="NVIDIA GeForce RTX 3090", namespace="rtx3090_timeout", bootstrap_archive=DEPLOY,
         bootstrap_hash=BOOT_HASH, bootstrap_script="bootstrap.py", bootstrap_gpu="RTX3090",
         compute_capability=(8, 6), renderer_probe=False, provider_pinned=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--deadline", type=int, required=True, help="Unix epoch, budget measured from provider start")
    parser.add_argument("--identity", type=Path, default=Path.home() / ".ssh/id_ed25519")
    parser.add_argument("--transfer", type=Path, default=default, required=default is None)
    parser.add_argument("--timeout-seconds", type=int, default=fixed_timeout or 300)
    if fixed_timeout:
        parser.add_argument("--paid-start-epoch", type=int, required=True)
        parser.add_argument("--all-in-hourly-usd", type=float, required=True)
    args = parser.parse_args()
    if not (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", args.host) and
            re.fullmatch(r"[A-Za-z0-9]{4,64}", args.pod_id) and 1 <= args.port <= 65535 and
            1 <= args.timeout_seconds <= 600 and 150 < args.deadline - time.time() <= 45 * 60):
        parser.error("Use a verified SSH endpoint, a live deadline within 45 minutes and a valid model timeout")
    if fixed_timeout and not (args.timeout_seconds == fixed_timeout and 0 < args.all_in_hourly_usd <= max_hourly_usd
                              and args.paid_start_epoch <= time.time()
                              and args.deadline <= args.paid_start_epoch + (max_session_minutes - 2) * 60):
        parser.error(f"Use the fixed per-case timeout, a quote at most ${max_hourly_usd:.2f}/h and a deadline "
                     f"within {max_session_minutes - 2} minutes of paid start")
    if max_session_usd is not None and (args.deadline + 120 - args.paid_start_epoch) * args.all_in_hourly_usd / 3600 >= max_session_usd:
        parser.error(f"Quoted lease including stop margin must cost less than ${max_session_usd:.2f}")
    receipt = read(args.transfer)
    if validate_transfer:
        validate_transfer(args.transfer, receipt)
    archive = args.transfer.parent / "model_only.tar.gz"
    boot_archive = bootstrap_archive if bootstrap_script == "bootstrap.py" else args.transfer.parent / bootstrap_archive
    boot_digest = bootstrap_hash if bootstrap_script == "bootstrap.py" else receipt["bootstrap_sha256"]
    if sha(archive) != receipt["archive_sha256"] or sha(boot_archive) != boot_digest:
        raise ValueError("Model or bootstrap transport changed")
    tag = uuid4().hex
    base = "/workspace/tco-3090-" + tag
    here = private / "sessions" / tag
    here.mkdir(parents=True)
    remote = "root@" + args.host
    host_check = "accept-new" if provider_pinned else "yes"
    shell = ["-o", "StrictHostKeyChecking=" + host_check, "-o", "BatchMode=yes", "-o", "ConnectTimeout=7",
             "-o", "ServerAliveInterval=8", "-o", "ServerAliveCountMax=3", "-o", "IdentitiesOnly=yes",
             "-i", str(args.identity)]
    ssh = ["ssh", "-p", str(args.port), *shell, remote]
    scp = ["scp", "-q", "-P", str(args.port), *shell]
    guard = None
    lease = None
    collected = []
    stop_sent = False
    smoke_hash = None

    def left(maximum, reserve=0):
        remaining = min(maximum, args.deadline - time.time() - reserve)
        if remaining <= 0:
            raise TimeoutError("Insufficient leased time")
        return remaining

    def command(cmd, timeout=30, *, capture=False, check=True):
        return subprocess.run([*ssh, cmd], timeout=left(timeout), check=check, text=True,
                              stdout=subprocess.PIPE if capture else None)

    def upload(path, dest, expected):
        subprocess.run([*scp, str(path), remote + ":" + dest], check=True, timeout=left(300, 95))
        command("printf '%s\\n' " + shlex.quote(expected + "  " + dest) + " | sha256sum -c -")

    def current_leases():
        query = ("for f in /tmp/tco-lease-*/ready; do [ -e \"$f\" ] || continue; "
                 "grep -Fxq " + args.pod_id + " \"$f\" && [ ! -e \"$(dirname \"$f\")/stop\" ] "
                 "&& dirname \"$f\"; done; true")
        return {p for p in command(query, capture=True).stdout.splitlines() if re.fullmatch("/tmp/tco-lease-[a-f0-9]{32}", p)}

    guard_log = here / "lease.log"
    try:
        before = current_leases()
        guard_cmd = [sys.executable, "-B", "-u", str(ROOT / "scripts/weekly_pod_guard.py"), "--reserve", "1",
                     "watch-pod", "--host", args.host, "--port", str(args.port), "--pod-id", args.pod_id,
                     "--deadline", str(args.deadline), "--identity", str(args.identity)]
        with guard_log.open("xb") as out:
            guard = subprocess.Popen(guard_cmd, stdout=out, stderr=subprocess.STDOUT)
        armed_by = time.monotonic() + left(70, 120)
        while time.monotonic() < armed_by:
            if guard.poll() is not None:
                raise RuntimeError("Lease could not arm. Confirm the provider has stopped the pod.")
            if b"Remote lease armed" in guard_log.read_bytes():
                new = current_leases() - before
                if len(new) == 1:
                    lease, = new
                    break
            time.sleep(2)
        if not lease:
            raise RuntimeError("No verified new lease; check and stop the specific pod in the console immediately")
        gpu_name = command("nvidia-smi --query-gpu=name --format=csv,noheader", capture=True).stdout.strip()
        if gpu_name != device:
            raise RuntimeError("Unexpected pod GPU: " + gpu_name)
        print(gpu_name, "and independent 1% weekly-reserve lease verified", flush=True)
        command("mkdir -p /workspace && mkdir " + base + " && mkdir " + base + "/bundle")
        upload(archive, base + "/model.tar.gz", receipt["archive_sha256"])
        command("tar -xf " + base + "/model.tar.gz -C " + base + "/bundle")
        script = base + "/bundle/scripts/" + worker
        check = ("import sys,torch;from pathlib import Path;"
                 f"sys.path.insert(0,'{base}/bundle/scripts');import run_tco_frontier_portability as p;"
                 f"p.renderer(Path('{base}/bundle/gsplat_cuda.so'));import run_tco_fixed_camera;"
                 f"assert torch.cuda.get_device_capability()=={compute_capability!r} and torch.cuda.get_device_name()=={device!r}")
        envs = ["bash " + PILOT + "/deploy/env.sh", "/opt/conda/bin/python"]
        checkpoint = None
        for path in (PILOT + "/checkpoint", "/workspace/tco-assets/checkpoints/VGGT-1B"):
            if command("test -s " + path + "/model.safetensors && test -s " + path + "/config.json", check=False).returncode == 0:
                checkpoint = path
                break
        environment = None
        if checkpoint:
            for runner in envs:
                if command(runner + " -B -c " + shlex.quote(check), 40, check=False).returncode == 0:
                    environment = runner
                    break
        if not environment:
            upload(boot_archive, base + "/bootstrap.tar", boot_digest)
            # Extract privately, then copy only missing identical deploy members into the legacy layout.
            command("mkdir " + base + "/deploytmp && tar -xf " + base + "/bootstrap.tar -C " + base +
                    "/deploytmp && cd " + base + "/deploytmp && sha256sum -c deploy/SHA256SUMS && mkdir -p " +
                    PILOT + '/deploy && for f in deploy/*; do test "$f" = deploy/SHA256SUMS && continue; d=' + PILOT + "/$f; "
                    "if test -e \"$d\"; then cmp -s \"$f\" \"$d\" || exit 1; else cp \"$f\" \"$d\" || exit 1; fi; done")
            print("Preparing the pinned runtime and weights", flush=True)
            command("/opt/conda/bin/python -u " + PILOT + "/deploy/" + bootstrap_script + " --pod-id " + args.pod_id +
                    " --deadline " + str(args.deadline) + " --gpu-model " + bootstrap_gpu, left(600, 140))
            environment, checkpoint = envs[0], PILOT + "/checkpoint"
        if renderer_probe:
            probe = base + "/gpu_preflight.json"
            check += (f";import json,runpy; path=Path({probe!r});"
                      f"sys.argv=['probe_renderer.py','--output',str(path)];"
                      f"runpy.run_path({base!r}+'/bundle/scripts/probe_renderer.py',run_name='__main__');"
                      "total=torch.cuda.get_device_properties(0).total_memory;assert total>=24000000000;"
                      "receipt=json.loads(path.read_text()); receipt.update(cuda_device_total=total,"
                      "compute_capability=list(torch.cuda.get_device_capability()),renderer_sha256=p.KERNEL,"
                      "gsplat_python_sha256=p.WRAPPERS); path.write_text(json.dumps(receipt,sort_keys=True)+'\\n')")
            command(environment + " -B -c " + shlex.quote(check), left(80, 300))
            expected = command("sha256sum " + probe, capture=True).stdout.split()[0]
            local_probe = here / "gpu_preflight.json"
            subprocess.run([*scp, remote + ":" + probe, str(local_probe)], check=True, timeout=left(25, 300))
            smoke_hash = sha(local_probe)
            evidence = read(local_probe)
            if (smoke_hash != expected or evidence["status"] != "passed" or evidence["gpu"] != device
                    or evidence["compute_capability"] != list(compute_capability)):
                raise ValueError("Synchronized renderer evidence differs from authenticated device")
            print("Signed renderer forward/backward verified", flush=True)
        for case in receipt["cases"]:
            if not re.fullmatch("[a-zA-Z0-9_-]+", case):
                raise ValueError("Invalid case name")
            minimum = args.timeout_seconds + 95 if fixed_timeout else 105
            if guard.poll() is not None or time.time() + minimum >= args.deadline:
                break
            command(environment + " -B -u " + script + " --case " + case + " --checkpoint " + checkpoint +
                    " --out " + base + "/results --pod-id " + args.pod_id + " --lease-dir " + lease +
                    " --deadline " + str(args.deadline) + " --cap-mib 20480 --timeout-seconds " + str(args.timeout_seconds),
                    left(args.timeout_seconds + 120, 55), check=False)
            case_dir = base + "/results/" + case + "_cap20480"
            target = base + "/" + case + ".tar"
            command("test -f " + case_dir + "/terminal.json && tar -cf " + target + " -C " + case_dir + " .")
            expected = command("sha256sum " + target, capture=True).stdout.split()[0]
            local = here / (case + ".tar")
            subprocess.run([*scp, remote + ":" + target, str(local)], check=True, timeout=left(120, 10))
            if sha(local) != expected:
                raise ValueError("Downloaded archive checksum mismatch")
            terminal = verify_archive(local, case, device, namespace)
            record = dict(case=case, archive_sha256=expected, bytes=local.stat().st_size, terminal=terminal)
            collected.append(record)
            seal(here / (case + ".json"), record)
            print("Downloaded and verified", case, terminal["status"], expected, flush=True)
            if terminal["status"] == "failed":
                break
    finally:
        if lease:
            try:
                # The pod-side lease handles provider-issued credentials and retries the shutdown request.
                subprocess.run([*ssh, "touch " + lease + "/stop"], timeout=12, check=True)
                stop_sent = True
                print("Stop requested through provider-side lease", flush=True)
            except (OSError, subprocess.SubprocessError):
                print("SSH stop signal failed. Verify provider stop now; the remote lease expires independently.", flush=True)
            finally:
                if guard and guard.poll() is None:
                    guard.terminate()
        elif guard and guard.poll() is None:
            # This guard can still finish arming and self-stop; never strand it by killing it before ready.
            print("Lease handshake incomplete. Verify the specific pod's stop in the provider console.", flush=True)
        accounting = (dict(paid_start_epoch=args.paid_start_epoch, quoted_all_in_hourly_usd=args.all_in_hourly_usd,
                           hard_case_deadline_seconds=fixed_timeout, quoted_gpu=device) if fixed_timeout else {})
        if renderer_probe:
            accounting.update(quoted_compute_capability=list(compute_capability), gpu_preflight_sha256=smoke_hash)
        seal(here / "session.json", dict(pod_id=args.pod_id, deadline=args.deadline, requested_case_ids=receipt["cases"],
             collected=collected, transfer_sha256=receipt["archive_sha256"], weekly_reserve_percent=1,
             stop_signal_sent=stop_sent, provider_stopped_verified=False, actual_charge_usd=None, **accounting))
        print("Local session receipt:", here / "session.json", flush=True)
    if not stop_sent or len(collected) != len(receipt["cases"]):
        raise SystemExit("Incomplete batch. Check the case receipts and provider stopped state.")


if __name__ == "__main__":
    main()
