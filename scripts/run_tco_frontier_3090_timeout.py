"""Run one local-timeout case on an explicitly leased RTX 3090 in a fresh process."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time
from unittest.mock import patch

from bootstrap_tco_frontier_portability import CONFIG, WEIGHTS, check_lease, verified
import run_tco_frontier_portability as portable
from tco_final_ln_protocol import read, seal, sha


def run_model(args, job, bundle, out):
    wrappers = portable.renderer(bundle / "gsplat_cuda.so")
    import torch
    import run_tco_fixed_camera as native
    import tco_frontier_40step_worker as forty

    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 3090":
        raise ValueError("The recovery case requires an actual RTX 3090")
    cap = args.cap_mib * 2**20
    write = native.write_new

    def annotate(path, data):
        if path.name == "complete.json":
            if (data["completed_adam_updates"] != job["steps"] or data["active_counts"] != [384] * job["steps"]
                    or data["arm"] != job["arm"] or data["cap_bytes"] != cap or
                    abs(data["runtime"]["fraction"] * data["cuda_device_total"] - cap) > 2048 or
                    max(data["peak_allocated"], data["supplied_peak_allocated"]) > cap):
                raise ValueError("Cloud result differs from registered optimizer, arm or absolute allocator cap")
            # The original local worker emits an 8960 literal in its display field.
            # cap_bytes above is the actual enforced and independently checked limit.
            data = dict(data, cap_mib=args.cap_mib, rental_compute_usd=None,
                        resource_accounting="See provider session receipt", hardware_namespace="rtx3090_timeout",
                        local_timeout_registration=sha(bundle / "cases.json"), compiled_renderer_sha256=portable.KERNEL,
                        gsplat_python_sha256=wrappers, checkpoint_sha256=WEIGHTS)
        return write(path, data)

    packet = bundle / "model" / (job["slug"] + ".npz")
    verified(packet, job["input_file_sha256"])
    with patch.multiple(portable, CAP=cap, DEVICES=("NVIDIA GeForce RTX 3090",)), patch.multiple(
            native, CHECKPOINT=str(args.checkpoint), CAP=cap, warm_local=portable.warm, write_new=annotate):
        if job["steps"] == 40:
            forty.run(job, packet, out)
        else:
            native.run(job, packet, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--lease-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--cap-mib", type=int, choices=(20480, 8960), default=20480)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parents[1]
    check_lease(args.lease_dir, args.pod_id, args.deadline)
    if not 1 <= args.timeout_seconds <= 600:
        raise ValueError("One case must fit a configurable 1–600 second watchdog")
    study = read(bundle / "cases.json")
    job, = [record["job"] for record in study["cases"] if record["job"]["id"] == args.case]
    out = args.out / f"{job['id']}_cap{args.cap_mib}"
    if args.child:
        # Parent already verified the checkpoint and package, and owns the case deadline.
        run_model(args, job, bundle, out)
        return
    for relative, expected in read(bundle / "files.json").items():
        verified(bundle / relative, expected)
    verified(args.checkpoint / "config.json", CONFIG)
    verified(args.checkpoint / "model.safetensors", WEIGHTS)
    check_lease(args.lease_dir, args.pod_id, args.deadline)
    seconds = min(args.timeout_seconds, int(args.deadline - time.time()) - 90)
    if seconds <= 0:
        raise RuntimeError("The lease leaves no model time after reserving 90 seconds for collection")
    out.mkdir(parents=True, exist_ok=False)
    seal(out / "start.json", dict(id=job["id"], epoch=time.time(), timeout_seconds=seconds,
         cap_mib=args.cap_mib, cases_sha256=sha(bundle / "cases.json"), files_sha256=sha(bundle / "files.json"),
         hardware_namespace="rtx3090_timeout", local_timeout_only=True))
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=portable.ALLOCATOR, OMP_NUM_THREADS="3",
               MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", WANDB_MODE="disabled", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    began = time.monotonic()
    code = None
    with (out / "worker.log").open("xb") as log:
        try:
            code = subprocess.run([sys.executable, "-B", "-u", *sys.argv, "--child"], env=env,
                                  timeout=seconds, stdout=log, stderr=subprocess.STDOUT).returncode
            status = "completed" if code == 0 and (out / "complete.json").is_file() else "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
    seal(out / "terminal.json", dict(id=job["id"], status=status, returncode=code, elapsed_wall_seconds=time.monotonic()-began,
         timeout_seconds=seconds, cap_mib=args.cap_mib, complete_sha256=sha(out / "complete.json") if status=="completed" else None))
    print(job["id"], status, flush=True)
    if status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
