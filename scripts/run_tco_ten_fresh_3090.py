"""Run a single registered fresh Full10 recovery with a 210-second occupied allowance."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from bootstrap_tco_frontier_portability import CONFIG, check_lease, verified
import run_tco_frontier_portability as portable
from tco_final_ln_protocol import read, seal, sha


DEVICE = "NVIDIA GeForce RTX 3090"
DEVICE_TI = "NVIDIA GeForce RTX 3090 Ti"
CAP_MIB = 20480
DEADLINE = 210
NAMESPACE = "rtx3090_timeout"
DEVICE_NAMESPACES = {DEVICE: NAMESPACE, DEVICE_TI: "rtx3090ti_timeout"}
PORTABLE_NAMESPACE = "cuda_recovery_timeout"


def warm_recovery(device, capability, cap):
    import torch

    if (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != portable.ALLOCATOR or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name() != device or torch.cuda.get_device_capability() != capability):
        raise ValueError("GPU or native allocator differs from the selected coverage")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if capacity < 24_000_000_000:
        raise ValueError("Recovery requires at least 24 GB physical memory")
    fraction = cap / capacity
    torch.cuda.set_per_process_memory_fraction(fraction)
    if abs(torch.cuda.get_per_process_memory_fraction() - fraction) > 1e-7:
        raise ValueError("Common absolute allocator cap failed")
    probe = torch.ones((256, 256), device="cuda")
    (probe @ probe).sum().item()
    del probe
    torch.cuda.empty_cache()
    return fraction


def run_model(args, bundle, job, out, device, namespace, capability):
    wrappers = portable.renderer(bundle / "gsplat_cuda.so")
    import run_tco_fixed_camera as native

    cap = CAP_MIB * 2**20
    write = native.write_new

    def annotate(path, data):
        if path.name == "complete.json":
            if (data["completed_adam_updates"] != 10 or data["active_counts"] != [384] * 10
                    or data["arm"] != "Full10" or data["cap_bytes"] != cap
                    or max(data["peak_allocated"], data["supplied_peak_allocated"]) > cap):
                raise ValueError("Changed recovery scope or absolute allocation cap")
            data = dict(data, cap_mib=CAP_MIB, rental_compute_usd=None, hardware_namespace=namespace,
                        resource_accounting="See provider session receipt",
                        local_timeout_registration=sha(bundle / "cases.json"),
                        compiled_renderer_sha256=portable.KERNEL, gsplat_python_sha256=wrappers,
                        checkpoint_sha256=portable.WEIGHTS)
            if namespace == PORTABLE_NAMESPACE:
                data["runtime"] = dict(data["runtime"], compute_capability=list(capability))
        return write(path, data)

    with patch.multiple(native, CHECKPOINT=str(args.checkpoint), CAP=cap,
                        warm_local=lambda: warm_recovery(device, capability, cap), write_new=annotate):
        native.run(job, bundle / "model" / (job["slug"] + ".npz"), out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--lease-dir", type=Path, required=True)
    parser.add_argument("--deadline", type=int, required=True)
    parser.add_argument("--timeout-seconds", type=int, choices=(DEADLINE,), default=DEADLINE)
    parser.add_argument("--cap-mib", type=int, choices=(CAP_MIB,), default=CAP_MIB)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parents[1]
    check_lease(args.lease_dir, args.pod_id, args.deadline)
    study = read(bundle / "cases.json")
    device = study["cloud_gpu"]
    capability = tuple(study.get("gpu_sm", (8, 6)))
    if capability not in ((8, 6), (8, 9)):
        raise ValueError("No verified renderer binary for the selected architecture")
    namespace = PORTABLE_NAMESPACE if "gpu_sm" in study else DEVICE_NAMESPACES[device]
    job, = (case["job"] for case in study["cases"] if case["job"]["id"] == args.case)
    if job["arm"] != "Full10" or job["steps"] != 10 or job["profile"] != "clean":
        raise ValueError("Only registered standard ten-update cases are allowed")
    out = args.out / f"{job['id']}_cap{CAP_MIB}"
    if args.child:
        run_model(args, bundle, job, out, device, namespace, capability)
        return

    if args.deadline - time.time() < DEADLINE + 90:
        raise RuntimeError("Lease cannot fit the full opportunity and collection reserve")
    began = time.monotonic()
    for relative, expected in read(bundle / "files.json").items():
        verified(bundle / relative, expected)
    verified(args.checkpoint / "config.json", CONFIG)
    verified(args.checkpoint / "model.safetensors", portable.WEIGHTS)
    check_lease(args.lease_dir, args.pod_id, args.deadline)
    seconds = DEADLINE - (time.monotonic() - began) - 5
    if seconds <= 0:
        raise RuntimeError("Signed setup exhausted the model opportunity before admission")
    out.mkdir(parents=True, exist_ok=False)
    limits = dict(timeout_seconds=seconds, hard_deadline_seconds=DEADLINE, cap_mib=CAP_MIB)
    seal(out / "start.json", dict(id=job["id"], epoch=time.time(), **limits,
         cases_sha256=sha(bundle / "cases.json"), files_sha256=sha(bundle / "files.json"),
         hardware_namespace=namespace, local_timeout_only=True))
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=portable.ALLOCATOR, OMP_NUM_THREADS="3",
               MKL_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3", WANDB_MODE="disabled",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    worker_started = time.monotonic()
    exit_code = None
    with (out / "worker.log").open("xb") as log:
        try:
            exit_code = subprocess.run([sys.executable, "-B", "-u", *sys.argv, "--child"],
                                       env=env, timeout=seconds, stdout=log, stderr=subprocess.STDOUT).returncode
            status = "completed" if exit_code == 0 and (out / "complete.json").is_file() else "failed"
        except subprocess.TimeoutExpired:
            status = "timeout"
    occupied = time.monotonic() - began
    overrun = max(0, occupied - DEADLINE)
    if overrun:
        status = "timeout"
    seal(out / "terminal.json", dict(id=job["id"], status=status, returncode=exit_code, **limits,
         elapsed_wall_seconds=time.monotonic() - worker_started, occupied_seconds=occupied,
         overrun_seconds=overrun, complete_sha256=sha(out / "complete.json") if status == "completed" else None))
    print(job["id"], status, flush=True)
    if status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
