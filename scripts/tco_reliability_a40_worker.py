"""Admit an A40 and run the original five-view TCO worker with its 8960 MiB cap."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def warm_a40():
    import torch
    from run_tco_final_ln_model import CAP
    from tco_one_percent_protocol import ALLOCATOR

    if (torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA A40"
            or os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != ALLOCATOR):
        raise RuntimeError("Expected one A40 and the registered allocator")
    fraction = CAP / torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(fraction)
    if not 0 < fraction < 1 or abs(torch.cuda.get_per_process_memory_fraction() - fraction) > 1e-7:
        raise RuntimeError("Could not enforce the original absolute allocation limit")
    tensor = torch.ones((256, 256), device="cuda")
    (tensor @ tensor).sum().item()
    del tensor
    torch.cuda.empty_cache()
    return fraction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("packet", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    from run_experiment import tco_module  # initialize the pinned upstream paths
    import run_tco_fixed_camera as native
    import tco_frontier_40step_worker as forty

    job = json.loads(args.job.read_bytes())
    worker = {"TCO10": native, "TCO40": forty}[job["method"]]
    if (job["model_worker_sha256"] != digest(worker.__file__)
            or job["input_file_sha256"] != digest(args.packet)
            or job["raster"] != [392, 518] or job["seed"] != 7
            or job["arm"] != {10: "Full10", 40: "Full40"}[job["steps"]]):
        raise ValueError("Recovery input or originating worker identity differs")
    if not (args.checkpoint / "model.safetensors").is_file() or tco_module is None:
        raise FileNotFoundError("Missing admitted checkpoint or model")
    args.out.mkdir(exist_ok=False, parents=True)
    write_new = native.write_new

    def write_receipt(path, data):
        if path.name == "complete.json":
            data = dict(data, rental_compute_usd=None, billing_scope="separate RunPod session receipt")
        return write_new(path, data)

    with (patch.object(native, "warm_local", warm_a40), patch.object(native, "CHECKPOINT", str(args.checkpoint)),
          patch.object(native, "write_new", write_receipt)):
        worker.run(job, args.packet, args.out)
    record = json.loads((args.out / "complete.json").read_bytes())
    if not (record["runtime"]["gpu"] == "NVIDIA A40" and record["cap_mib"] == 8960
            and record["completed_adam_updates"] == job["steps"]
            and record["active_counts"] == [384] * job["steps"]
            and record["input_sha256"] == job["input_sha256"]
            and record["predictions_sha256"] == digest(args.out / "prediction.npz")
            and record["readouts_sha256"] == digest(args.out / "readouts.npz")):
        raise RuntimeError("A40 recovery worker receipt failed validation")


if __name__ == "__main__":
    main()
