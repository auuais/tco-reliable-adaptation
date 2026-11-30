"""Collect five 210-second recovery attempts on the provider-confirmed CUDA device."""

import argparse
from pathlib import Path

import operate_tco_frontier_3090_timeout as prior
from operate_tco_ten_fresh_3090 import validate_transfer
from prepare_tco_ten_fresh_3090 import POLICY_CUDA, PRIVATE_CUDA, WORKER
from run_tco_ten_fresh_3090 import DEADLINE, PORTABLE_NAMESPACE
from tco_final_ln_protocol import read


def check_transfer(path, receipt):
    validate_transfer(path, receipt, POLICY_CUDA, PRIVATE_CUDA)
    if read(POLICY_CUDA)["gpu_profiles"].get(receipt["cloud_gpu"]) != receipt["gpu_sm"]:
        raise ValueError("The transport uses a GPU outside the registered architecture coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--transfer", type=Path)
    partial, _ = parser.parse_known_args()
    budget = read(POLICY_CUDA)
    if partial.transfer:
        receipt = read(partial.transfer)
        check_transfer(partial.transfer, receipt)
        device, sm = receipt["cloud_gpu"], receipt["gpu_sm"]
    else:
        device, sm = "NVIDIA A40", [8, 6]
    prior.main(private=PRIVATE_CUDA, default=None, worker=WORKER.name, fixed_timeout=DEADLINE,
               validate_transfer=check_transfer, max_hourly_usd=budget["max_all_in_hourly_usd"],
               max_session_usd=budget["max_session_usd"],
               max_session_minutes=budget["max_session_minutes_including_stop_margin"],
               device=device, namespace=PORTABLE_NAMESPACE, compute_capability=tuple(sm), renderer_probe=True,
               bootstrap_archive="bootstrap_cuda.tar", bootstrap_script="bootstrap_cuda.py",
               bootstrap_gpu="CUDARECOVERY", provider_pinned=True)
