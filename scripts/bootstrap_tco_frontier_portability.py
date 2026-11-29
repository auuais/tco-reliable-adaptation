"""Install and verify the dependencies for the four-case SM86 pilot.

Run inside the disposable pinned Linux base. This program never creates,
starts, stops, or contacts a provider, and never launches a model experiment.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time


RUNTIME = "3a32d1a585b51234b0a68d7fce2b9eba8156a6344fd386082e4dd62549075e31"
INSTALLER = "c1c5d06f52dc3ea325dab535b1ed1483e4e7c5b584908b2090e7b5df0f50d652"
PLAN = "0508bfa3c562e9041b74fd8503f3cb136d794f528105c5e6e35c7c29ca39f1f5"
WEIGHTS = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
CONFIG = "a73e929a168b900546a84fe88cd70dfaaf2f8e39cf77355b12984eaa686f3855"
MODELS = {"model/fire__seq-03.npz", "model/courtyard.npz"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def verified(path, expected):
    if not re.fullmatch("[a-f0-9]{64}", expected) or digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def check_lease(folder, pod, deadline):
    if (not folder or not pod or not re.fullmatch("[a-zA-Z0-9]{4,64}", pod)
            or not re.fullmatch("/tmp/tco-lease-[a-f0-9]{32}", str(folder))):
        raise ValueError("Missing exact rental lease and pod identity")
    if ((folder / "ready").read_text().strip() != pod or (folder / "stop").exists()
            or time.time() - (folder / "heartbeat").stat().st_mtime >= 120
            or deadline is None or time.time() >= deadline):
        raise ValueError("The rental lease is absent, expired, or stopping")


def check_bundle(bundle, transfer, rehearsal):
    files = transfer["files"]
    if (transfer["protocol_sha256"] != PLAN or transfer["checkpoint_sha256"] != WEIGHTS
            or {name for name in files if name.startswith("model/")} != MODELS):
        raise ValueError("Wrong four-case registration or input inventory")
    required = set(files) - (MODELS if rehearsal else set())
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    if actual != required:
        raise ValueError(f"Pilot bundle file set differs: missing={sorted(required - actual)}, extra={sorted(actual - required)}")
    for name in sorted(required):
        verified(bundle / name, files[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("rehearse", "rental"))
    parser.add_argument("--bundle", type=Path, required=True, help="Read-only extracted pilot payload")
    parser.add_argument("--transfer", type=Path, required=True)
    parser.add_argument("--transfer-sha256", required=True, help="Receipt digest verified on the source machine")
    parser.add_argument("--runtime", type=Path, required=True, help="Complete archived wheel/deb delta")
    parser.add_argument("--installer", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="New local scratch directory, preserved on failure")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--pod-id")
    parser.add_argument("--lease-dir", type=Path)
    parser.add_argument("--deadline", type=int, help="Same absolute UTC epoch as the independent lease")
    args = parser.parse_args()

    start = time.monotonic()
    rehearsal = args.mode == "rehearse"
    if sys.platform != "linux" or sys.version_info[:2] != (3, 11) or importlib.metadata.version("torch") != "2.7.1+cu128":
        raise RuntimeError("Expected the pinned Linux Python 3.11 / PyTorch 2.7.1 CUDA 12.8 base")
    if rehearsal:
        if args.checkpoint or args.lease_dir or args.pod_id or os.environ.get("RUNPOD_POD_ID"):
            raise ValueError("CPU rehearsal uses a local disposable base without checkpoint or pod identity")
    else:
        check_lease(args.lease_dir, args.pod_id, args.deadline)
        if args.checkpoint is None:
            raise ValueError("Rental preflight requires both pinned checkpoint files")
        verified(args.checkpoint / "config.json", CONFIG)
        verified(args.checkpoint / "model.safetensors", WEIGHTS)
    verified(args.transfer, args.transfer_sha256)
    check_bundle(args.bundle, json.loads(args.transfer.read_text()), rehearsal)
    verified(args.runtime, RUNTIME)
    verified(args.installer, INSTALLER)
    args.work.mkdir(parents=True, exist_ok=False)
    with tarfile.open(args.runtime, "r:gz") as archive:
        archive.extractall(args.work, filter="data")
    install_receipt = args.work / "installed.json"
    subprocess.run([sys.executable, str(args.installer), "--runtime", str(args.work / "tco-runtime"),
                    "--record", str(install_receipt)], check=True)
    # Use the same import order as the production process. Importing the old
    # wheel's backend first would bind a different CUDA binary in this process.
    sys.path.insert(0, str(args.bundle / "scripts"))
    import torch
    import run_tco_frontier_portability as pilot
    wrapper_sha = pilot.renderer(args.bundle / "gsplat_cuda.so")
    import run_tco_fixed_camera
    import run_tco_frontier_depth_storage_model
    import torchvision
    if torchvision.__version__ != "0.22.1+cu128":
        raise RuntimeError("Different torchvision build")
    if rehearsal:
        if torch.cuda.is_available():
            raise RuntimeError("Expected CPU-only rehearsal")
        gpu = None
    else:
        check_lease(args.lease_dir, args.pod_id, args.deadline)
        pilot.warm()
        gpu = dict(name=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                   physical_bytes=torch.cuda.get_device_properties(0).total_memory)
    result = dict(mode=args.mode, bootstrap_elapsed_seconds=time.monotonic() - start, physical_gpu=gpu,
                  model_jobs_started=0, source_plan_sha256=PLAN, source_transfer_sha256=args.transfer_sha256,
                  weights_sha256=WEIGHTS if args.checkpoint else None, wrapper_sha256=wrapper_sha,
                  kernel_sha256=pilot.KERNEL, installed=json.loads(install_receipt.read_text()),
                  imported_workers=[run_tco_fixed_camera.__name__, run_tco_frontier_depth_storage_model.__name__])
    (args.work / "preflight.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
