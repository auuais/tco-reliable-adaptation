"""Run one matched exposed hardware-control case using the exact local renderer binary."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import sys
from unittest.mock import patch

from tco_final_ln_protocol import read, sha


KERNEL = "339c0272e544d6a166814cf49e2d21f500eaf9018e69585f1fcaadb5ed3c940e"
WRAPPERS = "5b8b5fe36caa845ba3ebe94c15db2a7203730b0bfdd471d181c8fd4aad2df47d"
WEIGHTS = "f164acf60724910d8fe1578bb499d800850c7bb0948db7555c413f9fbe60467e"
DEVICES = ("NVIDIA A40", "NVIDIA GeForce RTX 3090")
CAP = 8960 * 2**20
ALLOCATOR = "garbage_collection_threshold:0.75,expandable_segments:True"


def renderer(binary):
    import torch
    if (torch.__version__ != "2.7.1+cu128" or torch.version.cuda != "12.8"
            or importlib.metadata.version("gsplat") != "1.5.3" or sha(binary) != KERNEL):
        raise ValueError("Incorrect renderer, PyTorch, CUDA build or gsplat version")
    source = importlib.metadata.distribution("gsplat").locate_file("gsplat")
    combined = hashlib.sha256()
    for p in sorted(source.rglob("*.py")):
        combined.update(("gsplat/"+p.relative_to(source).as_posix()).encode()+bytes(1)+bytes.fromhex(sha(p)))
    if combined.hexdigest() != WRAPPERS:
        raise ValueError("gsplat Python wrapper differs from the RTX 3080")
    # The previous rental wheel contains the same Python source and a differently
    # built csrc.so. Load the signed SM86 extension before gsplat resolves csrc.
    if "gsplat.cuda._backend" in sys.modules:
        raise RuntimeError("A renderer was already loaded in this process")
    spec = importlib.util.spec_from_file_location("gsplat_cuda", binary)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["gsplat.csrc"] = module
    from gsplat.cuda._backend import _C
    if _C is not module or sha(_C.__file__) != KERNEL:
        raise ValueError("The production renderer selected a different binary")
    return combined.hexdigest()


def warm():
    import torch
    if (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != ALLOCATOR or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name() not in DEVICES or torch.cuda.get_device_capability() != (8,6)):
        raise ValueError("Expected one registered SM86 rental GPU and the native allocator")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if capacity <= 20*2**30:
        raise ValueError("High-headroom control requires at least 20 GiB physical memory")
    fraction = CAP/capacity
    torch.cuda.set_per_process_memory_fraction(fraction)
    if abs(torch.cuda.get_per_process_memory_fraction()-fraction)>1e-7:
        raise ValueError("Common absolute allocator cap failed")
    probe=torch.ones((256,256),device="cuda")
    (probe @ probe).sum().item()
    del probe
    torch.cuda.empty_cache()
    return fraction


def run(args):
    binary = args.bundle/"gsplat_cuda.so"
    wrappers = renderer(binary)
    if args.check_import:
        print("Verified pinned gsplat wrappers and loaded exact SM86 binary")
        return
    import torch
    import run_tco_fixed_camera as ordinary
    import run_tco_frontier_depth_storage_model as compound
    from tco_final_ln_protocol import ROOT

    regpath=ROOT/"manifests/tco_frontier_portability_v1.json"
    ordered=read(regpath)["cases"]
    room,seed,arm=ordered[args.case-1]
    filename="tco_frontier_v1_stage1_gpu.json" if arm=="Full10" else "tco_frontier_depth_storage_v1.json"
    parent=ROOT/"manifests"/filename
    j,=[j for j in read(parent)["jobs"] if j["arm"]==arm and j["room"]==room and j["seed"]==seed and j["profile"]=="clean"]
    if sha(args.checkpoint/"model.safetensors")!=WEIGHTS:
        raise ValueError("Different VGGT checkpoint")
    packet=args.bundle/"model"/(j["slug"]+".npz")
    if sha(packet)!=j["input_file_sha256"]:
        raise ValueError("Different model-only input")
    destination=args.out/j["id"]
    destination.mkdir(parents=True,exist_ok=False)
    write=ordinary.write_new
    def record(path,data):
        if path.name=="complete.json":
            if data["active_counts"]!=[384]*10 or data["completed_adam_updates"]!=10 or data["cap_bytes"]!=CAP:
                raise ValueError("Changed adapter scope or resource ceiling")
            data=dict(data,rental_compute_usd=None,resource_accounting="Separate provider session receipt",
                      hardware_control=dict(model=torch.cuda.get_device_name(),compiled_renderer_sha256=KERNEL,
                       gsplat_python_sha256=wrappers,checkpoint_sha256=WEIGHTS,plan_sha256=sha(regpath),case_number=args.case))
        return write(path,data)
    with patch.multiple(ordinary,CHECKPOINT=str(args.checkpoint),warm_local=warm,write_new=record):
        if arm=="Full10":
            ordinary.run(j,packet,destination)
        else:
            compound.run(j,packet,destination)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--check-import",action="store_true")
    parser.add_argument("--case",type=int,choices=range(1,5))
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if not args.check_import and any(x is None for x in (args.case,args.checkpoint,args.out)):
        parser.error("A trial requires --case, --checkpoint and --out")
    run(args)
