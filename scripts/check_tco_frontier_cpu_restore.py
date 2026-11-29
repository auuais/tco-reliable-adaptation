"""Isolate native and direct TCO parameter-flag restoration on a real metadata-only model."""
import argparse
import hashlib
from pathlib import Path
import statistics
import subprocess
import sys
import time
from unittest.mock import patch

from tco_final_ln_protocol import IMAGE,ROOT,seal,sha


def inside(folder):
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("Run the restore probe on CPU alone")
    upstream=ROOT/"third_party/TCO"
    sys.path.insert(0,str(upstream))
    from tco_vggt_lora import TCO_VGGT_LoRA
    torch.set_num_threads(1)
    # The DINO constructor reads its small layer-wise drop-path schedule with
    # .item(). Metadata-only matrices are sufficient for every parameter.
    linear_schedule=torch.linspace
    with torch.device("meta"),patch.object(torch,"linspace",lambda *a,**k:linear_schedule(*a,**{**k,"device":"cpu"})):
        model=TCO_VGGT_LoRA(enable_track=False).eval()
        model.point_head=None
        model.setup_lora_adapters(4,16,["qkv","proj","fc1","fc2"],0)
    named=dict(model.named_parameters())
    adapter_keys={k for k in named if k.endswith((".lora_A",".lora_B"))}
    if len(adapter_keys)!=384:
        raise ValueError("Wrong full-decoder adapter inventory")
    flags=[(n,p,p.requires_grad) for n,p in named.items() if n not in adapter_keys]
    expected={n:p.requires_grad for n,p in named.items()}
    order=("ordinary","direct","direct","ordinary","ordinary","direct")
    timings=[]
    for method in order:
        for _,p,_ in flags:
            p.requires_grad_(False)
        start=time.perf_counter()
        if method=="ordinary":
            for n,_,value in flags:
                p=dict(model.named_parameters())[n]
                p.requires_grad_(value)
        else:
            for _,p,value in flags:
                p.requires_grad_(value)
        seconds=time.perf_counter()-start
        if {n:p.requires_grad for n,p in model.named_parameters()}!=expected:
            raise ValueError("Restored model flags differ")
        timings.append(dict(method=method,seconds=seconds))
    medians={m:statistics.median(x["seconds"] for x in timings if x["method"]==m) for m in set(order)}
    digest=hashlib.sha256("\n".join(f"{n}={v:d}" for n,v in expected.items()).encode()).hexdigest()
    seal(folder/"cpu_restore_tree.json",dict(registered_program_sha256=sha(Path(__file__)),torch=str(torch.__version__),
        real_vggt_meta_graph=True,device="cpu",image=IMAGE,ordinary_projections="FP32",
        total_named_parameters=len(named),restored_parameters=len(flags),adapter_tensors=len(adapter_keys),
        ordinary_named_parameter_yields_per_restore=len(named)*len(flags),identical_flag_hash=digest,
        timings=timings,median_seconds=medians,scope="CPU-only graph-metadata benchmark. Full-scene timings and visible-quality conclusions require separate GPU runs."))


def launch():
    from run_profiled_d0_local import DOCKER
    from run_tco_final_ln_local import docker_base,mount
    folder=ROOT/"results/tco_frontier_v1/projection_factorial"
    folder.mkdir(parents=True,exist_ok=True)
    cmd=docker_base("tco-frontier-restore-cpu")
    cmd[cmd.index("create")]="run"
    cmd.insert(cmd.index("run")+1,"--rm")
    cmd[cmd.index("--cpus")+1]="1"
    cmd+=["--cpu-shares","64"]
    cmd+=mount(folder,"/evidence",True)
    subprocess.run(cmd+[IMAGE,"python","-Bu","scripts/check_tco_frontier_cpu_restore.py","--inside"],
                   check=True,timeout=420)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inside",action="store_true")
    args=p.parse_args()
    if args.inside:
        inside(Path("/evidence"))
    else:
        launch()
