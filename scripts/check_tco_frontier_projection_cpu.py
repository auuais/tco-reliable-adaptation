"""CPU signed-update qualification and real checkpoint storage accounting."""
import ast
import copy
import importlib.util
import json
import math
from pathlib import Path
import re
import struct
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from tco_final_ln_protocol import ROOT, read, seal, sha
from tco_frontier_projection import ELEMENTS, pack_layer, restore_factor_precision

UPSTREAM = ROOT / "third_party/TCO"
spec = importlib.util.spec_from_file_location("tco_frontier_upstream_lora", UPSTREAM/"peft/lora.py")
upstream_lora = importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream_lora)
LoRALayer = upstream_lora.LoRALayer

MODEL = Path("E:/ResearchData/TCO/checkpoints/VGGT-1B/model.safetensors")
REGISTER = ROOT / "manifests/tco_frontier_projection_v1.json"
PUBLIC = ROOT / "results/tco_frontier_v1/projection"


def load_slice(header, offset, name):
    v = header[name]
    arr = np.memmap(MODEL, dtype="<f4", offset=offset+v["data_offsets"][0], mode="r", shape=tuple(v["shape"]))
    return torch.from_numpy(arr[:64, :96].copy() if arr.ndim==2 else arr[:64].copy())


def signed_test(base, packed):
    base = copy.deepcopy(base)
    if packed:
        pack_layer(base)
    layer = LoRALayer(base, rank=4, alpha=16)
    if packed:
        restore_factor_precision([SimpleNamespace(lora_layers={"probe": layer})],2)
    gen=torch.Generator().manual_seed(112911)
    with torch.no_grad():
        layer.lora_A.uniform_(-0.1,0.1,generator=gen)
    optimizer=torch.optim.Adam([layer.lora_A, layer.lora_B],lr=3e-4)
    snapshots=[]
    for _ in range(2):
        x=torch.randn(3, 11, 96,generator=gen,requires_grad=True)
        target=torch.randn(3,11,64,generator=gen)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cpu",dtype=torch.bfloat16):
            with torch.autocast("cpu",enabled=True):
                pred=layer(x)
            objective=(pred.float()*target).mean()
        objective.backward()
        snapshots.extend(v.detach().clone() for v in (pred,objective,x.grad,layer.lora_A.grad,layer.lora_B.grad))
        optimizer.step()
        for p in (layer.lora_A, layer.lora_B):
            if p.dtype!=torch.float32 or p.grad.dtype!=torch.float32:
                raise ValueError("Changed optimizer precision")
            snapshots.extend(optimizer.state[p][k].clone() for k in ("exp_avg","exp_avg_sq","step"))
            snapshots.append(p.detach().clone())
    if not snapshots[4].abs().any() or not layer.lora_A.grad.abs().any():
        raise ValueError("Probe failed to exercise signed derivatives of both factors")
    return snapshots


def audit_restore_source():
    cls = next(n for n in ast.parse((UPSTREAM/"tco_vggt_lora.py").read_bytes()).body if isinstance(n,ast.ClassDef))
    fn = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
    loops = [n for n in ast.walk(fn) if isinstance(n,ast.For) and ast.unparse(n.iter)=="prev_requires_grad"]
    saves = [n for n in ast.walk(fn) if isinstance(n,ast.Call) and ast.unparse(n.func)=="prev_requires_grad.append"]
    if (len(loops)!=1 or len(saves)!=1 or ast.unparse(saves[0].args[0])!="(name, p.requires_grad)"
            or ast.unparse(loops[0].body[0])!="param = dict(self.named_parameters())[name]"
            or ast.unparse(loops[0].body[1])!="param.requires_grad_(req)"):
        raise ValueError("Upstream freeze and restore semantics changed")
    return True


def main():
    torch.set_num_threads(1)
    with MODEL.open("rb") as f:
        size=struct.unpack("<Q",f.read(8))[0]
        header=json.loads(f.read(size))
    pattern=r"aggregator\.(?:frame_blocks|global_blocks)\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.(?:fc1|fc2))\.(?:weight|bias)"
    entries={k:v for k,v in header.items() if re.fullmatch(pattern,k)}
    if len(entries)!=384 or any(v["dtype"]!="F32" for v in entries.values()):
        raise ValueError("Unexpected actual checkpoint storage")
    elements=sum(math.prod(v["shape"]) for v in entries.values())
    if elements!=ELEMENTS:
        raise ValueError("Incorrect frozen weight size")
    points=[]
    for family in ("frame_blocks.0","global_blocks.23"):
        for submodule in ("attn.qkv","attn.proj","mlp.fc1","mlp.fc2"):
            name=f"aggregator.{family}.{submodule}"
            base=nn.Linear(96,64)
            with torch.no_grad():
                base.weight.copy_(load_slice(header,size+8,name+".weight"))
                base.bias.copy_(load_slice(header,size+8,name+".bias"))
            expected=signed_test(base,False)
            actual=signed_test(base,True)
            if len(actual)!=len(expected) or any(not torch.equal(x,y) for x,y in zip(expected,actual)):
                raise ValueError(f"Packed output, adjoint, or Adam update changed: {name}")
            wrong=copy.deepcopy(base)
            with torch.no_grad():
                wrong.bias[0].add_(0.3)
            wrong_values=signed_test(wrong,True)
            if torch.equal(wrong_values[0],expected[0]):
                raise ValueError("Perturbed operand went undetected")
            points.append(dict(checkpoint_submatrix=name, signed_comparisons=len(actual), negative_control=True))
    pack_layer(base)
    try:
        base(torch.zeros(1,96))
    except RuntimeError as exc:
        if "require BF16" not in str(exc):
            raise
    else:
        raise ValueError("Unprotected full-precision path")
    qualified=dict(passed=True,device="cpu",torch=str(torch.__version__),registration_sha256=sha(REGISTER),
                   checkpoint_sha256=sha(MODEL),checkpoint_tensor_count=len(entries),frozen_elements=elements,
                   checkpoint_fp32_bytes=4*elements,bf16_resident_bytes=2*elements,
                   resident_difference_gib=2*elements/2**30,peak_gpu_saving_measured=False,
                   deterministic_signed_cases=points,wrong_precision_rejected=True,pinned_restore_verified=audit_restore_source())
    if qualified["checkpoint_sha256"]!=read(REGISTER)["runtime"]["checkpoint_sha256"]:
        raise ValueError("Wrong checkpoint")
    seal(PUBLIC/"cpu_qualification.json", qualified)
    print(json.dumps(qualified,indent=2))


if __name__=="__main__":
    main()
