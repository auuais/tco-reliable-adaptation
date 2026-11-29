"""Matched full-scope TCO using ordinary native-batch checkpointing of the frozen depth head."""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_tco_fixed_camera as worker
from tco_final_ln_protocol import read
from tco_frontier_projection import pack_model,use_direct_restore
from tco_full40_recompute import install_head


def run(job,packet,out):
    arm=job["arm"]
    if arm not in ("DepthCheckpoint10","PackedDepthCheckpoint10") or job["steps"]!=10 or job["profile"]!="clean":
        raise ValueError("Invalid native depth checkpoint control")
    place,write=worker.place,worker.write_new
    calls=Counter()
    packed={}
    @contextmanager
    def count(name):
        calls[name]+=1
        yield
    def installed(model,path):
        nonlocal packed
        if path.start!=0:
            raise ValueError("Full adapter scope required")
        if arm=="PackedDepthCheckpoint10":
            packed=pack_model(model)
            use_direct_restore(model)
        install_head(model,8,True,diagnostics=count)
        place(model,path)
    def save(file,value):
        if file.name=="complete.json":
            if (value["active_counts"]!=[384]*10 or calls["depth.recompute[0:5]"]!=10 or
                    any("[0:5]" not in key for key in calls) or arm.startswith("Packed") and packed["fp32_factors_reinitialized"]!=384):
                raise ValueError("Changed native batch, recomputation count or adapter scope")
            value=dict(value,arm=arm,depth_checkpoint_scopes=dict(calls),packed_projections=packed)
        return write(file,value)
    with patch.object(worker,"place",installed),patch.object(worker,"write_new",save):
        worker.run(dict(job,arm="Full10"),packet,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("job","inputs","out"):
        p.add_argument("--"+k,type=Path,required=True)
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=False)
    try:
        run(read(opt.job),opt.inputs,opt.out)
    except Exception as exc:
        worker.write_new(opt.out/"failed.json",dict(error_type=type(exc).__name__,message=str(exc),rental_compute_usd=0))
        raise
