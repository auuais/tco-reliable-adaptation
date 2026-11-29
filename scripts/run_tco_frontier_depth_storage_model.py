"""Run full-scope ten-update TCO using native-batch source-only storage inside the frozen DPT."""
import argparse
from pathlib import Path
from unittest.mock import patch
import run_tco_fixed_camera as worker
from tco_final_ln_protocol import read
from tco_frontier_depth_storage import install_storage_backward
from tco_frontier_projection import pack_model,use_direct_restore


def run(job,packet,out):
    arm=job["arm"]
    if arm not in ("Storage10","PackedStorage10") or job["steps"]!=10 or job["profile"]!="clean":
        raise ValueError("Unexpected production path")
    place,write=worker.place,worker.write_new
    tapes=[]
    packed={}
    def installed(model,path):
        nonlocal packed
        if path.start!=0:
            raise ValueError("Expected the complete adaptable decoder")
        if arm=="PackedStorage10":
            packed=pack_model(model)
            use_direct_restore(model)
        install_storage_backward(model.depth_head,tapes.append)
        place(model,path)
    def save(file,value):
        if file.name=="complete.json":
            if (len(tapes)!=10 or value["active_counts"]!=[384]*10 or any(t["native_views"]!=5 for t in tapes)
                    or arm=="PackedStorage10" and packed["fp32_factors_reinitialized"]!=384):
                raise ValueError("Changed native tap or optimizer coverage")
            value=dict(value,arm=arm,depth_storage_tapes=tapes,packed_projections=packed,
                       forecasts_matching_renderer=sum(t["forecast"]==perm[0] for t,perm in zip(tapes,value["view_permutations"])),
                       actual_single_source_renderer_matches=sum(t["actual"]==[perm[0]] for t,perm in zip(tapes,value["view_permutations"])))
        return write(file,value)
    with patch.object(worker,"place",installed),patch.object(worker,"write_new",save):
        worker.run(dict(job,arm="Full10"),packet,out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("job","inputs","out"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        run(read(args.job),args.inputs,args.out)
    except Exception as exc:
        worker.write_new(args.out/"failed.json",dict(error_type=type(exc).__name__,message=str(exc),rental_compute_usd=0))
        raise
